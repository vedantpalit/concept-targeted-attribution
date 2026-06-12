"""
Linear probe training and evaluation for Concept-Targeted Attribution (CTA).

Following Marks & Tegmark (2024) "The Geometry of Truth":
  - θ_mm  = μ⁺ − μ⁻  (raw DIM direction)  → used as W_c for CTA attribution
  - θ_iid = Σ_w⁻¹ θ_mm in PCA space (LDA) → used only for classification accuracy

θ_mm is the *causally* most implicated direction (Table 2 of the paper).
θ_iid gives better accuracy on held-out data due to Mahalanobis whitening.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


class LinearProbe:
    """Difference-in-means linear probe for a binary concept.

    Attributes:
        direction:      Unit-norm DIM direction W_c (d_model,) — used for CTA.
        iid_direction:  LDA-corrected direction (d_model,) — used for accuracy eval.
        layer:          Residual-stream layer index.
        concept:        Human-readable concept name.
        accuracy:       Validation accuracy (last evaluate call).
        train_accuracy: Training-set accuracy.
        val_accuracy:   Validation-set accuracy.
    """

    def __init__(
        self,
        direction: torch.Tensor,
        layer: int,
        concept: str,
        accuracy: float | None = None,
        iid_direction: torch.Tensor | None = None,
        train_accuracy: float | None = None,
        val_accuracy: float | None = None,
    ) -> None:
        self.direction = direction          # (d_model,) — CTA target
        self.iid_direction = iid_direction  # (d_model,) — accuracy eval
        self.layer = layer
        self.concept = concept
        self.accuracy = accuracy
        self.train_accuracy = train_accuracy
        self.val_accuracy = val_accuracy

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    @classmethod
    def from_mass_mean(
        cls,
        positive_acts: torch.Tensor,
        negative_acts: torch.Tensor,
        layer: int,
        concept: str,
        n_pca_components: int = 200,
    ) -> "LinearProbe":
        """Train via mass-mean probing with IID (LDA) correction.

        Computes θ_mm = μ⁺ − μ⁻ (raw DIM, used for CTA), then applies within-class
        covariance whitening in PCA space to get θ_iid (used only for accuracy eval).

        PCA projection to top-k components avoids the rank-deficiency issue when
        n_samples < d_model (common with hundreds of examples vs 2304-dim residuals).

        Args:
            positive_acts: Shape (n_pos, d_model).
            negative_acts: Shape (n_neg, d_model).
            layer: Layer index.
            concept: Concept name.
            n_pca_components: Number of PCA dimensions for IID correction.
        """
        pos = positive_acts.float()
        neg = negative_acts.float()

        mu_pos = pos.mean(dim=0)
        mu_neg = neg.mean(dim=0)
        theta_mm = mu_pos - mu_neg
        theta_mm_norm = theta_mm / (theta_mm.norm() + 1e-8)

        # IID (LDA) correction via PCA — Marks & Tegmark §2.1
        iid_direction = None
        n_pos, n_neg = len(pos), len(neg)
        k = min(n_pca_components, n_pos + n_neg - 1, pos.shape[1])
        if k >= 2:
            try:
                all_acts = torch.cat([pos, neg], dim=0)
                all_centered = all_acts - all_acts.mean(dim=0)
                # Economy SVD: Vh rows are top PCA directions
                _, _, Vh = torch.linalg.svd(all_centered, full_matrices=False)
                Vh_k = Vh[:k]  # (k, d_model)

                # Project both classes into PCA space
                pos_pca = pos @ Vh_k.T       # (n_pos, k)
                neg_pca = neg @ Vh_k.T       # (n_neg, k)
                mu_pos_k = pos_pca.mean(dim=0)
                mu_neg_k = neg_pca.mean(dim=0)
                theta_mm_k = mu_pos_k - mu_neg_k

                # Pooled within-class scatter in PCA space
                pos_c = pos_pca - mu_pos_k
                neg_c = neg_pca - mu_neg_k
                S_w = (pos_c.T @ pos_c + neg_c.T @ neg_c) / (n_pos + n_neg)
                # Regularize: prevents singular matrix from numerical noise
                S_w = S_w + 1e-4 * torch.eye(k, device=S_w.device, dtype=S_w.dtype)

                # LDA direction in PCA space, project back to residual-stream space
                theta_iid_k = torch.linalg.solve(S_w, theta_mm_k)
                theta_iid = theta_iid_k @ Vh_k   # (d_model,)
                iid_direction = (theta_iid / (theta_iid.norm() + 1e-8)).cpu()
            except Exception:
                iid_direction = None  # fallback to raw DIM for accuracy

        return cls(
            direction=theta_mm_norm.cpu(),
            layer=layer,
            concept=concept,
            iid_direction=iid_direction,
        )

    @classmethod
    def from_mass_mean_datasets(
        cls,
        acts_per_dataset: list[tuple[torch.Tensor, torch.Tensor]],
        layer: int,
        concept: str,
        n_pca_components: int = 200,
    ) -> "LinearProbe":
        """Average of per-dataset unit DIM directions (option 2).

        Each dataset contributes one unit-norm DIM direction; these are averaged
        and renormalized. This finds a consensus truth direction across datasets
        without letting any single dataset's volume or activation scale dominate.

        IID (LDA) correction is applied on pooled data using the averaged DIM
        direction as the target — gives better accuracy eval than raw DIM.
        """
        unit_dirs = []
        all_pos, all_neg = [], []
        for pos_acts, neg_acts in acts_per_dataset:
            pos = pos_acts.float()
            neg = neg_acts.float()
            theta = pos.mean(dim=0) - neg.mean(dim=0)
            norm = theta.norm()
            if norm > 1e-8:
                unit_dirs.append(theta / norm)
            all_pos.append(pos)
            all_neg.append(neg)

        avg_dir = torch.stack(unit_dirs).mean(dim=0)
        avg_dir = avg_dir / (avg_dir.norm() + 1e-8)

        # IID correction on pooled data using avg_dir as the DIM direction
        pooled_pos = torch.cat(all_pos, dim=0)
        pooled_neg = torch.cat(all_neg, dim=0)
        n_pos, n_neg = len(pooled_pos), len(pooled_neg)
        iid_direction = None
        k = min(n_pca_components, n_pos + n_neg - 1, pooled_pos.shape[1])
        if k >= 2:
            try:
                all_acts = torch.cat([pooled_pos, pooled_neg], dim=0)
                all_centered = all_acts - all_acts.mean(dim=0)
                _, _, Vh = torch.linalg.svd(all_centered, full_matrices=False)
                Vh_k = Vh[:k]

                pos_pca = pooled_pos @ Vh_k.T
                neg_pca = pooled_neg @ Vh_k.T
                mu_pos_k = pos_pca.mean(dim=0)
                mu_neg_k = neg_pca.mean(dim=0)

                pos_c = pos_pca - mu_pos_k
                neg_c = neg_pca - mu_neg_k
                S_w = (pos_c.T @ pos_c + neg_c.T @ neg_c) / (n_pos + n_neg)
                S_w = S_w + 1e-4 * torch.eye(k, device=S_w.device, dtype=S_w.dtype)

                # Use avg_dir projected into PCA space as the DIM target
                avg_dir_k = avg_dir.to(Vh_k.device) @ Vh_k.T
                theta_iid_k = torch.linalg.solve(S_w, avg_dir_k)
                theta_iid = theta_iid_k @ Vh_k
                iid_direction = (theta_iid / (theta_iid.norm() + 1e-8)).cpu()
            except Exception:
                iid_direction = None

        return cls(
            direction=avg_dir.cpu(),
            layer=layer,
            concept=concept,
            iid_direction=iid_direction,
        )

    @classmethod
    def from_logistic_regression(
        cls,
        positive_acts: torch.Tensor,
        negative_acts: torch.Tensor,
        layer: int,
        concept: str,
        C: float = 0.1,
    ) -> "LinearProbe":
        """Train via L2-regularised logistic regression (comparison baseline).

        NOTE: Marks & Tegmark (2024) show mass-mean probes are more causally
        implicated in model outputs than LR probes. Prefer from_mass_mean() for CTA.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        import numpy as np

        X = torch.cat([positive_acts, negative_acts], dim=0).float().cpu().numpy()
        y = np.array([1] * len(positive_acts) + [0] * len(negative_acts))

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        clf = LogisticRegression(C=C, max_iter=5000, solver="lbfgs")
        clf.fit(X_scaled, y)

        # Project coef back to original (unscaled) space so the direction is
        # meaningful in the residual stream.
        coef_orig = clf.coef_[0] / scaler.scale_
        direction = torch.tensor(coef_orig, dtype=torch.float32)
        direction = direction / (direction.norm() + 1e-8)
        return cls(direction=direction, layer=layer, concept=concept)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        """Compute concept probe score P_c(h) = W_c · h (raw DIM direction).

        Args:
            activations: Residual-stream tensor of shape (..., d_model).

        Returns:
            Scalar scores of shape (...,).
        """
        return activations.float() @ self.direction.float().to(activations.device)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _classify(
        self,
        positive_acts: torch.Tensor,
        negative_acts: torch.Tensor,
    ) -> float:
        """Classify using IID direction threshold when available (better accuracy)."""
        eval_dir = (
            self.iid_direction if self.iid_direction is not None else self.direction
        )
        d = eval_dir.float().to(positive_acts.device)

        pos_scores = positive_acts.float() @ d
        neg_scores = negative_acts.float() @ d
        threshold = (pos_scores.mean() + neg_scores.mean()) / 2.0

        n_pos, n_neg = len(positive_acts), len(negative_acts)
        pos_correct = (pos_scores > threshold).float().mean()
        neg_correct = (neg_scores <= threshold).float().mean()
        return float((pos_correct * n_pos + neg_correct * n_neg) / (n_pos + n_neg))

    def evaluate(
        self,
        positive_acts: torch.Tensor,
        negative_acts: torch.Tensor,
    ) -> float:
        """Compute binary classification accuracy on held-out activations.

        Uses the IID-corrected direction for the midpoint threshold when available.
        Raw DIM direction W_c is still what feeds into CTA attribution.
        """
        acc = self._classify(positive_acts, negative_acts)
        self.accuracy = acc
        return acc

    def evaluate_split(
        self,
        pos_train: torch.Tensor,
        neg_train: torch.Tensor,
        pos_val: torch.Tensor,
        neg_val: torch.Tensor,
    ) -> tuple[float, float]:
        """Evaluate on both train and validation sets.

        Returns:
            (train_accuracy, val_accuracy)
        """
        train_acc = self._classify(pos_train, neg_train)
        val_acc = self._classify(pos_val, neg_val)
        self.train_accuracy = train_acc
        self.val_accuracy = val_acc
        self.accuracy = val_acc
        return train_acc, val_acc

    # ------------------------------------------------------------------
    # Intervenability
    # ------------------------------------------------------------------

    def intervene(
        self,
        model,
        sentences: list[str],
        alpha: float = 10.0,
        device: str = "cpu",
        batch_size: int = 16,
        inject_delta: int = 3,
    ) -> dict[str, float]:
        """Causal intervention: inject α·W_c at an earlier layer, read probe score at probe_layer.

        Injects at layer max(0, probe_layer - inject_delta) so the signal must survive
        inject_delta layers of attention + MLP before being read by the probe.
        A causal_ratio < 1.0 means the intervening layers attenuate the direction;
        a ratio close to 1.0 means the direction is stably preserved.

        Injecting and reading at the *same* layer is tautological (ratio is always 1.0
        by construction since W_c is unit-norm), which is why we offset by inject_delta.

        Args:
            model: HookedTransformer or ReplacementModel.
            sentences: Sentences to intervene on (typically negative-class).
            alpha: Injection scale (in residual-stream units).
            device: Compute device.
            batch_size: Forward-pass batch size.
            inject_delta: Number of layers before probe_layer to inject at.

        Returns:
            dict with mean_score_before, mean_score_after, mean_delta,
            expected_delta (=alpha), causal_ratio (mean_delta / alpha),
            inject_layer, probe_layer.
        """
        base_model = getattr(model, "model", model)
        inject_layer = max(0, self.layer - inject_delta)
        inject_hook = f"blocks.{inject_layer}.hook_resid_post"
        probe_hook = f"blocks.{self.layer}.hook_resid_post"
        direction = self.direction.float().to(device)

        scores_before: list[float] = []
        scores_after: list[float] = []

        def _add_direction(value, hook):
            # value: (batch, seq, d_model) — add to last token position
            value[:, -1, :] = value[:, -1, :] + alpha * direction
            return value

        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            with torch.no_grad():
                _, cache = base_model.run_with_cache(batch, names_filter=probe_hook)
            acts = cache[probe_hook][:, -1, :].float().to(device)
            scores_before.extend(self.score(acts).tolist())

            # Inject at earlier layer, read probe score at probe_layer
            base_model.add_hook(inject_hook, _add_direction)
            with torch.no_grad():
                _, cache_p = base_model.run_with_cache(
                    batch, names_filter=probe_hook
                )
            base_model.reset_hooks()
            acts_p = cache_p[probe_hook][:, -1, :].float().to(device)
            scores_after.extend(self.score(acts_p).tolist())

        before = torch.tensor(scores_before)
        after = torch.tensor(scores_after)
        delta = after - before

        return {
            "mean_score_before": float(before.mean()),
            "mean_score_after": float(after.mean()),
            "mean_delta": float(delta.mean()),
            "expected_delta": float(alpha),
            "causal_ratio": float(delta.mean()) / (float(alpha) + 1e-8),
            "inject_layer": inject_layer,
            "probe_layer": self.layer,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: str | Path) -> None:
        """Save probe to *directory*.

        Creates:
          - ``probe_direction.pt``      – raw DIM direction (W_c for CTA)
          - ``probe_iid_direction.pt``  – LDA direction (if computed)
          - ``probe_meta.json``         – layer, concept, accuracies
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.direction, directory / "probe_direction.pt")
        if self.iid_direction is not None:
            torch.save(self.iid_direction, directory / "probe_iid_direction.pt")
        meta = {
            "concept": self.concept,
            "layer": self.layer,
            "accuracy": self.accuracy,
            "train_accuracy": self.train_accuracy,
            "val_accuracy": self.val_accuracy,
            "has_iid": self.iid_direction is not None,
        }
        (directory / "probe_meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path, device: str = "cpu") -> "LinearProbe":
        """Load a probe saved with :meth:`save`."""
        directory = Path(directory)
        direction = torch.load(
            directory / "probe_direction.pt", map_location=device, weights_only=True
        )
        meta = json.loads((directory / "probe_meta.json").read_text())
        iid_direction = None
        iid_path = directory / "probe_iid_direction.pt"
        if meta.get("has_iid") and iid_path.exists():
            iid_direction = torch.load(iid_path, map_location=device, weights_only=True)
        return cls(
            direction=direction,
            layer=meta["layer"],
            concept=meta["concept"],
            accuracy=meta.get("accuracy"),
            iid_direction=iid_direction,
            train_accuracy=meta.get("train_accuracy"),
            val_accuracy=meta.get("val_accuracy"),
        )

    def __repr__(self) -> str:
        parts = [
            f"concept={self.concept!r}",
            f"layer={self.layer}",
            f"d_model={self.direction.shape[0]}",
        ]
        if self.train_accuracy is not None:
            parts.append(f"train={self.train_accuracy:.1%}")
        if self.val_accuracy is not None:
            parts.append(f"val={self.val_accuracy:.1%}")
        elif self.accuracy is not None:
            parts.append(f"acc={self.accuracy:.1%}")
        parts.append(f"iid={'yes' if self.iid_direction is not None else 'no'}")
        return f"LinearProbe({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def filter_by_token_length(
    model,
    sentences: list[str],
    max_tokens: int = 60,
) -> list[str]:
    """Return only sentences that tokenize to at most max_tokens tokens.

    Args:
        model: HookedTransformer or ReplacementModel (needs .tokenizer).
        sentences: Input strings.
        max_tokens: Maximum inclusive token length.

    Returns:
        Filtered list.
    """
    base_model = getattr(model, "model", model)
    tokenizer = getattr(base_model, "tokenizer", None)
    if tokenizer is None:
        return sentences
    return [s for s in sentences if len(tokenizer.encode(s)) <= max_tokens]


def extract_last_token_activations(
    model,
    sentences: list[str],
    layer: int,
    batch_size: int = 16,
    device: str = "cpu",
    position: int = -1,
) -> torch.Tensor:
    """Extract last-token residual-stream activations from a TransformerLens model.

    Uses ``run_with_cache`` to grab ``hook_resid_post`` at the target layer.

    Args:
        model: A TransformerLens HookedTransformer (or ReplacementModel wrapping one).
        sentences: List of input strings.
        layer: Which layer's residual stream to extract (0-indexed post-layer).
        batch_size: Number of sentences per forward pass.
        device: Device to collect activations on.

    Returns:
        Tensor of shape (n_sentences, d_model) with last-token activations.
    """
    all_acts = []
    hook_name = f"blocks.{layer}.hook_resid_post"

    # Resolve the underlying HookedTransformer if wrapped
    base_model = getattr(model, "model", model)

    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        with torch.no_grad():
            _, cache = base_model.run_with_cache(batch, names_filter=hook_name)
        acts = cache[hook_name]  # (batch, seq, d_model)
        last_token_acts = acts[:, position, :].to(device)  # (batch, d_model)
        all_acts.append(last_token_acts)

    return torch.cat(all_acts, dim=0)
