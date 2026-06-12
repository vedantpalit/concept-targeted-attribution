"""
Download text corpora for compute_feature_examples.py.
Run on a login node (requires internet).

Supported sources:
  pile     - monology/pile-uncopyrighted (diverse web/book/code text)
  civil    - google/civil_comments (comment-length text, includes toxic content)
  orca     - microsoft/orca-math-word-problems-200k (math word problems + solutions)
  cc_news  - cc_news (news articles, factual/entity-rich)
  ultrachat - HuggingFaceH4/ultrachat_200k (conversational instruction-following)

Usage:
    python download_pile_subset.py --source pile      --n 50000  --out pile_subset.jsonl
    python download_pile_subset.py --source civil     --n 100000 --out civil_subset.jsonl
    python download_pile_subset.py --source orca      --n 100000 --out orca_subset.jsonl
    python download_pile_subset.py --source cc_news   --n 100000 --out cc_news_subset.jsonl
    python download_pile_subset.py --source ultrachat --n 100000 --out ultrachat_subset.jsonl
"""
import argparse
import json
import sys
from pathlib import Path


def _stream(ds, n: int, out_path: Path, extract_fn, source_name: str) -> int:
    n_written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            record = extract_fn(row)
            if record is None:
                continue
            f.write(json.dumps(record) + "\n")
            n_written += 1
            if n_written % 5000 == 0:
                print(f"  {n_written}/{n} written...", flush=True)
            if n_written >= n:
                break
    return n_written


def download_pile(n: int, out_path: Path):
    from datasets import load_dataset
    print(f"Streaming {n} samples from monology/pile-uncopyrighted → {out_path}")
    ds = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True)
    def extract(row):
        text = row.get("text", "").strip()
        return {"text": text, "source": "pile"} if text else None
    return _stream(ds, n, out_path, extract, "pile")


def download_civil(n: int, out_path: Path):
    from datasets import load_dataset
    print(f"Streaming {n} samples from google/civil_comments → {out_path}")
    ds = load_dataset("google/civil_comments", split="train", streaming=True)
    def extract(row):
        text = row.get("text", "").strip()
        if not text:
            return None
        return {"text": text, "source": "civil_comments", "toxicity": row.get("toxicity", 0.0)}
    return _stream(ds, n, out_path, extract, "civil_comments")


def download_orca(n: int, out_path: Path):
    from datasets import load_dataset
    print(f"Streaming {n} samples from microsoft/orca-math-word-problems-200k → {out_path}")
    ds = load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True)
    def extract(row):
        question = row.get("question", "").strip()
        answer   = row.get("answer", "").strip()
        if not question or not answer:
            return None
        text = f"Problem: {question}\nSolution: {answer}"
        return {"text": text, "source": "orca_math"}
    return _stream(ds, n, out_path, extract, "orca_math")


def download_cc_news(n: int, out_path: Path):
    from datasets import load_dataset
    print(f"Streaming {n} samples from cc_news → {out_path}")
    ds = load_dataset("cc_news", split="train", streaming=True)
    def extract(row):
        text = row.get("text", "").strip()
        if not text:
            return None
        title = row.get("title", "").strip()
        full  = f"{title}\n\n{text}" if title else text
        return {"text": full, "source": "cc_news"}
    return _stream(ds, n, out_path, extract, "cc_news")


def download_ultrachat(n: int, out_path: Path):
    from datasets import load_dataset
    print(f"Streaming {n} samples from HuggingFaceH4/ultrachat_200k → {out_path}")
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    def extract(row):
        messages = row.get("messages", [])
        if not messages:
            return None
        parts = []
        for msg in messages:
            role    = msg.get("role", "").capitalize()
            content = msg.get("content", "").strip()
            if content:
                parts.append(f"{role}: {content}")
        text = "\n".join(parts)
        return {"text": text, "source": "ultrachat"} if text else None
    return _stream(ds, n, out_path, extract, "ultrachat")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True,
                        choices=["pile", "civil", "orca", "cc_news", "ultrachat"])
    parser.add_argument("--n",   type=int, default=100000, help="Number of samples")
    parser.add_argument("--out", required=True, help="Output JSONL path")
    args = parser.parse_args()

    try:
        from datasets import load_dataset  # noqa: F401
    except ImportError:
        print("pip install datasets")
        sys.exit(1)

    out_path = Path(args.out)
    dispatch = {
        "pile":      download_pile,
        "civil":     download_civil,
        "orca":      download_orca,
        "cc_news":   download_cc_news,
        "ultrachat": download_ultrachat,
    }
    n = dispatch[args.source](args.n, out_path)
    print(f"Done. {n} samples saved to {out_path}")
    print(f"File size: {out_path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
