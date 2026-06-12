import csv, sys
from pathlib import Path

tsv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("train.tsv")
csv_path = tsv_path.with_suffix(".csv")

with open(tsv_path, newline="", encoding="utf-8") as fin, \
     open(csv_path, "w", newline="", encoding="utf-8") as fout:
    reader = csv.reader(fin, delimiter="\t")
    writer = csv.writer(fout)
    for row in reader:
        writer.writerow(row)

print(f"Written → {csv_path}")
