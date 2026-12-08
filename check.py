from pathlib import Path
from collections import defaultdict, Counter
import yaml

root = Path("datasets/cghd_ready")

with open(root / "data.yaml") as f:
    names = yaml.safe_load(f)["names"]

coverage = defaultdict(Counter)

for file in root.glob("labels/*/*.txt"):

    drafter = "_".join(file.stem.split("_")[:2])

    for line in file.read_text().splitlines():
        if line.strip():
            class_id = int(line.split()[0])
            coverage[class_id][drafter] += 1

print("========== RARE CLASS COVERAGE ==========\n")

for class_id in range(len(names)):

    counts = coverage[class_id]
    total = sum(counts.values())

    if total < 200:
        print(f"\n{names[class_id]}: {total} objects")
        
        for drafter, count in counts.most_common():
            print(f"  {drafter}: {count}")
