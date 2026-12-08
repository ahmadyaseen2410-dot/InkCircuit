from pathlib import Path
from collections import Counter
import json
import yaml
import shutil
import os

ROOT = Path("datasets/cghd_ready")
OUT = Path("datasets/cghd_final")

if OUT.exists():
    raise FileExistsError(f"{OUT} already exists")

with open("optimized_split.json") as f:
    splits = json.load(f)

drafter_map = {}

for split, drafters in splits.items():
    for drafter in drafters:
        if drafter in drafter_map:
            raise ValueError(f"Duplicate drafter: {drafter}")
        drafter_map[drafter] = split

with open(ROOT / "data.yaml") as f:
    config = yaml.safe_load(f)

for split in splits:
    (OUT / "images" / split).mkdir(parents=True)
    (OUT / "labels" / split).mkdir(parents=True)

counts = Counter()
class_counts = {
    split: Counter() for split in splits
}

for image in sorted(ROOT.glob("images/*/*.jpg")):

    drafter = "_".join(image.stem.split("_")[:2])
    split = drafter_map[drafter]

    old_split = image.parent.name

    label = ROOT / "labels" / old_split / (
        image.stem + ".txt"
    )

    if not label.exists():
        raise FileNotFoundError(label)

    new_image = OUT / "images" / split / image.name
    new_label = OUT / "labels" / split / label.name

    # Hard link: avoid duplicating image storage
    os.link(image, new_image)

    shutil.copy2(label, new_label)

    counts[split] += 1

    for line in label.read_text().splitlines():
        if line.strip():
            class_counts[split][int(line.split()[0])] += 1

config["path"] = str(OUT.resolve())
config["train"] = "images/train"
config["val"] = "images/val"
config["test"] = "images/test"

with open(OUT / "data.yaml", "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)

print("\n========== FINAL DATASET ==========")

for split in splits:
    print(f"\n{split.upper()}")
    print("Images:", counts[split])
    print("Objects:", sum(class_counts[split].values()))
    print("Classes:", len(class_counts[split]))

print("\nTotal images:", sum(counts.values()))
print("Final dataset:", OUT)
