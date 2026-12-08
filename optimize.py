from pathlib import Path
from collections import defaultdict, Counter
import random
import yaml
import json

ROOT = Path("datasets/cghd_ready")

with open(ROOT / "data.yaml") as f:
    names = yaml.safe_load(f)["names"]

coverage = defaultdict(set)
image_counts = Counter()

# Collect class coverage for every drafter

for file in ROOT.glob("labels/*/*.txt"):

    drafter = "_".join(file.stem.split("_")[:2])

    image_counts[drafter] += 1

    for line in file.read_text().splitlines():

        if line.strip():
            class_id = int(line.split()[0])
            coverage[drafter].add(class_id)

drafters = sorted(image_counts)
all_classes = set().union(*coverage.values())

total_images = sum(image_counts.values())

# Identify drafters containing unique classes

mandatory = set()

for class_id in all_classes:

    owners = [
        d for d in drafters
        if class_id in coverage[d]
    ]

    if len(owners) == 1:
        mandatory.add(owners[0])

print("Mandatory training drafters:", sorted(mandatory))

eligible = [d for d in drafters if d not in mandatory]

random.seed(42)

best_score = None
best_split = None


def get_classes(group):
    return set().union(*(coverage[d] for d in group))


def get_count(group):
    return sum(image_counts[d] for d in group)


# Search for a better split

for i in range(20000):

    selected = random.sample(eligible, 6)

    val = set(selected[:3])
    test = set(selected[3:])
    train = set(drafters) - val - test

    train_classes = get_classes(train)
    val_classes = get_classes(val)
    test_classes = get_classes(test)

    # Require all available classes in training
    if train_classes != all_classes:
        continue

    train_ratio = get_count(train) / total_images
    val_ratio = get_count(val) / total_images
    test_ratio = get_count(test) / total_images

    # Keep evaluation splits reasonably sized
    if not (0.07 <= val_ratio <= 0.14):
        continue

    if not (0.07 <= test_ratio <= 0.14):
        continue

    ratio_error = (
        abs(train_ratio - 0.8)
        + abs(val_ratio - 0.1)
        + abs(test_ratio - 0.1)
    )

    score = (
        min(len(val_classes), len(test_classes)),
        len(val_classes) + len(test_classes),
        -ratio_error
    )

    if best_score is None or score > best_score:

        best_score = score

        best_split = {
            "train": sorted(train),
            "val": sorted(val),
            "test": sorted(test)
        }

if best_split is None:
    raise RuntimeError("No suitable split found")

# Display selected split

for split, group in best_split.items():

    classes = get_classes(group)
    count = get_count(group)

    print(f"\n========== {split.upper()} ==========")

    print("Images:", count)
    print("Percentage:", round(count / total_images * 100, 2))
    print("Classes represented:", len(classes))
    print("Drafters:", group)

    missing = [
        names[i] for i in range(len(names))
        if i not in classes
    ]

    print("Missing classes:", missing)

# Save the split plan

with open("optimized_split.json", "w") as f:
    json.dump(best_split, f, indent=4)

print("\nOptimized split saved successfully.")
