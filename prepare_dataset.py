from pathlib import Path
from collections import Counter
from ultralytics import YOLO
import xml.etree.ElementTree as ET
import cv2
import yaml
import random

ROOT = Path("datasets/cghd")
OUT = Path("datasets/cghd_ready")

model = YOLO("modela/weights/yolo/best.pt")
class_map = {name: idx for idx, name in model.names.items()}

if OUT.exists():
    raise FileExistsError(f"{OUT} already exists")

records = []
skipped = Counter()

# Stage 1: Validate and convert annotations

images = sorted(
    p for p in ROOT.glob("drafter_*/images/*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

for image in images:

    drafter = image.parent.parent.name
    xml = image.parent.parent / "annotations" / (image.stem + ".xml")

    if not xml.exists():
        skipped["Missing annotation"] += 1
        continue

    img = cv2.imread(str(image))

    if img is None:
        skipped["Unreadable image"] += 1
        continue

    h, w = img.shape[:2]
    tree = ET.parse(xml).getroot()

    labels = []
    valid = True

    for obj in tree.findall("object"):

        name = obj.findtext("name")
        box = obj.find("bndbox")

        if name not in class_map:
            skipped["Unsupported class"] += 1
            valid = False
            break

        if box is None:
            skipped["Missing box"] += 1
            valid = False
            break

        x1 = float(box.findtext("xmin"))
        y1 = float(box.findtext("ymin"))
        x2 = float(box.findtext("xmax"))
        y2 = float(box.findtext("ymax"))

        if not (0 <= x1 < x2 <= w and
                0 <= y1 < y2 <= h):

            skipped["Invalid box"] += 1
            valid = False
            break

        xc = (x1 + x2) / (2 * w)
        yc = (y1 + y2) / (2 * h)
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h

        labels.append(
            f"{class_map[name]} {xc:.8f} "
            f"{yc:.8f} {bw:.8f} {bh:.8f}"
        )

    if valid and labels:
        records.append((image, drafter, labels))
    elif valid:
        skipped["Empty annotation"] += 1

print("Valid images:", len(records))
print("Excluded images:", dict(skipped))

# Stage 2: Split by drafter

drafters = sorted({r[1] for r in records})

random.seed(42)
random.shuffle(drafters)

n = len(drafters)
n_val = max(1, round(n * 0.1))
n_test = max(1, round(n * 0.1))

test = set(drafters[:n_test])
val = set(drafters[n_test:n_test + n_val])
train = set(drafters[n_test + n_val:])

splits = {
    "train": train,
    "val": val,
    "test": test
}

# Stage 3: Save prepared dataset

for split, members in splits.items():

    image_dir = OUT / "images" / split
    label_dir = OUT / "labels" / split

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    classes = Counter()

    for image, drafter, labels in records:

        if drafter not in members:
            continue

        filename = f"{drafter}_{image.stem}"

        img = cv2.imread(str(image))

        success = cv2.imwrite(
            str(image_dir / (filename + ".jpg")),
            img,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        if not success:
            raise IOError(f"Cannot save {filename}")

        (label_dir / (filename + ".txt")).write_text(
            "\n".join(labels) + "\n"
        )

        for label in labels:
            classes[int(label.split()[0])] += 1

        count += 1

    print(f"\n========== {split.upper()} ==========")
    print("Images:", count)
    print("Objects:", sum(classes.values()))
    print("Classes represented:", len(classes))
    print("Drafters:", sorted(members))

    missing = [
        name for idx, name in model.names.items()
        if idx not in classes
    ]

    print("Missing classes:", missing)

# Stage 4: Create YOLO configuration

config = {
    "path": str(OUT.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": len(model.names),
    "names": model.names
}

with open(OUT / "data.yaml", "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)

print("\nDataset preparation completed")
