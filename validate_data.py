from huggingface_hub import HfApi, snapshot_download
import random

repo = "lowercaseonly/cghd"

files = HfApi().list_repo_files(
    repo_id=repo,
    repo_type="dataset"
)

images = [
    f for f in files
    if "/images/" in f and f.endswith("_P1.jpg")
]

pairs = []

for image in images:
    xml = image.replace("/images/", "/annotations/")
    xml = xml.replace(".jpg", ".xml")

    if xml in files:
        pairs.append((image, xml))

random.seed(42)
selected = random.sample(pairs, min(150, len(pairs)))

patterns = ["classes.json"]

for image, xml in selected:
    patterns.extend([image, xml])

snapshot_download(
    repo_id=repo,
    repo_type="dataset",
    local_dir="datasets/cghd_pilot",
    allow_patterns=patterns
)

print("Downloaded image pairs:", len(selected))from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter
import cv2

root = Path("datasets/cghd_sample")

images = {
    p.stem: p for p in root.rglob("*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
}

annotations = list(root.rglob("*.xml"))

classes = Counter()
invalid_boxes = 0
matched = 0

print("Total images:", len(images))
print("Total XML annotations:", len(annotations))

for file in annotations:

    if file.stem not in images:
        continue

    img = cv2.imread(str(images[file.stem]))

    if img is None:
        continue

    matched += 1
    h, w = img.shape[:2]
    tree = ET.parse(file).getroot()

    print(f"\nImage: {images[file.stem].name}")
    print(f"Actual dimensions: {w} x {h}")

    size = tree.find("size")

    if size is not None:
        print("XML width:", size.findtext("width"))
        print("XML height:", size.findtext("height"))

    for obj in tree.findall("object"):

        name = obj.findtext("name")
        box = obj.find("bndbox")

        if box is None:
            continue

        classes[name] += 1

        x1 = float(box.findtext("xmin"))
        y1 = float(box.findtext("ymin"))
        x2 = float(box.findtext("xmax"))
        y2 = float(box.findtext("ymax"))

        if not (0 <= x1 < x2 <= w and
                0 <= y1 < y2 <= h):
            invalid_boxes += 1

print("\n========== DATASET SUMMARY ==========")

print("Matched image-annotation pairs:", matched)
print("Unique classes:", len(classes))
print("Total annotated objects:", sum(classes.values()))
print("Invalid bounding boxes:", invalid_boxes)

print("\nCLASS DISTRIBUTION")

for name, count in classes.most_common():
    print(f"{name}: {count}")
