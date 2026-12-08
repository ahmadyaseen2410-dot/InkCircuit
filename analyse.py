from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
from ultralytics import YOLO
import cv2
import csv

root = Path("datasets/cghd")

model = YOLO("modela/weights/yolo/best.pt")
model_classes = set(model.names.values())

classes = Counter()
drafter_counts = Counter()
issues = []

images = [
    p for p in root.glob("drafter_*/images/*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

annotations = list(root.glob("drafter_*/annotations/*.xml"))

matched = 0
invalid_boxes = 0
missing_annotations = 0
unreadable_images = 0
dimension_mismatches = 0

for i, image in enumerate(images):

    drafter = image.parent.parent

    xml = drafter / "annotations" / (image.stem + ".xml")

    if not xml.exists():
        missing_annotations += 1
        issues.append([str(image), "Missing annotation"])
        continue

    img = cv2.imread(str(image))

    if img is None:
        unreadable_images += 1
        issues.append([str(image), "Unreadable image"])
        continue

    h, w = img.shape[:2]
    tree = ET.parse(xml).getroot()

    matched += 1
    drafter_counts[drafter.name] += 1

    size = tree.find("size")

    if size is not None:
        if (int(size.findtext("width")) != w or
            int(size.findtext("height")) != h):

            dimension_mismatches += 1
            issues.append([str(image), "Dimension mismatch"])

    for obj in tree.findall("object"):

        name = obj.findtext("name")
        classes[name] += 1

        box = obj.find("bndbox")

        if box is None:
            invalid_boxes += 1
            issues.append([str(image), f"Missing box: {name}"])
            continue

        x1 = float(box.findtext("xmin"))
        y1 = float(box.findtext("ymin"))
        x2 = float(box.findtext("xmax"))
        y2 = float(box.findtext("ymax"))

        if not (0 <= x1 < x2 <= w and
                0 <= y1 < y2 <= h):

            invalid_boxes += 1
            issues.append([str(image), f"Invalid box: {name}"])

    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(images)} images")

print("\n========== DATASET SUMMARY ==========")

print("Total circuit images:", len(images))
print("Total annotations:", len(annotations))
print("Matched pairs:", matched)
print("Total annotated objects:", sum(classes.values()))
print("Unique classes:", len(classes))
print("Drafters:", len(drafter_counts))
print("Missing annotations:", missing_annotations)
print("Unreadable images:", unreadable_images)
print("Invalid bounding boxes:", invalid_boxes)
print("Dimension mismatches:", dimension_mismatches)

print("\n========== CLASS DISTRIBUTION ==========")

for name, count in classes.most_common():
    print(f"{name:45} {count}")

print("\n========== CLASS COMPATIBILITY ==========")

print("Supported classes:", len(set(classes) & model_classes))

print("Unsupported classes:")
print(sorted(set(classes) - model_classes))

print("Missing model classes:")
print(sorted(model_classes - set(classes)))

print("\n========== DRAFTER DISTRIBUTION ==========")

for name, count in sorted(drafter_counts.items()):
    print(f"{name:15} {count}")

# Save analysis reports

output = Path("outputs/dataset_analysis")
output.mkdir(parents=True, exist_ok=True)

with open(output / "class_distribution.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["Class", "Count"])
    writer.writerows(classes.most_common())

with open(output / "issues.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["Image", "Issue"])
    writer.writerows(issues)

print("\nAnalysis reports saved to:", output)
