import cv2
from pathlib import Path
import xml.etree.ElementTree as ET

root = Path("datasets/cghd/drafter_-1")
output = Path("outputs/dimension_check")
output.mkdir(parents=True, exist_ok=True)

images = [
    p for p in (root / "images").iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

for image in sorted(images)[:5]:

    xml = root / "annotations" / (image.stem + ".xml")

    if not xml.exists():
        continue

    img = cv2.imread(str(image))
    h, w = img.shape[:2]

    tree = ET.parse(xml).getroot()

    print(f"\nImage: {image.name}")
    print(f"Actual size: {w} x {h}")
    print("XML width:", tree.findtext("size/width"))
    print("XML height:", tree.findtext("size/height"))

    for obj in tree.findall("object"):

        box = obj.find("bndbox")

        if box is None:
            continue

        x1 = int(float(box.findtext("xmin")))
        y1 = int(float(box.findtext("ymin")))
        x2 = int(float(box.findtext("xmax")))
        y2 = int(float(box.findtext("ymax")))

        name = obj.findtext("name")

        cv2.rectangle(
            img, (x1, y1), (x2, y2), (0, 255, 0), 3
        )

        cv2.putText(
            img, name, (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 255), 2
        )

    cv2.imwrite(str(output / image.name), img)

print("\nVerification images saved.")
