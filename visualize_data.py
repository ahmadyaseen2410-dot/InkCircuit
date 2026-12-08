import cv2
from pathlib import Path
import xml.etree.ElementTree as ET

root = Path("datasets/cghd_sample")
output = Path("outputs/dataset_validation")
output.mkdir(parents=True, exist_ok=True)

images = {
    p.stem: p for p in root.rglob("*.jpg")
}

for xml in root.rglob("*.xml"):

    if xml.stem not in images:
        continue

    img = cv2.imread(str(images[xml.stem]))

    if img is None:
        continue

    tree = ET.parse(xml).getroot()

    for obj in tree.findall("object"):

        name = obj.findtext("name")
        box = obj.find("bndbox")

        if box is None:
            continue

        x1 = int(float(box.findtext("xmin")))
        y1 = int(float(box.findtext("ymin")))
        x2 = int(float(box.findtext("xmax")))
        y2 = int(float(box.findtext("ymax")))

        cv2.rectangle(
            img, (x1, y1), (x2, y2),
            (0, 255, 0), 4
        )

        cv2.putText(
            img, name,
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2, (0, 0, 255), 3
        )

    cv2.imwrite(str(output / images[xml.stem].name), img)

    print("Saved:", images[xml.stem].name)

print("Visualization completed")
