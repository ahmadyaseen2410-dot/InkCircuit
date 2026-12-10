import sys
import re
import json
import math
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PARSEQ_DIR = str(BASE_DIR / "third_party" / "parseq-main")

# ---------------- MODEL LOADING ----------------

repo = Path.home() / "Desktop/Inkcircuit"
parseq_dir = repo / "third_party/parseq-main"

sys.path.insert(0, str(parseq_dir))

from strhub.data.utils import Tokenizer

ocr = torch.hub.load(
    str(parseq_dir),
    "parseq",
    source="local",
    pretrained=False
)

charset = [
    line.strip()
    for line in (repo / "assets/meta/parseq_charset.txt")
    .read_text(encoding="utf-8").splitlines()
    if line.strip()
]

ocr.tokenizer = Tokenizer(charset)

ocr.model.head = torch.nn.Linear(
    ocr.model.head.in_features,
    len(charset) + 3
)

weights = torch.load(
    "modela/weights/parseq/best_parseq.pt",
    map_location="cpu"
)

ocr.load_state_dict(weights, strict=True)
ocr.eval()

yolo = YOLO("modela/weights/yolo/finetuned.pt")
yolo.model.model[-1].max_det = 956

print("Both models loaded successfully")

transform = transforms.Compose([
    transforms.Resize((32, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ---------------- VALUE EXTRACTION ----------------

multipliers = {
    "": 1,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "G": 1e9
}


def parse_value(text):

    text = text.replace(" ", "")
    text = text.replace("µ", "u").replace("μ", "u")
    text = text.replace("Ω", "Ω")

    match = re.fullmatch(
        r"(\d+(?:\.\d+)?)([pnumkKMG]?)(Ω|ohms?|V|F|H|A)",
        text
    )

    if not match:
        return None

    number, prefix, unit = match.groups()

    value = float(number) * multipliers[prefix]

    unit = "ohm" if unit in ("Ω", "ohm", "ohms") else unit

    return {
        "value": value,
        "unit": unit
    }


# ---------------- COMPONENT MATCHING ----------------

unit_classes = {
    "ohm": ["resistor"],
    "V": ["voltage"],
    "F": ["capacitor"],
    "H": ["inductor"],
    "A": ["current"]
}

prefixes = {
    "resistor": "R",
    "capacitor": "C",
    "inductor": "L",
    "voltage": "V",
    "diode": "D",
    "transistor": "Q",
    "operational_amplifier": "U",
    "integrated_circuit": "U",
    "switch": "S",
    "transformer": "T"
}


def distance(box1, box2):

    dx = max(
        box1[0] - box2[2],
        box2[0] - box1[2],
        0
    )

    dy = max(
        box1[1] - box2[3],
        box2[1] - box1[3],
        0
    )

    return math.hypot(dx, dy)


# ---------------- IMAGE DETECTION ----------------

image_path = input("Enter image path: ").strip()

image = Image.open(image_path).convert("RGB")

result = yolo.predict(
    source=image_path,
    imgsz=640,
    conf=0.25,
    max_det=956,
    device="cpu"
)[0]

components = []
texts = []
structural = []
counters = {}

output = Path("outputs/ocr")
(output / "crops").mkdir(parents=True, exist_ok=True)
(output / "results").mkdir(parents=True, exist_ok=True)

for i, box in enumerate(result.boxes):

    name = yolo.names[int(box.cls.item())]
    confidence = float(box.conf.item())
    bbox = box.xyxy[0].tolist()

    detection = {
        "type": name,
        "confidence": round(confidence, 4),
        "bbox": bbox
    }

    # Recognize text regions
    if name == "text":

        x1, y1, x2, y2 = bbox

        pad = min(20, max(2, 0.15 * max(x2-x1, y2-y1)))

        crop = image.crop((
            max(0, x1-pad),
            max(0, y1-pad),
            min(image.width, x2+pad),
            min(image.height, y2+pad)
        ))

        crop.save(output / "crops" / f"text_{i}.png")

        tensor = transform(crop).unsqueeze(0)

        with torch.no_grad():

            probabilities = ocr(tensor).softmax(-1)

            labels, scores = ocr.tokenizer.decode(
                probabilities
            )

        detection["text"] = labels[0]
        detection["ocr_confidence"] = (
            round(float(scores[0].mean()), 4)
            if scores[0].numel() else None
        )

        detection["parsed"] = parse_value(labels[0])
        detection["associated_with"] = None

        texts.append(detection)

    # Retain structural information
    elif name in ("junction", "crossover", "terminal"):

        structural.append(detection)

    # Electrical components
    else:

        family = name.split(".")[0]
        prefix = prefixes.get(family, "X")

        counters[prefix] = counters.get(prefix, 0) + 1

        detection["id"] = f"{prefix}{counters[prefix]}"
        detection["value"] = None
        detection["unit"] = None
        detection["labels"] = []

        components.append(detection)


# ---------------- TEXT ASSOCIATION ----------------

diagonal = math.hypot(image.width, image.height)
max_distance = 0.20 * diagonal
ambiguity_margin = 0.01 * diagonal

for text in texts:

    parsed = text["parsed"]

    if parsed:

        families = unit_classes.get(parsed["unit"], [])

        candidates = [
            c for c in components
            if c["type"].split(".")[0] in families
            and c["value"] is None
        ]

    elif text["text"].strip().upper() == "LED":

        candidates = [
            c for c in components
            if c["type"].startswith("diode")
        ]

    else:
        continue

    candidates.sort(
        key=lambda c: distance(c["bbox"], text["bbox"])
    )

    if not candidates:
        continue

    nearest = candidates[0]

    d1 = distance(nearest["bbox"], text["bbox"])

    if d1 > max_distance:
        continue

    # Avoid ambiguous associations
    if len(candidates) > 1:

        d2 = distance(
            candidates[1]["bbox"], text["bbox"]
        )

        if d2 - d1 < ambiguity_margin:
            continue

    if parsed:

        nearest["value"] = parsed["value"]
        nearest["unit"] = parsed["unit"]

    nearest["labels"].append(text["text"])
    text["associated_with"] = nearest["id"]


# ---------------- SAVE JSON ----------------

data = {
    "image": image_path,
    "image_size": [image.width, image.height],
    "components": components,
    "texts": texts,
    "structural": structural,
    "unassigned_texts": [
        t["text"] for t in texts
        if t["associated_with"] is None
    ]
}

filename = output / "results" / (
    Path(image_path).stem + ".json"
)

with open(filename, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)


# ---------------- DISPLAY RESULTS ----------------

print("\n========== COMPONENTS ==========")

for c in components:

    print(
        c["id"],
        c["type"],
        c["value"],
        c["unit"],
        c["labels"]
    )

print("\n========== OCR ASSOCIATION ==========")

for t in texts:

    print(t["text"], " --> ", t["associated_with"])

print("\n========== SUMMARY ==========")

print("Electrical components:", len(components))
print("Text regions:", len(texts))
print("Structural detections:", len(structural))
print("Unassigned texts:", data["unassigned_texts"])
print("JSON saved:", filename)
