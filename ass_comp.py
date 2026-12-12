import sys
import re
import json
import math
import os
import time
_profile_started = time.perf_counter()
_imports_started = _profile_started
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO
_model_import_seconds = time.perf_counter() - _imports_started

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PARSEQ_DIR = str(BASE_DIR / "third_party" / "parseq-main")

# ---------------- MODEL LOADING ----------------

repo = BASE_DIR
parseq_dir = BASE_DIR / "third_party" / "parseq-main"

sys.path.insert(0, str(parseq_dir))

from strhub.data.utils import Tokenizer

_model_init_started = time.perf_counter()
_parseq_init_started = time.perf_counter()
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
_parseq_init_seconds = time.perf_counter() - _parseq_init_started

_yolo_init_started = time.perf_counter()
yolo = YOLO("modela/weights/yolo/finetuned.pt")
yolo.model.model[-1].max_det = 956
_yolo_init_seconds = time.perf_counter() - _yolo_init_started
_model_init_seconds = time.perf_counter() - _model_init_started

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

_image_decode_started = time.perf_counter()
image = Image.open(image_path).convert("RGB")
_image_decode_seconds = time.perf_counter() - _image_decode_started

_detection_started = time.perf_counter()
result = yolo.predict(
    source=image_path,
    imgsz=640,
    conf=0.25,
    max_det=956,
    device="cpu"
)[0]
_detection_seconds = time.perf_counter() - _detection_started
_yolo_speed = getattr(result, "speed", {}) or {}

components = []
texts = []
structural = []
counters = {}

output = Path("outputs/ocr")
(output / "crops").mkdir(parents=True, exist_ok=True)
(output / "results").mkdir(parents=True, exist_ok=True)
_ocr_preprocess_seconds = 0.0
_ocr_inference_seconds = 0.0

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

        _ocr_preprocess_started = time.perf_counter()
        pad = min(20, max(2, 0.15 * max(x2-x1, y2-y1)))

        crop = image.crop((
            max(0, x1-pad),
            max(0, y1-pad),
            min(image.width, x2+pad),
            min(image.height, y2+pad)
        ))

        crop.save(output / "crops" / f"text_{i}.png")

        tensor = transform(crop).unsqueeze(0)
        _ocr_preprocess_seconds += time.perf_counter() - _ocr_preprocess_started

        _ocr_inference_started = time.perf_counter()
        with torch.no_grad():

            probabilities = ocr(tensor).softmax(-1)

            labels, scores = ocr.tokenizer.decode(
                probabilities
            )
        _ocr_inference_seconds += time.perf_counter() - _ocr_inference_started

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
_association_started = time.perf_counter()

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

_association_seconds = time.perf_counter() - _association_started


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

_profile_file = os.environ.get("INKCIRCUIT_PROFILE_FILE")
if _profile_file:
    try:
        _model_yaml = getattr(getattr(yolo, "model", None), "yaml", {}) or {}
        _profile = {
            "model_import_seconds": _model_import_seconds,
            "parseq_initialization_seconds": _parseq_init_seconds,
            "yolo_initialization_seconds": _yolo_init_seconds,
            "model_initialization_seconds": _model_init_seconds,
            "image_decode_seconds": _image_decode_seconds,
            "component_detection_seconds": _detection_seconds,
            "yolo_reported_speed_ms": _yolo_speed,
            "ocr_preprocess_and_crop_io_seconds": _ocr_preprocess_seconds,
            "ocr_inference_seconds": _ocr_inference_seconds,
            "ocr_association_inclusive_seconds": _association_seconds,
            "total_script_seconds": time.perf_counter() - _profile_started,
            "model": {
                "yolo_weights": "modela/weights/yolo/finetuned.pt",
                "yolo_architecture_hint": _model_yaml.get("yaml_file", _model_yaml.get("scale", "unspecified")),
                "parseq_weights": "modela/weights/parseq/best_parseq.pt",
                "device": "cpu",
                "torch_cuda_available": torch.cuda.is_available(),
            },
        }
        Path(_profile_file).write_text(json.dumps(_profile, allow_nan=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print("Profiling sidecar unavailable:", type(exc).__name__, str(exc))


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
