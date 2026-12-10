from pathlib import Path
import sys
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

repo = Path.home() / "Desktop/HCD_reference"
parseq_dir = repo / "third_party/parseq-main"

sys.path.insert(0, str(parseq_dir))

from strhub.data.utils import Tokenizer

# Load PARSeq architecture
ocr = torch.hub.load(
    str(parseq_dir),
    "parseq",
    source="local",
    pretrained=False
)

# Load custom character vocabulary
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

# Load pretrained OCR weights
weights = torch.load(
    "modela/weights/parseq/best_parseq.pt",
    map_location="cpu"
)

ocr.load_state_dict(weights, strict=True)
ocr.eval()

print("PARSeq loaded successfully")

# Load YOLO
yolo = YOLO("modela/weights/yolo/finetuned.pt")

image_path = input("Enter image path: ").strip()
image = Image.open(image_path).convert("RGB")

result = yolo.predict(
    image_path,
    imgsz=640,
    conf=0.25,
    device="cpu"
)[0]

transform = transforms.Compose([
    transforms.Resize((32, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

output = Path("outputs/ocr/crops")
output.mkdir(parents=True, exist_ok=True)

print("\n========== OCR RESULTS ==========")

for i, box in enumerate(result.boxes):

    name = yolo.names[int(box.cls.item())]

    if name != "text":
        continue

    x1, y1, x2, y2 = box.xyxy[0].tolist()

    pad = min(20, max(2, 0.15 * max(x2-x1, y2-y1)))

    crop = image.crop((
        max(0, x1-pad),
        max(0, y1-pad),
        min(image.width, x2+pad),
        min(image.height, y2+pad)
    ))

    crop.save(output / f"text_{i}.png")

    tensor = transform(crop).unsqueeze(0)

    with torch.no_grad():
        probs = ocr(tensor).softmax(-1)
        labels, _ = ocr.tokenizer.decode(probs)

    print(f"Text {i}: {labels[0]}")

