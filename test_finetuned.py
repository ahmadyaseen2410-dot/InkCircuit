from ultralytics import YOLO
from pathlib import Path

model = YOLO("modela/weights/yolo/finetuned.pt")

image = "inputs/c2.jpg"

if not Path(image).is_file():
    raise FileNotFoundError(image)

result = model.predict(
    source=image,
    imgsz=640,
    conf=0.25,
    device="cpu",
    max_det=956
)[0]

print("\n========== DETECTIONS ==========")

for box in result.boxes:
    name = model.names[int(box.cls.item())]
    confidence = box.conf.item()

    print(f"{name:35} {confidence:.2%}")

print("\nTotal detections:", len(result.boxes))
print("Inference time:", result.speed["inference"], "ms")

Path("outputs").mkdir(exist_ok=True)

result.save(filename="outputs/finetuned_result.jpg")
