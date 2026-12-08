from ultralytics import YOLO
import time

model = YOLO("modela/weights/yolo/best.pt")

start = time.perf_counter()

results = model.predict(
    source="inputs/circuit6.png",
    device="cpu",
    imgsz=640,
    conf=0.25
)

elapsed = time.perf_counter() - start

result = results[0]

result.save(filename="outputs/result.jpg")

print("\nDETECTED COMPONENTS")
print("---------------------------")

for box in result.boxes:
    name = model.names[int(box.cls.item())]
    confidence = box.conf.item()

    print(f"{name}: {confidence:.2%}")

print(f"\nTotal objects: {len(result.boxes)}")
print(f"Processing time: {elapsed:.3f} seconds")
