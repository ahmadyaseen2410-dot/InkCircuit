from ultralytics import YOLO
from pathlib import Path
import time
import csv

model = YOLO("modela/weights/yolo/best.pt")

input_dir = Path("inputs")
output_dir = Path("outputs/batch")
output_dir.mkdir(parents=True, exist_ok=True)

extensions = [".jpg", ".jpeg", ".png", ".webp"]

images = sorted(
    p for p in input_dir.iterdir()
    if p.suffix.lower() in extensions
)

report = []
times = []

for image in images:

    print(f"\nTesting: {image.name}")

    start = time.perf_counter()

    results = model.predict(
        source=str(image),
        device="cpu",
        imgsz=640,
        conf=0.25,
        verbose=False
    )

    elapsed = time.perf_counter() - start
    times.append(elapsed)

    result = results[0]

    result.save(filename=str(output_dir / image.name))

    for box in result.boxes:

        name = model.names[int(box.cls.item())]
        confidence = box.conf.item()

        print(f"{name}: {confidence:.2%}")

        report.append([
            image.name,
            name,
            round(confidence * 100, 2),
            round(elapsed, 3)
        ])

    if len(result.boxes) == 0:
        report.append([image.name, "No detection", "", elapsed])

    print(f"Total detections: {len(result.boxes)}")
    print(f"Processing time: {elapsed:.3f}s")

# Save CSV report
with open(output_dir / "report.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Image",
        "Component",
        "Confidence (%)",
        "Processing Time (s)"
    ])

    writer.writerows(report)

print("\n========== SUMMARY ==========")
print(f"Images tested: {len(images)}")

if times:
    print(f"Average processing time: {sum(times)/len(times):.3f}s")

print("Results saved to:", output_dir)
