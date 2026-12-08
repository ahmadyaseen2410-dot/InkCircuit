from ultralytics import YOLO
from pathlib import Path

model = YOLO("modela/weights/yolo/best.pt")

# Check the maximum number of objects per image
labels = Path("datasets/cghd_final/labels/val")

max_objects = max(
    len(p.read_text().splitlines())
    for p in labels.glob("*.txt")
)

max_det = max(300, max_objects * 2)

print("Maximum annotated objects:", max_objects)
print("Maximum allowed detections:", max_det)

model.model.model[-1].max_det = max_det

metrics = model.val(
    data="datasets/cghd_final/data.yaml",
    split="val",
    device="cpu",
    imgsz=640,
    batch=1,
    workers=0,
    conf=0.001,
    max_det=max_det,
    plots=True,
    verbose=True,
    project="outputs/evaluation",
    name="baseline"
)

p = metrics.box.mp
r = metrics.box.mr

f1 = 2 * p * r / (p + r) if p + r else 0

print("\n========== BASELINE RESULTS ==========")

print(f"Precision: {p:.4f}")
print(f"Recall: {r:.4f}")
print(f"F1 (from mean P and R): {f1:.4f}")
print(f"mAP@50: {metrics.box.map50:.4f}")
print(f"mAP@50-95: {metrics.box.map:.4f}")
