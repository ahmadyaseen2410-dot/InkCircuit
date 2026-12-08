from ultralytics import YOLO
from pathlib import Path

path = next(Path("modela").rglob("best.pt"))

model = YOLO(str(path))

total = sum(p.numel() for p in model.model.parameters())

print("\nMODEL ANALYSIS")
print("----------------------------")
print(f"Parameters: {total:,}")
print(f"Parameters (Millions): {total / 1e6:.4f} M")
print(f"File size: {path.stat().st_size / 1e6:.2f} MB")
print(f"Number of classes: {len(model.names)}")

print("\nComponent classes:")
print(model.names)

print("\nArchitecture summary:")
model.info()
