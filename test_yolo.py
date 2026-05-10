from ultralytics import YOLO
import os

# Resolve path relative to this script's location — not the CWD
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(
    BASE_DIR,
    "dataset", "NEU-DET",
    "train", "images", "crazing", "crazing_1.jpg"
)
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

print(f"[INFO] Using model : {MODEL_PATH}")
print(f"[INFO] Using image : {IMAGE_PATH}")

model = YOLO(MODEL_PATH)
results = model(IMAGE_PATH)

results[0].show()

for box in results[0].boxes:
    print(f"Class: {results[0].names[int(box.cls)]}, Confidence: {box.conf.item():.2f}")