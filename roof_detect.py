from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model("sample_images/test.jpeg", show=True)

print("Roof damage detection completed")