from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolov8n.pt")

# Run prediction on a sample image
results = model.predict(source="https://ultralytics.com/images/bus.jpg", show=True)

print("Detection complete")