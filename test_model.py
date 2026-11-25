from ultralytics import YOLO
from PIL import Image

# Load model
model = YOLO('best.pt')

# Load image
image_path = r"C:\Users\Ikenna George\Backup\Documents\DATA SCIENCE & PROGRAMMING\DATA SCIENCE PROJECTS\PPE_Detection_Project\Test_images\industrial-construction-crew-supervisor-istock-513120872.jpg"
image = Image.open(image_path).convert('RGB')

# Run detection
results = model.predict(source=image, imgsz=1024, conf=0.5, verbose=False, iou=0.5)

# Print results
for result in results:
    print("Detections:")
    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            print(f"Class: {result.names[int(box.cls.item())]}, Confidence: {box.conf.item():.2f}, Box: {box.xyxy.tolist()}")
    else:
        print("No detections found.")

