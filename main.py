# For YOLOv26 model to onnx export

from fastapi import FastAPI, File, UploadFile, HTTPException
from ultralytics import YOLO
import numpy as np
from io import BytesIO
from PIL import Image
from mangum import Mangum
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="PPE Detection Model API")

# Allow requests from local development and the deployed website
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "https://ppe-object-detection.netlify.app",
    ],
    allow_credentials=True,
    allow_methods=["*"], # Allows all methods
    allow_headers=["*"], # Allows all headers
)

# Load the pretrained YOLO model
model = YOLO('best.onnx')

classes = {
    0: "Hardhat",
    1: "Mask",
    2: "NO-Hardhat",
    3: "NO-Mask",
    4: "NO-Safety Vest",
    5: "Person",
    6: "Safety Cone",
    7: "Safety Vest",
    8: "machinery",
    9: "vehicle"
}

# Alternatively:
# classes = [model.names[i] for i in sorted(model.names)] if hasattr(model, 'names') else []


@app.get("/")
async def read_root():
    return {"message": "Welcome to the PPE Detection Model API!"}


@app.get("/classes")
async def get_classes():
    return {"classes": classes}


def load_image(image_bytes):
    image = Image.open(BytesIO(image_bytes)).convert('RGB')
    return np.array(image)

@app.post("/predict")
# changing async def predict_image to a standard def predict_image lets FastAPI run the inference in a background threadpool so it doesn't freeze other requests.
def predict_image(file: UploadFile = File(...)):
    try:
        image_bytes = file.file.read() # async def goes with await file.read() but we are using standard def here
        image = load_image(image_bytes)
        results = model.predict(source=image, imgsz=1024, conf=0.5, verbose=False, iou=0.5)

        if len(results) == 0:
            return {"predictions": []}

        result = results[0]
        predictions = []
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.tolist()
            confidences = result.boxes.conf.tolist()
            class_ids = [int(c) for c in result.boxes.cls.tolist()]
            for box, score, class_id in zip(boxes, confidences, class_ids):
                predictions.append({
                    # "class": classes[class_id] if class_id < len(classes) else str(class_id), # for classes in list format
                    "class": classes.get(class_id, str(class_id)), # for classes in dict format
                    "class_index": class_id,
                    "confidence": float(score),
                    "box": [float(v) for v in box],
                })

        return {"predictions": predictions}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    
# Mangum handler for AWS Lambda 
lambda_handler = Mangum(app)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) # Production deployment

    
    
    
