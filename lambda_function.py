# import json
# import base64
# import numpy as np
# from io import BytesIO
# from PIL import Image
# import onnxruntime
# from ultralytics import YOLO


from mangum import Mangum
from main import app  
# Change "main" if your FastAPI file has a different name

lambda_handler = Mangum(app, lifespan="off")

# # Load the pretrained YOLO model
# model = YOLO('best.onnx')

# classes = {
#     0: "Hardhat",
#     1: "Mask",
#     2: "NO-Hardhat",
#     3: "NO-Mask",
#     4: "NO-Safety Vest",
#     5: "Person",
#     6: "Safety Cone",
#     7: "Safety Vest",
#     8: "machinery",
#     9: "vehicle"
# }

# # Alternatively:
# # classes = [model.names[i] for i in sorted(model.names)] if hasattr(model, 'names') else []

# def load_image(image_bytes):
#     image = Image.open(BytesIO(image_bytes)).convert('RGB')
#     return np.array(image)


# def lambda_handler(event, context):
#     # file = event['file']
#     try:
#         # Handles base64 encoded images
#         if "body" in event:
#             body = event['body']
#             if event.get('isBase64Encoded', False):
#                 image_bytes = base64.b64decode(body)
#             else:
#                 image_bytes = body.encode('utf-8')
#         else:
#             return{"statusCode": 400, "body": "No image data provided"}
        
#         image = load_image(image_bytes)
#         results = model.predict(source=image, imgsz=1024, conf=0.5, verbose=False, iou=0.5)

#         if len(results) == 0:
#             return {"statusCode": 200, "body": json.dumps({"predictions": []})}

#         result = results[0]
#         predictions = []
#         if result.boxes is not None and len(result.boxes) > 0:
#             boxes = result.boxes.xyxy.tolist()
#             confidences = result.boxes.conf.tolist()
#             class_ids = [int(c) for c in result.boxes.cls.tolist()]
#             for box, score, class_id in zip(boxes, confidences, class_ids):
#                 predictions.append({
#                     "class": classes[class_id] if class_id < len(classes) else str(class_id),
#                     "class_index": class_id,
#                     "confidence": float(score),
#                     "box": [float(v) for v in box],
#                 })

#         return {"statusCode": 200, "body": json.dumps({"predictions": predictions})}
#     except Exception as e:
#         return {"statusCode": 400, "body": json.dumps({"error": str(e)})}


# All uncommented codes ar redundant since 
# the lambda handler is now imported from main.py.
# The above code is a previous version of the lambda handler 
# that was used to handle requests and perform predictions 
# using the YOLO model. It has been commented out because the 
# functionality has been moved to main.py, and the Mangum adapter
# is now used to integrate FastAPI with AWS Lambda.