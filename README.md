## PPE Detection Project
The inspiration for this project came from my background in safety engineering and the need to maintain safety compliance amongst workers in the work place especially facilities that perform hazardous operations.

The aim of this project is to prevent workplace accidents and loss time injury by identifying individuals who comply with the appropriate personal protectiv equipment (PPE) and those who fail to comply which can help companies in enforcing safety compliance in the workplace and to implement effective guardrails against non-compliance.

The dataset was gotten from kaggle with the link: https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow

#### Video Demo: https://youtu.be/K8Nx5oVEVvA

## Model Development Overview

This project evaluates 2 model architectures on the **Construction Site Safety Image Dataset**:

- **Faster R-CNN**: with ResNet50 backbone 
- **YOLO26n**: Latest YOLO model architecture

The notebook [PPE Detection (Faster R-CNN_YOLO).ipynb](PPE Detection (Faster R-CNN_YOLO).ipynb) contains the full evaluation pipeline including:
- Exploratory Data Analysis (EDA)
- Class distribution analysis
- Bounding box visualization
- Model training
- Inference and evaluation


## Dataset Classes

The model detects 25 different classes:

| ID | Class | ID | Class |
| :--- | :--- | :--- | :--- |
| **0** | Hardhat | **5** | Person |
| **1** | Mask | **6** | Safety Cone |
| **2** | NO-Hardhat | **7** | Safety Vest |
| **3** | NO-Mask | **8** | machinery |
| **4** | NO-Safety Vest | **9** | vehicle | | |

**PPE Classes**: Hardhat, Gloves, Mask, Safety Vest, NO-Hardhat, NO-Mask, NO-Safety Vest

## Features

This project provides a REST API for detecting PPE (Personal Protective Equipment) in images using YOLO (You Only Look Once) object detection models. The API accepts image uploads and returns bounding box predictions with class labels and confidence scores.

- **FastAPI Backend**: High-performance async API built with FastAPI
- **YOLO Model Integration**: Uses Ultralytics YOLO for object detection
- **Multiple Deployment Options**:
  - Local development server
  - Docker containerization
  - AWS Lambda serverless deployment
- **RESTful Endpoints**:
  - `GET /` - Health check
  - `GET /classes` - List available detection classes
  - `POST /predict` - Upload image for PPE detection


## Project Structure

```
PPE_Detection_Project/
├── best.onnx              # ONNX model for production/Lambda
├── best.pt                # Best YOLO model weights
├── last.pt                # Last YOLO trained model
├── best_cnn_model.pth     # Faster R-CNN model weight
├── main.py                # FastAPI application
├── test_model.py          # Model testing script
├── test_server.py         # Server testing script
├── lambda_function.py     # AWS Lambda handler
├── Dockerfile             # Docker configuration
├── pyproject.toml         # Python dependencies
├── README.md              # This file
├── PPE Detection (Faster R-CNN_YOLO).ipynb  # Model development notebook
├── Reference codes.ipynb      # Additional code experiments
├── Dataset/               # Training/test data
│   ├── train/             # Training images & labels
│   ├── valid/             # Validation images & labels
│   └── test/              # Test images & labels
└── Other_files/           # Test_images, ML model output
```

## Installation

### Prerequisites

- Python 3.14+
- pip or uv package manager

### Local Setup

1. **Create and activate virtual environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r pyproject.toml
   ```

   Or with uv:
   ```powershell
   uv pip install -r pyproject.toml
   ```

## Usage

### Running the API Locally

Start the FastAPI server:

```powershell
uv run python main.py
```

The API will be available at `http://localhost:8000`

### Using Docker

1. **Build the Docker image:**
   ```powershell
   docker build -t ppe-detection-api .
   ```

2. **Run the container:**
   ```powershell
   docker run -p 8000:8000 ppe-detection-api
   ```

### Using AWS Lambda

The project includes a Lambda-compatible `lambda_function.py` and `Dockerfile` for container image deployment to AWS Lambda.

See [AWS Lambda Deployment Guide](#aws-lambda-deployment) for details.

## API Endpoints

### Health Check
```
GET /
```
Returns: `{"message": "Welcome to the PPE Detection Model API!"}`

### Get Classes
```
GET /classes
```
Returns: `{"classes": ["class1", "class2", ...]}`

### Predict
```
POST /predict
```
**Request:** Multipart form data with `file` parameter containing image

**Response:**
```json
{
  "predictions": [
    {
      "class": "helmet",
      "class_index": 0,
      "confidence": 0.95,
      "box": [x1, y1, x2, y2]
    }
  ]
}
```

## Testing

### Test the Model

```powershell
python test_model.py
```

### Test the Server

```powershell
python test_server.py
```

## Model Development Process

### Models Evaluated

1. **ResNet50 Backbone (Transfer Learning)**: Pre-trained ResNet50 backbone with Faster R-CNN model architecture
2. **YOLO26n**: Latest YOLO model (selected for production)

### Why YOLO?

The ResNet50 model had a lower mAP50 of 0.71 due to:
- Architectural limitation of Faster R-CNN with ResNet50 Backbone
- Training optimization limitations: Faster R-CNN can be sensitive to:
   - Learning rate.
   - Optimizer selection.
   - Batch size.
   - Learning-rate scheduling.
   - Number of training epochs.
- Image resolution and preprocessing: Even if I did not resize the image from default 640 * 640, the architection has strict image size limits for preprocessing
- ResNet-50 is still a capable backbone, but ResNet-101 or ResNeXt-101 could potentially extract richer features.
- Region Proposal Network (RPN) issues: If the anchor sizes and aspect ratios are poorly suited to your dataset, small objects such as masks and hardhats may not generate good region proposals.

YOLO was chosen for its:
- robust detection architecture and multi-scale feature processing
- End-to-end object detection capability
- Real-time inference performance
- Built-in data augmentation (Mosaic, Mixup)
- Better handling of small objects (gloves, masks)

### YOLO Training Configuration

```python
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=1024,
    batch=8,

    cls=1.5, 
              # Class weight for PPE errors
    mosaic=1.0,        # Mosaic augmentation
    mixup=0.15,        # Image blending
    degrees=10.0       # Rotation augmentation
    copy_paste=0.15    # Copy Paste Augumentation

    patience=20,       # Early stopping
    save=True,
    plots=True
)
```

### Model Evaluation

- **Validation Metrics**: mAP50 (Mean Average Precision at IoU 0.5)
- **Confusion Matrix**: Generated for error analysis
- **PPE Priority Classes**: Focus on detection of hardhats, gloves, masks, safety vests

## Model Information

- **Model Type 1**: Faster R-CNN (ResNet Backbone)
- **Model Type 2**: YOLO12n (You Only Look Once)
- **Input Size**: 640x640 pixels (API), 1024 (training)
- **Confidence Threshold**: 0.5
- **Model Format**: PyTorch (.pt, .pth) and ONNX (.onnx)


## FastAPI Application
A high-performance REST API built with **FastAPI** and Python.
The pretrained model is uploaded using the onnx format ('best.onnx')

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

## Features

* **Fast & Asynchronous:** Built on Starlette and Pydantic for high throughput and automatic data validation.
* **Interactive Documentation:** Auto-generated Swagger UI and ReDoc interfaces out of the box.
* **Type Safety:** Uses standard Python type hints for request validation and serialization.

## Project Structure

```text
.
├── main.py              # FastAPI application and route definitions
├── requirements.txt     # Python dependencies (fastapi, uvicorn, etc.)
└── README.md            # Project documentation
```

## Prerequisites

* **Python 3.13**

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd <repository-folder>
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Server

Start the development server with auto-reload enabled:

```bash
uvicorn main:app --reload
```

*(Note: If the FastAPI instance used is `main2.py`, run `uvicorn main2:app --reload` instead.)*

Once running, the API will be available at:
* **Base URL:** `http://127.0.0.1:8000`
* **Swagger UI Docs:** `http://127.0.0.1:8000/docs`
* **Global url for production:** `http://0.0.0.0:8000`


## Example Usage

Test the root endpoint using `curl`:

```bash
curl -X GET "http://127.0.0"
```


## AWS Lambda Deployment

### Using Docker with ECR

1. **Build and push to Amazon ECR:**
   ```bash
   # Login to ECR
   aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com

   # Create ECR repository
   aws ecr create-repository --repository-name ppe-detection-api

   # Build and tag
   docker build -t ppe-detection-api .
   docker tag ppe-detection-api:latest <account>.dkr.ecr.<region>.amazonaws.com/ppe-detection-api:latest

   # Push to ECR
   docker push <account>.dkr.ecr.<region>.amazonaws.com/ppe-detection-api:latest
   ```

2. **Deploy Lambda:**
   - Create Lambda function from container image in AWS Console
   - Configure API Gateway for HTTP endpoint
   - Set memory to at least 2048 MB for model loading

3. **Create function**
   - Tune Memory & Timeout: Go to Configuration → General configuration → Edit and set Memory to 1024 MB – 2048 MB (plenty for a 481 MB ONNX container) and Timeout to 30 seconds.
   - Test Your Handler: Open the Test tab, pass a sample JSON payload (matching whatever event format mangum / lambda_function.py expects), and click Test.
   - Create a Function URL: Go to Configuration → Function URL → Create function URL to get your public HTTPS endpoint.


## AWS Inference

1.	**Expose a Function URL (15 seconds):::
   - In your AWS Lambda function, go to Configuration → Function URL → Create function URL.
   - Choose Auth type: NONE (you can add auth later) and click Save.
   - Copy the generated [https://...lambda-url.......](https://...lambda-url......) URL.

2.	**Send a real photo from your computer (curl or Python):**
   - If your FastAPI endpoint accepts a file upload (UploadFile / multipart/form-data):


## Hosting the Website on Netlify

   - Sign in or create a Netlify account.
   - Drag the project’s Website folder onto the deploy area.
   It contains index.html and styles.css; don’t upload the project root with the model and .venv.
   - Netlify will provide a URL such as https://your-site-name.netlify.app. Open it and confirm the page loads.
   - Update CORSMiddleware


## Dependencies

Key packages (see `pyproject.toml`):
- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `ultralytics` - YOLO model
- `Pillow` - Image processing
- `numpy` - Numerical operations
- `onnxruntime` - ONNX inference
- `mangum` - Python adapter library for AWS Lambda
- `python-multipart` - Streaming multipart parser
- `pi-heif` - for compatibility with apple's .heic or .heif  

## License

This project is for educational and research purposes.