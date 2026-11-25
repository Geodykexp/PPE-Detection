FROM public.ecr.aws/lambda/python:3.13

# Install uv
COPY --from=docker.io/astral/uv:latest /uv /uvx /bin/

# Set the working directory to Lambda task root
WORKDIR ${LAMBDA_TASK_ROOT}
ENV YOLO_CONFIG_DIR=/tmp

# Install CPU-only PyTorch first (skips the 2.5GB NVIDIA CUDA downloads)
RUN uv pip install --system --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

# Install only lightweight runtime dependencies (no PyTorch or CUDA)
RUN uv pip install --system --no-cache-dir \
    ultralytics \
    onnxruntime \
    # opencv-python-headless \
    fastapi \
    mangum \
    python-multipart \
    pi-heif   
    # pi-heif for HEIC/HEIF image support

# Replace GUI opencv-python (which requires libxcb.so.1) with headless OpenCV
RUN uv pip uninstall --system opencv-python && \
    uv pip install --system --no-cache-dir --force-reinstall opencv-python-headless

# Copy application files
COPY best.onnx ./
COPY main.py ./
COPY lambda_function.py ./

# Set the CMD to your handler
CMD ["lambda_function.lambda_handler"]