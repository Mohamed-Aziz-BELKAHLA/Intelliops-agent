FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first to avoid pulling the 2 GB CUDA build from PyPI.
# The subsequent requirements install sees torch already satisfied and skips it.
RUN pip install --no-cache-dir \
        torch \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
EXPOSE 8501

# Default: run the FastAPI service.
# docker-compose overrides this per service.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
