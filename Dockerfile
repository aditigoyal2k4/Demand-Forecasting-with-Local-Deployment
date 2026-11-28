# Use Python 3.14
FROM python:3.14-slim

# Set working directory inside the container
WORKDIR /app

# Install system library required by LightGBM
RUN apt-get update && apt-get install -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency list
COPY requirements.txt .

# Install Python libraries
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files and trained model
COPY api/ ./api/
COPY src/ ./src/
COPY models/ ./models/

# Allow API access on port 8000
EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]