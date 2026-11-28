
.PHONY: setup data train evaluate serve test all clean retrain

# Install project dependencies
setup:
	pip install -r requirements.txt

# Download Kaggle competition dataset
data:
	kaggle competitions download -c store-sales-time-series-forecasting -p data
	cd data && unzip -o store-sales-time-series-forecasting.zip

# Train the LightGBM model
train:
	python -m src.train

# Display model evaluation results
evaluate:
	python -c "import json; m=json.load(open('models/model_v1/metadata.json')); print('Model:', m['model_version']); print('RMSLE:', m['rmsle']); print('Top 10 Family WAPE:', m['top_10_family_wape'])"

# Start the FastAPI server locally
serve:
	uvicorn api.main:app --host 0.0.0.0 --port 8000

# Run automated tests
test:
	python -m pytest tests/ -v

# Run the complete local workflow
all: setup train evaluate test

# Remove Python cache files
clean:
	find . -type d -name __pycache__ -exec rm -r {} +

# Retrain and automatically create the next model version
retrain:
	@if [ -z "$(CUTOFF)" ]; then echo "Please provide CUTOFF=YYYY-MM-DD"; exit 1; fi
	@VERSION=$$(python -c "from pathlib import Path; import re; nums=[int(m.group(1)) for p in Path('models').glob('model_v*') if (m:=re.fullmatch(r'model_v([0-9]+)',p.name))]; print('model_v'+str(max(nums,default=0)+1))"); \
	echo "Creating new model: $$VERSION"; \
	python -m src.train --version $$VERSION --cutoff "$(CUTOFF)"