"""Train the bundled first-uploaded dataset during the Render build."""
import os
from upload_training import train_uploaded_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "data", "default_dataset.csv")
ARTIFACTS = os.path.join(BASE_DIR, "artifacts", "default")

if not os.path.isfile(DATASET):
    raise FileNotFoundError(f"Bundled default dataset not found: {DATASET}")

results = train_uploaded_dataset(DATASET, ARTIFACTS)
print("Default dataset training completed.")
print(f"Records: {results['dataset']['clean_records']}")
print(f"Best model: {results['best_model']}")
print(f"Models: {', '.join(results['results'].keys())}")
