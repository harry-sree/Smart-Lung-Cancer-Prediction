import json
import logging
import os
import uuid
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, session
from werkzeug.utils import secure_filename

from upload_training import FEATURES, train_uploaded_dataset

BASE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(BASE, "artifacts")
DEFAULT_ARTIFACTS = os.path.join(ARTIFACTS, "default")
UPLOAD_DIR = os.path.join(BASE, "dataset_uploads")
UPLOAD_ARTIFACTS = os.path.join(ARTIFACTS, "uploaded_datasets")
ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or "replace-this-with-a-long-random-secret"
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(UPLOAD_ARTIFACTS, exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def uploaded_datasets():
    items = []
    try:
        names = os.listdir(UPLOAD_DIR)
    except OSError:
        return items
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(UPLOAD_DIR, name), "r", encoding="utf-8") as handle:
                item = json.load(handle)
            model_path = os.path.join(UPLOAD_ARTIFACTS, item["id"], "models.joblib")
            if os.path.isfile(model_path):
                items.append(item)
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception("Could not read uploaded dataset metadata: %s", name)
    return sorted(items, key=lambda item: item.get("uploaded_at", ""), reverse=True)


def load_models(dataset_id=None):
    artifact_dir = DEFAULT_ARTIFACTS if not dataset_id else os.path.join(UPLOAD_ARTIFACTS, dataset_id)
    model_path = os.path.join(artifact_dir, "models.joblib")
    result_path = os.path.join(artifact_dir, "results.json")
    if not os.path.isfile(model_path) or not os.path.isfile(result_path):
        return None, None
    try:
        models = joblib.load(model_path)
        with open(result_path, "r", encoding="utf-8") as handle:
            results = json.load(handle)
        return models, results
    except Exception:
        logger.exception("Unable to load model artifacts from %s", artifact_dir)
        return None, None


def active_dataset_id():
    dataset_id = session.get("active_dataset_id")
    if not dataset_id:
        return None
    if any(item["id"] == dataset_id for item in uploaded_datasets()):
        return dataset_id
    session.pop("active_dataset_id", None)
    return None


@app.route("/")
def home():
    requested = request.args.get("dataset")
    if requested == "default":
        session.pop("active_dataset_id", None)
    elif requested and any(item["id"] == requested for item in uploaded_datasets()):
        session["active_dataset_id"] = requested

    selected_id = active_dataset_id()
    _, results = load_models(selected_id)
    datasets = [{"id": "default", "name": "First uploaded dataset (dataset.csv) — Default"}] + uploaded_datasets()
    active_name = "First uploaded dataset (dataset.csv) — Default"
    if selected_id:
        active_name = next((item["original_filename"] for item in datasets if item["id"] == selected_id), "Uploaded dataset")
    return render_template("index.html", results=results, datasets=datasets,
                           selected_dataset_id=selected_id or "default", active_dataset_name=active_name)


@app.route("/health")
def health():
    _, results = load_models(None)
    if results is None:
        return jsonify({"status": "error", "message": "Default models are not available. Check the Render build logs."}), 503
    return jsonify({"status": "ok", "default_dataset": "data/default_dataset.csv", "models": list(results["results"].keys())})


@app.route("/upload-dataset", methods=["POST"])
def upload_dataset():
    uploaded_file = request.files.get("dataset_file")
    if uploaded_file is None or not uploaded_file.filename:
        return jsonify({"error": "Please choose a CSV or Excel dataset."}), 400
    if not allowed_file(uploaded_file.filename):
        return jsonify({"error": "Unsupported file type. Upload CSV, XLSX or XLS."}), 400

    dataset_id = uuid.uuid4().hex
    safe_name = secure_filename(uploaded_file.filename)
    if not safe_name or "." not in safe_name:
        return jsonify({"error": "Invalid filename."}), 400
    stored_name = f"{dataset_id}_{safe_name}"
    file_path = os.path.join(UPLOAD_DIR, stored_name)
    artifact_dir = os.path.join(UPLOAD_ARTIFACTS, dataset_id)
    try:
        uploaded_file.save(file_path)
        results = train_uploaded_dataset(file_path, artifact_dir)
        metadata = {
            "id": dataset_id,
            "original_filename": safe_name,
            "stored_filename": stored_name,
            "uploaded_at": datetime.now().isoformat(timespec="seconds"),
            "records": results["dataset"]["clean_records"],
            "columns": len(FEATURES) + 1,
            "best_model": results["best_model"],
        }
        with open(os.path.join(UPLOAD_DIR, f"{dataset_id}.json"), "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        session["active_dataset_id"] = dataset_id
        return jsonify({"message": "Dataset uploaded and all 6 selected models trained successfully.", "dataset": metadata})
    except Exception as error:
        logger.exception("Dataset upload/training failed")
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except OSError:
            logger.exception("Could not remove failed dataset upload")
        import shutil
        shutil.rmtree(artifact_dir, ignore_errors=True)
        return jsonify({"error": f"Dataset processing failed: {str(error)}"}), 400


@app.route("/select-dataset", methods=["POST"])
def select_dataset():
    data = request.get_json(silent=True) or request.form
    dataset_id = data.get("dataset_id", "default")
    if dataset_id == "default":
        session.pop("active_dataset_id", None)
        return jsonify({"message": "First uploaded dataset selected as default."})
    if not any(item["id"] == dataset_id for item in uploaded_datasets()):
        return jsonify({"error": "Selected dataset was not found or has not been trained."}), 404
    session["active_dataset_id"] = dataset_id
    return jsonify({"message": "Uploaded dataset selected."})


@app.route("/predict", methods=["POST"])
def predict():
    models, results = load_models(active_dataset_id())
    if models is None:
        return jsonify({"error": "Models are unavailable. Check deployment build logs."}), 503
    data = request.get_json(silent=True) or {}
    try:
        patient = {"GENDER": str(data["GENDER"]).strip().upper(), "AGE": int(data["AGE"])}
        for feature in FEATURES[2:]:
            patient[feature] = int(data[feature])
        if patient["GENDER"] not in ["M", "F"]:
            raise ValueError("Select a valid gender.")
        if not 1 <= patient["AGE"] <= 110:
            raise ValueError("Enter a valid age.")
        if any(patient[feature] not in [1, 2] for feature in FEATURES[2:]):
            raise ValueError("Invalid symptom selection.")
        patient_data = pd.DataFrame([patient], columns=FEATURES)
        selected_model = data.get("model") or results["best_model"]
        if selected_model not in models:
            raise ValueError("Invalid model selection.")
        model = models[selected_model]
        prediction = int(model.predict(patient_data)[0])
        probability = float(model.predict_proba(patient_data)[0][1])
        return jsonify({"prediction": "YES" if prediction == 1 else "NO",
                        "probability": round(probability * 100, 2), "model": selected_model,
                        "message": "Model classified the input as YES." if prediction == 1 else "Model classified the input as NO.",
                        "disclaimer": "Educational prediction only. This is not a medical diagnosis."})
    except (KeyError, TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed due to an internal server error. Check Render logs."}), 500


@app.route("/api/analytics")
def analytics():
    _, results = load_models(active_dataset_id())
    if results is None:
        return jsonify({"error": "Models are not trained for the selected dataset."}), 503
    return jsonify(results)


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "File is too large. Maximum upload size is 50 MB."}), 413


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    logger.exception("Unhandled application error", exc_info=error)
    if request.path.startswith(("/upload-dataset", "/predict", "/select-dataset", "/api/")):
        return jsonify({"error": "Internal server error. Please check the Render service logs."}), 500
    return "An internal server error occurred. Please check the application logs.", 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
