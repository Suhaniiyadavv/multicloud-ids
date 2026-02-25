import os
import json
import zipfile
from datetime import datetime

import numpy as np
import joblib
from flask import Flask, request, jsonify
import tensorflow as tf

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

AE_ORIG_PATH = os.path.join(BASE_DIR, "models", "autoencoder.keras")
AE_PATCHED_PATH = os.path.join(BASE_DIR, "models", "autoencoder_patched.keras")

SK_MODEL_PATH = os.path.join(BASE_DIR, "models", "multiclass_model.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")

AE_FEATURE_COLS_PATH = os.path.join(BASE_DIR, "models", "ae_feature_cols.pkl")
AE_IMPUTER_PATH = os.path.join(BASE_DIR, "models", "ae_imputer.pkl")
AE_SCALER_PATH = os.path.join(BASE_DIR, "models", "ae_scaler.pkl")
AE_THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "ae_threshold.pkl")

# -----------------------------
# Patch .keras file to remove quantization_config
# -----------------------------
def _remove_key_recursive(obj, key_name: str):
    if isinstance(obj, dict):
        obj.pop(key_name, None)
        for v in obj.values():
            _remove_key_recursive(v, key_name)
    elif isinstance(obj, list):
        for item in obj:
            _remove_key_recursive(item, key_name)

def patch_keras_file_remove_quantization_config(src_path: str, dst_path: str):
    if os.path.exists(dst_path):
        return
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Original autoencoder not found: {src_path}")

    print(f"[PATCH] Creating patched model: {dst_path}")
    with zipfile.ZipFile(src_path, "r") as zin:
        with zipfile.ZipFile(dst_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.endswith("config.json"):
                    cfg = json.loads(data.decode("utf-8"))
                    _remove_key_recursive(cfg, "quantization_config")
                    data = json.dumps(cfg).encode("utf-8")
                    print("[PATCH] Removed quantization_config from config.json")
                zout.writestr(item, data)
    print("[PATCH] Patched model created successfully!")

# -----------------------------
# Load models + preprocessors
# -----------------------------
print("Loading models...")

patch_keras_file_remove_quantization_config(AE_ORIG_PATH, AE_PATCHED_PATH)
ae_model = tf.keras.models.load_model(AE_PATCHED_PATH, compile=False)

sk_model = joblib.load(SK_MODEL_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)

ae_feature_cols = joblib.load(AE_FEATURE_COLS_PATH)   # expected feature names
ae_imputer = joblib.load(AE_IMPUTER_PATH)
ae_scaler = joblib.load(AE_SCALER_PATH)
ae_threshold = joblib.load(AE_THRESHOLD_PATH)

if isinstance(ae_threshold, (list, np.ndarray)):
    ae_threshold = float(np.array(ae_threshold).reshape(-1)[0])
else:
    ae_threshold = float(ae_threshold)

print("Models loaded successfully!")
print("AE threshold:", ae_threshold)
print("First 25 AE feature columns:")
for c in ae_feature_cols[:25]:
    print(" -", c)

# -----------------------------
# Key mapping: your JSON -> model columns
# Add more mappings once you see your real columns
# -----------------------------
KEY_MAP = {
    "failed_logins": ["failed_logins", "failed_login_count", "login_failures", "failed_auth", "ssh_failed_logins"],
    "bytes_in": ["bytes_in", "rx_bytes", "in_bytes", "bytes_received"],
    "bytes_out": ["bytes_out", "tx_bytes", "out_bytes", "bytes_sent"],
    "dest_port": ["dest_port", "dst_port", "port", "destination_port"],
    "src_port": ["src_port", "source_port"],
    "duration": ["duration", "session_duration", "conn_duration"],
    "anomaly_score": ["anomaly_score", "score", "anom_score"],
}

def normalize_event_keys(event: dict) -> dict:
    """
    If model expects different column names, try to map common keys into them.
    We only map if the target column exists in ae_feature_cols.
    """
    out = dict(event)

    cols_set = set(ae_feature_cols)

    for user_key, possible_cols in KEY_MAP.items():
        if user_key in event:
            for col in possible_cols:
                if col in cols_set:
                    out[col] = event[user_key]
                    break

    return out

# -----------------------------
# Preprocessing + scoring
# -----------------------------
def build_feature_vector(event: dict) -> np.ndarray:
    """
    Builds 1xN following ae_feature_cols. Missing -> NaN -> imputer handles.
    """
    row = []
    for col in ae_feature_cols:
        val = event.get(col, None)
        if val is None:
            row.append(np.nan)
        else:
            try:
                row.append(float(val))
            except Exception:
                row.append(np.nan)
    return np.array(row, dtype=np.float32).reshape(1, -1)

def preprocess(X: np.ndarray) -> np.ndarray:
    X_imp = ae_imputer.transform(X)
    X_scaled = ae_scaler.transform(X_imp)
    return X_scaled.astype(np.float32)

def reconstruction_error(x_scaled: np.ndarray) -> float:
    recon = ae_model.predict(x_scaled, verbose=0)
    return float(np.mean(np.square(x_scaled - recon)))

def severity_from_ae(err: float) -> str:
    if err >= ae_threshold * 1.5:
        return "High"
    elif err >= ae_threshold:
        return "Medium"
    else:
        return "Low"

def risk_score(sev: str) -> int:
    return {"Low": 25, "Medium": 60, "High": 85}.get(sev, 25)

# -----------------------------
# Flask
# -----------------------------
app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "Multi-Cloud IDS Running",
        "time_utc": datetime.utcnow().isoformat(),
        "autoencoder": True,
        "sk_model": True,
        "label_encoder": True,
        "ae_threshold": ae_threshold,
        "feature_count": len(ae_feature_cols),
    })

@app.route("/features", methods=["GET"])
def features():
    return jsonify({
        "feature_count": len(ae_feature_cols),
        "first_50_features": ae_feature_cols[:50],
        "note": "These are the exact column names your model expects."
    })

@app.route("/predict", methods=["POST"])
def predict():
    raw = request.get_json(force=True)

    # Map your JSON keys into expected model feature columns
    event = normalize_event_keys(raw)

    X = build_feature_vector(event)
    Xs = preprocess(X)

    err = reconstruction_error(Xs)

    pred = sk_model.predict(Xs)[0]
    try:
        pred_label = str(label_encoder.inverse_transform([pred])[0])
    except Exception:
        pred_label = str(pred)

    sev = severity_from_ae(err)
    risk = risk_score(sev)

    if pred_label.lower() not in ("benign", "normal", "safe"):
        risk = min(100, risk + 10)

    return jsonify({
        "timestamp_utc": datetime.utcnow().isoformat(),
        "cloud": raw.get("cloud"),
        "asset": raw.get("asset"),
        "incident_id": raw.get("incident_id"),
        "ml_class": pred_label,
        "reconstruction_error": err,
        "ae_threshold": ae_threshold,
        "severity": sev,
        "risk_score": risk,
        "confidence": 90,
        "mapped_keys_note": "If severity never changes, your JSON keys are not matching ae_feature_cols. Check /features."
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)