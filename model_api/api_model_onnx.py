"""
API d'inférence (ONNX Runtime) : mêmes routes et même JSON que api_model.py (Keras),
donc bot.py n'a pas à changer. Pas de TensorFlow ni de PyTorch dans l'image :
seulement numpy + onnxruntime, qui existent pour amd64 ET arm64 (Raspberry Pi).

Lancement (voir Dockerfile.onnx) :
    gunicorn -w 1 --threads 4 -b 0.0.0.0:5000 model_api.api_model_onnx:app
"""

import json
import logging
import os

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request

from tools.features import (
    FEATURE_NAMES,
    N_FEATURES,
    N_RAW,
    WINDOW,
    apply_scaler,
    compute_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

app = Flask(__name__)

# ===================== Chargement modèle & métadonnées =====================
MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/intraday_transformer.onnx")
META_PATH = os.getenv("META_PATH", "/app/models/meta.json")

log.info(f"Chargement des métadonnées : {META_PATH}")
with open(META_PATH) as f:
    meta = json.load(f)

# Garde-fou : le modèle doit avoir été entraîné avec les mêmes features que le code actuel
if (
    meta["n_raw_bars"] != N_RAW
    or meta["feature_names"] != FEATURE_NAMES
    or meta["window"] != WINDOW
):
    raise RuntimeError(
        "meta.json incompatible avec tools/features.py — ré-entraîne le modèle "
        "ou aligne les versions du code."
    )

log.info(f"Chargement du modèle : {MODEL_PATH}")
_opts = ort.SessionOptions()
# Modèle minuscule (~28 000 paramètres), une barre toutes les 10 min : un seul thread suffit
# et évite de se disputer les 4 cœurs du Raspberry Pi.
_opts.intra_op_num_threads = 1
_opts.inter_op_num_threads = 1
session = ort.InferenceSession(
    MODEL_PATH, sess_options=_opts, providers=["CPUExecutionProvider"]
)
INPUT_NAME = session.get_inputs()[0].name
OUTPUT_NAME = session.get_outputs()[0].name

SCALER_MEAN = np.array(meta["scaler_mean"], dtype=np.float64)
SCALER_SCALE = np.array(meta["scaler_scale"], dtype=np.float64)
SIGMA = {s.upper(): float(v) for s, v in meta["target_std_by_symbol"].items()}
HORIZON = int(meta["horizon_bars"])
# Seuil de signal en points de base (surchargeable sans ré-entraîner)
THRESHOLD_BPS = float(os.getenv("THRESHOLD_BPS", meta["threshold_bps"]))
EDGE = meta.get("edge_demonstrated")

log.info(
    f"Modèle prêt ✓ — horizon {HORIZON} barres, seuil BUY > {THRESHOLD_BPS:g} bps, "
    f"{len(SIGMA)} symboles, framework={meta.get('framework', 'inconnu')}"
)
if EDGE is not True:
    log.warning(
        "⚠ Aucun edge démontré en walk-forward pour ce modèle "
        f"(edge_demonstrated={EDGE}). N'utilise ce service qu'en paper trading / dry-run."
    )


# ===================== Routes =====================
@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model_version": meta.get("version"),
            "runtime": "onnxruntime",
            "horizon_bars": HORIZON,
            "edge_demonstrated": EDGE,
            "symbols": sorted(SIGMA),
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Attend un JSON :
    {
        "symbol": "NVDA",
        "bars": [[open, high, low, close, volume, average, barCount], ...]
        // 33 lignes exactement : 32 de fenêtre + 1 barre précédente, barres CLOSES,
        // de la plus ancienne à la plus récente
    }
    Retourne le même JSON que api_model.py (current_price, predicted_price, change_pct,
    predicted_return_bps, horizon_bars, signal).
    """
    try:
        data = request.get_json(silent=True)
        if not data or "bars" not in data or "symbol" not in data:
            return jsonify({"error": "Champs 'symbol' et 'bars' requis"}), 400

        symbol = str(data["symbol"]).upper()
        if symbol not in SIGMA:
            return jsonify(
                {
                    "error": f"Symbole inconnu du modèle : {symbol}. Connus : {sorted(SIGMA)}"
                }
            ), 400

        bars = np.array(data["bars"], dtype=np.float64)

        # Features stationnaires (même code que l'entraînement) puis standardisation
        feats = compute_features(bars[np.newaxis])  # (1, 32, 7) ; ValueError si invalide
        X = apply_scaler(feats, SCALER_MEAN, SCALER_SCALE).astype(np.float32)
        assert X.shape[-1] == N_FEATURES

        # InferenceSession.run est thread-safe : pas de verrou nécessaire
        z = float(session.run([OUTPUT_NAME], {INPUT_NAME: X})[0].reshape(-1)[0])

        # Le modèle prédit un rendement normalisé par la volatilité du symbole
        predicted_return = z * SIGMA[symbol]  # fraction (0.0001 = 1 bp)
        current_price = float(bars[-1, 3])
        return_bps = predicted_return * 1e4

        if return_bps > THRESHOLD_BPS:
            signal = "BUY"
        elif return_bps < -THRESHOLD_BPS:
            signal = "SELL"
        else:
            signal = "HOLD"

        return jsonify(
            {
                "symbol": symbol,
                "current_price": round(current_price, 2),
                "predicted_price": round(current_price * (1 + predicted_return), 4),
                "change_pct": round(predicted_return * 100, 4),
                "predicted_return_bps": round(return_bps, 3),
                "horizon_bars": HORIZON,
                "signal": signal,
            }
        )

    except ValueError as e:  # barres invalides : erreur du client, pas du serveur
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        log.error(f"Erreur /predict : {e}")
        return jsonify({"error": "erreur interne"}), 500


if __name__ == "__main__":  # développement uniquement ; en production : gunicorn
    app.run(host="0.0.0.0", port=5000)
