"""
app.py — Reddit Fake Profile Detector: Flask Application
=========================================================
Endpoints
---------
  GET  /              → Serve frontend HTML
  POST /api/predict   → Run prediction pipeline
  GET  /api/health    → Health check
  GET  /api/demo      → Pre-built demo profiles (no API needed)

Run:
    python app.py
"""

import os
import sys
import json
import time
import random
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

# Lazy-load predictor to avoid startup cost during import
_predictor = None

def get_predictor():
    global _predictor
    if _predictor is None:
        from utils.predictor import predict
        _predictor = predict
    return _predictor


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "timestamp": time.time()})


@app.route("/api/predict", methods=["POST"])
def predict_route():
    """
    Body: { "username": "<reddit_username>" }
    Returns: full prediction JSON (see utils/predictor.py)
    """
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip().lstrip("u/")

    if not username:
        return jsonify({"error": "Username is required"}), 400
    if len(username) < 2 or len(username) > 40:
        return jsonify({"error": "Username must be 2–40 characters"}), 422
    if not username.replace("_", "").replace("-", "").isalnum():
        return jsonify({"error": "Username contains invalid characters"}), 422

    try:
        predict = get_predictor()
        result  = predict(username)
        return jsonify(result)
    except Exception as exc:
        app.logger.error(f"Prediction error for u/{username}: {exc}")
        return jsonify({"error": f"Prediction failed: {str(exc)}"}), 500


@app.route("/api/demo")
def demo_profiles():
    """Return a list of pre-built demo profiles for the UI."""
    profiles = [
        {
            "username": "CryptoBot9834",
            "description": "Obvious spam bot",
            "expected": "Fake",
        },
        {
            "username": "HappyFox42",
            "description": "Active community member",
            "expected": "Genuine",
        },
        {
            "username": "usr77291048",
            "description": "Suspicious new account",
            "expected": "Fake",
        },
        {
            "username": "CleverWolf",
            "description": "Long-standing Redditor",
            "expected": "Genuine",
        },
        {
            "username": "promo_deals_77",
            "description": "Marketing account",
            "expected": "Fake",
        },
    ]
    return jsonify(profiles)


# ── Entry ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "development") == "development"
    print(f"\n  Reddit Fake Profile Detector")
    print(f"  ──────────────────────────────")
    print(f"  http://localhost:{port}")
    print(f"  POST http://localhost:{port}/api/predict\n")
    app.run(debug=debug, host="0.0.0.0", port=port)
