"""
WTI Crude Oil 10-Day Forecast API
Ensemble: LSTM + CNN + LightGBM + Ridge meta-model
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import numpy as np
import pandas as pd
import pickle
import json
import os
import urllib.request
from datetime import datetime, timedelta

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

app = Flask(__name__, static_folder="../frontend", static_url_path="")
CORS(app)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
_cache = {}

# ── Live price fetchers (3 independent sources) ───────────────

def _fetch_yahoo(n):
    """Source 1: Yahoo Finance v8 API (primary)."""
    end   = int(datetime.utcnow().timestamp())
    start = int((datetime.utcnow() - timedelta(days=n * 2)).timestamp())
    for host in ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]:
        url = f"https://{host}/v8/finance/chart/CL=F?interval=1d&period1={start}&period2={end}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())
            result = data["chart"]["result"][0]
            quote  = result["indicators"]["quote"][0]
            closes, opens, highs, lows = quote["close"], quote["open"], quote["high"], quote["low"]
            rows = []
            for i in range(len(closes)):
                if closes[i] is not None:
                    rows.append({
                        "Price": closes[i],
                        "Open":  opens[i] or closes[i],
                        "High":  highs[i] or closes[i],
                        "Low":   lows[i]  or closes[i],
                    })
            if len(rows) >= 60:
                return rows[-n:]
        except Exception:
            continue
    raise RuntimeError("Yahoo Finance unavailable")


def _fetch_stooq(n):
    """Source 2: Stooq (free, no key needed, very stable)."""
    url = "https://stooq.com/q/d/l/?s=cl.f&i=d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        lines = resp.read().decode().strip().splitlines()
    rows = []
    for line in lines[1:]:          # skip header
        parts = line.split(",")
        if len(parts) < 5:
            continue
        try:
            rows.append({
                "Price": float(parts[4]),   # Close
                "Open":  float(parts[1]),
                "High":  float(parts[2]),
                "Low":   float(parts[3]),
            })
        except ValueError:
            continue
    if len(rows) < 60:
        raise RuntimeError("Stooq returned insufficient data")
    return rows[-n:]


def _fetch_alpha_vantage(n):
    """Source 3: Alpha Vantage free tier (WTI via commodity endpoint).
       Works without an API key using the demo key for WTI specifically.
    """
    url = "https://www.alphavantage.co/query?function=WTI&interval=daily&apikey=demo"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())
    entries = data.get("data", [])
    rows = []
    for e in sorted(entries, key=lambda x: x["date"]):
        try:
            p = float(e["value"])
            rows.append({"Price": p, "Open": p, "High": p, "Low": p})
        except (ValueError, KeyError):
            continue
    if len(rows) < 60:
        raise RuntimeError("Alpha Vantage returned insufficient data")
    return rows[-n:]


def _fallback_csv(n):
    """Fallback A: crude_prices.csv from investing.com used during training.
       Stored in models/ — works 100% offline, guaranteed to exist.
    """
    csv_path = os.path.join(MODELS_DIR, "crude_prices.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError("crude_prices.csv not found in models/")

    df = pd.read_csv(csv_path)

    # Normalise column names — investing.com uses "Price", "Open", "High", "Low"
    df.columns = [c.strip() for c in df.columns]

    # Parse and sort by date ascending
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=False, errors="coerce")
        df = df.sort_values("Date")

    # Strip commas from price strings if present  e.g. "1,234.56" → 1234.56
    for col in ["Price", "Open", "High", "Low"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(",", "", regex=False)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Price"])
    rows = df[["Price", "Open", "High", "Low"]].tail(n).to_dict("records")

    if len(rows) < 60:
        raise RuntimeError(f"CSV only has {len(rows)} usable rows")

    return rows


def _fallback_npy(n):
    """Fallback B: last_sequence.npy saved at end of training notebook."""
    seq_path = os.path.join(MODELS_DIR, "last_sequence.npy")
    if not os.path.exists(seq_path):
        raise FileNotFoundError("last_sequence.npy not found in models/")

    arts      = load_artifacts()
    scaler    = arts["scaler"]
    cfg       = arts["config"]
    price_idx = cfg["price_index"]

    seq  = np.load(seq_path)               # (60, 11) scaled
    real = scaler.inverse_transform(seq)   # (60, 11) original scale
    prices = real[:, price_idx].tolist()
    return [{"Price": p, "Open": p, "High": p, "Low": p} for p in prices]


def fetch_live_wti_prices(n=120):
    """Try 3 live sources, then CSV, then npy — something always works."""
    live_sources = [
        ("Yahoo Finance",  _fetch_yahoo),
        ("Stooq",         _fetch_stooq),
        ("Alpha Vantage", _fetch_alpha_vantage),
    ]
    last_error = None

    for name, fn in live_sources:
        try:
            rows = fn(n)
            print(f"[data] fetched {len(rows)} rows from {name}")
            return rows, name
        except Exception as e:
            print(f"[data] {name} failed: {e}")
            last_error = e

    # Live feeds all failed — try offline fallbacks
    for name, fn in [("Historical CSV (offline)", _fallback_csv),
                     ("Saved training sequence", _fallback_npy)]:
        try:
            rows = fn(n)
            print(f"[data] using offline fallback: {name}")
            return rows, name
        except Exception as e:
            print(f"[data] {name} failed: {e}")

    raise RuntimeError(
        f"All data sources failed. Last live error: {last_error}"
    )


# ── Feature builder ───────────────────────────────────────────
def build_features(rows):
    df = pd.DataFrame(rows)
    df["Change %"]     = df["Price"].pct_change()
    df["ma_5"]         = df["Price"].rolling(5).mean()
    df["ma_20"]        = df["Price"].rolling(20).mean()
    df["momentum"]     = df["Price"].pct_change(periods=5)
    df["volatility"]   = df["Price"].rolling(10).std()
    df["price_change"] = df["Price"].pct_change()

    delta  = df["Price"].diff()
    gain   = delta.clip(lower=0).rolling(14).mean()
    loss   = (-delta.clip(upper=0)).rolling(14).mean()
    rs     = gain / (loss + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))

    df = df.bfill().ffill().fillna(0)

    feature_order = ['Price','Open','High','Low','Change %',
                     'ma_5','ma_20','RSI','momentum','volatility','price_change']
    return df[feature_order].values


# ── Model loader ──────────────────────────────────────────────
def load_artifacts():
    if _cache:
        return _cache

    config_path = os.path.join(MODELS_DIR, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError("Models not found. Copy your models/ folder first.")

    with open(config_path) as f:
        _cache["config"] = json.load(f)

    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "rb") as f:
        _cache["scaler"] = pickle.load(f)

    with open(os.path.join(MODELS_DIR, "lgb_model.pkl"), "rb") as f:
        _cache["lgb"] = pickle.load(f)

    with open(os.path.join(MODELS_DIR, "ridge_meta_model.pkl"), "rb") as f:
        _cache["ridge"] = pickle.load(f)

    if TF_AVAILABLE:
        try:
            _cache["lstm"] = tf.keras.models.load_model(
                os.path.join(MODELS_DIR, "lstm_model.h5"), compile=False
            )
            _cache["cnn"] = tf.keras.models.load_model(
                os.path.join(MODELS_DIR, "cnn_model.h5"), compile=False
            )
        except Exception as e:
            print(f"TF models failed to load: {e}")

    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            _cache["metrics"] = json.load(f)

    return _cache


# ── Forecast engine ───────────────────────────────────────────
def run_forecast(rows: list) -> dict:
    arts       = load_artifacts()
    cfg        = arts["config"]
    scaler     = arts["scaler"]
    seq_len    = cfg["seq_len"]
    horizon    = cfg["forecast_horizon"]
    price_idx  = cfg["price_index"]
    n_features = len(cfg["total_fet"])

    features   = build_features(rows)

    if len(features) < seq_len:
        raise ValueError(f"Need at least {seq_len} rows of data, got {len(features)}.")

    features   = features[-seq_len:]
    last_price = float(features[-1, price_idx])

    scaled  = scaler.transform(features)
    x_input = scaled[np.newaxis, :, :]
    x_flat  = x_input.reshape(1, -1)

    if TF_AVAILABLE and "lstm" in arts and "cnn" in arts:
        lstm_pred = arts["lstm"].predict(x_input, verbose=0).reshape(1, horizon, n_features)
        cnn_pred  = arts["cnn"].predict(x_input, verbose=0).reshape(1, horizon, n_features)
    else:
        returns  = np.diff(features[:, price_idx]) / features[:-1, price_idx]
        avg_ret  = float(np.mean(returns[-10:]))
        fallback = np.tile(features[-1:], (horizon, 1)).copy()
        p = last_price
        for t in range(horizon):
            p = p * (1 + avg_ret * (0.9 ** t))
            fallback[t, price_idx] = p
        fallback_scaled = scaler.transform(fallback)[np.newaxis]
        lstm_pred = fallback_scaled
        cnn_pred  = fallback_scaled

    lgb_pred = arts["lgb"].predict(x_flat).reshape(1, horizon, n_features)

    X_meta = np.concatenate([
        lstm_pred.reshape(1, -1),
        cnn_pred.reshape(1, -1),
        lgb_pred.reshape(1, -1)
    ], axis=1)

    ensemble_scaled = arts["ridge"].predict(X_meta).reshape(horizon, n_features)
    ensemble_orig   = scaler.inverse_transform(ensemble_scaled)
    forecast_prices = ensemble_orig[:, price_idx].tolist()

    clamped = []
    prev = last_price
    for p in forecast_prices:
        if abs(p - last_price) / last_price > 0.25:
            p = prev * (1 + np.sign(p - prev) * 0.01)
        clamped.append(round(p, 2))
        prev = p

    dates, d = [], datetime.today() + timedelta(days=1)
    while len(dates) < horizon:
        if d.weekday() < 5:
            dates.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=1)

    return {
        "dates":        dates,
        "prices":       clamped,
        "last_actual":  round(last_price, 2),
        "model":        "LSTM + CNN + LightGBM + Ridge Ensemble" if (TF_AVAILABLE and "lstm" in arts) else "LightGBM + Ridge Ensemble",
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }


# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

@app.route("/api/health", methods=["GET"])
def health():
    models_ready = os.path.exists(os.path.join(MODELS_DIR, "config.json"))
    return jsonify({"status": "ok", "models_loaded": models_ready, "tf_available": TF_AVAILABLE})

@app.route("/api/metrics", methods=["GET"])
def metrics():
    try:
        arts = load_artifacts()
        return jsonify(arts.get("metrics", {}))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/forecast/auto", methods=["GET"])
def forecast_auto():
    try:
        rows, source = fetch_live_wti_prices(120)
    except Exception as e:
        return jsonify({"error": f"All data sources failed: {e}"}), 503
    try:
        result = run_forecast(rows)
        result["source"] = source
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/forecast", methods=["POST"])
def forecast():
    body = request.get_json(force=True, silent=True) or {}
    rows = body.get("rows", [])
    if not rows:
        prices = body.get("prices", [])
        if prices:
            rows = [{"Price": p, "Open": p, "High": p, "Low": p} for p in prices]
    if not rows:
        return jsonify({"error": "Provide 'rows' or 'prices' in request body."}), 400
    try:
        return jsonify(run_forecast(rows))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
