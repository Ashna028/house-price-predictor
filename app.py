"""HomeValue — House Price Predictor (Flask app).

Run:  python app.py   then open http://127.0.0.1:5000
"""

from __future__ import annotations

import csv
import io
import os
import sqlite3
from datetime import datetime, timezone

from flask import Flask, Response, jsonify, render_template, request

from price_engine import EXAMPLES, FEATURES, get_model

app = Flask(__name__)
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history.db")


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               created_at TEXT, area_sqft REAL, bedrooms REAL, bathrooms REAL,
               neighbourhood TEXT, condition TEXT, price INTEGER,
               price_per_sqft INTEGER, model TEXT)"""
    )
    return conn


def save_prediction(result: dict) -> None:
    home = result["home"]
    with db() as conn:
        conn.execute(
            "INSERT INTO predictions (created_at, area_sqft, bedrooms, bathrooms,"
            " neighbourhood, condition, price, price_per_sqft, model)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             home["area_sqft"], home["bedrooms"], home["bathrooms"],
             home["neighbourhood"], home["condition"], result["price"],
             result["price_per_sqft"], result["model"]),
        )


@app.route("/")
def index():
    model = get_model()
    return render_template(
        "index.html",
        scoreboard=model.scoreboard,
        best_name=model.best_name,
        test_size=model.test_size,
        median_price=round(model.median_price),
        typical_error=round(model.typical_error),
        importance=model.feature_importance,
        examples=EXAMPLES,
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        result = get_model().predict_one(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    save_prediction(result)
    return jsonify(result)


@app.route("/api/batch", methods=["POST"])
def batch():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify({"error": "Please choose a CSV file first."}), 400
    try:
        text = upload.read().decode("utf-8-sig")
    except UnicodeDecodeError:
        return jsonify({"error": "That file is not readable CSV text."}), 400

    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or not set(FEATURES).issubset(
            {name.strip() for name in reader.fieldnames}):
        return jsonify({
            "error": "CSV must include these columns: " + ", ".join(FEATURES)
        }), 400

    model = get_model()
    results, errors = [], []
    for line, row in enumerate(reader, start=2):
        cleaned = {key.strip(): (value.strip() if isinstance(value, str) else value)
                   for key, value in row.items() if key}
        try:
            result = model.predict_one(cleaned)
        except ValueError as exc:
            errors.append(f"Row {line}: {exc}")
            continue
        save_prediction(result)
        results.append(result)

    if not results:
        return jsonify({"error": "No valid rows found. " + " ".join(errors[:3])}), 400
    results.sort(key=lambda r: r["price"], reverse=True)
    return jsonify({"results": results, "errors": errors,
                    "count": len(results)})


@app.route("/api/sample.csv")
def sample_csv():
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FEATURES)
    writer.writeheader()
    for example in EXAMPLES.values():
        writer.writerow({field: example[field] for field in FEATURES})
    writer.writerow({
        "area_sqft": 1800, "bedrooms": 3, "bathrooms": 2, "age_years": 8,
        "floors": 2, "garage_spaces": 1, "distance_to_city_km": 6,
        "school_rating": 8.1, "neighbourhood": "Premium", "condition": "Good",
    })
    return Response(buffer.getvalue(), mimetype="text/csv", headers={
        "Content-Disposition": "attachment; filename=homevalue_sample.csv"})


@app.route("/api/history")
def history():
    with db() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT 20").fetchall()
    return jsonify({"history": [dict(row) for row in rows]})


@app.route("/api/history.csv")
def history_csv():
    with db() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC").fetchall()
    buffer = io.StringIO()
    fields = ["id", "created_at", "area_sqft", "bedrooms", "bathrooms",
              "neighbourhood", "condition", "price", "price_per_sqft", "model"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row[field] for field in fields})
    return Response(buffer.getvalue(), mimetype="text/csv", headers={
        "Content-Disposition": "attachment; filename=homevalue_history.csv"})


if __name__ == "__main__":
    get_model()  # train once at startup so the first click feels instant
    app.run(host="127.0.0.1", port=5000, debug=False)
