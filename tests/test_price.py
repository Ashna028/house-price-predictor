"""HomeValue tests: engine quality, examples, validation, Flask routes."""

import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from price_engine import EXAMPLES, generate_dataset, get_model  # noqa: E402


def test_dataset_is_reproducible():
    rows_a, prices_a = generate_dataset(n=200)
    rows_b, prices_b = generate_dataset(n=200)
    assert rows_a == rows_b
    assert (prices_a == prices_b).all()
    assert (prices_a > 0).all()


def test_best_model_is_accurate():
    model = get_model()
    best = model.scoreboard[0]
    assert best["r2"] > 0.90
    # Average error stays near a tenth of the median home price.
    assert best["mae"] < 0.15 * model.median_price
    assert model.best_name == best["model"]
    assert len(model.scoreboard) == 3


def test_examples_price_in_order():
    model = get_model()
    luxury = model.predict_one(EXAMPLES["luxury"])["price"]
    family = model.predict_one(EXAMPLES["family"])["price"]
    starter = model.predict_one(EXAMPLES["starter"])["price"]
    assert luxury > family > starter
    assert luxury > 1_500_000
    assert starter < 250_000


def test_prediction_shape_and_drivers():
    result = get_model().predict_one(EXAMPLES["luxury"])
    assert result["range_low"] < result["price"] < result["range_high"]
    assert result["price_per_sqft"] > 0
    assert result["drivers"]["up"]
    assert result["drivers"]["down"]


def test_bigger_home_costs_more():
    model = get_model()
    base = dict(EXAMPLES["family"])
    bigger = dict(base, area_sqft=base["area_sqft"] * 2)
    assert model.predict_one(bigger)["price"] > model.predict_one(base)["price"]


def test_validation_rejects_bad_input():
    model = get_model()
    for bad in (dict(EXAMPLES["family"], area_sqft=50),
                dict(EXAMPLES["family"], neighbourhood="Moon"),
                dict(EXAMPLES["family"], bedrooms="many")):
        try:
            model.predict_one(bad)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {bad}")


def test_flask_routes(tmp_path, monkeypatch):
    import app as flask_app

    monkeypatch.setattr(flask_app, "DB_PATH", str(tmp_path / "test.db"))
    client = flask_app.app.test_client()

    home = client.get("/")
    assert home.status_code == 200
    assert b"HomeValue" in home.data

    ok = client.post("/api/predict", json=EXAMPLES["family"])
    assert ok.status_code == 200
    assert ok.get_json()["price"] > 0

    bad = client.post("/api/predict", json={"area_sqft": 10})
    assert bad.status_code == 400

    sample = client.get("/api/sample.csv")
    assert sample.status_code == 200
    assert b"area_sqft" in sample.data

    batch = client.post(
        "/api/batch",
        data={"file": (io.BytesIO(sample.data), "sample.csv")},
        content_type="multipart/form-data",
    )
    assert batch.status_code == 200
    payload = batch.get_json()
    assert payload["count"] == 4
    prices = [r["price"] for r in payload["results"]]
    assert prices == sorted(prices, reverse=True)

    history = client.get("/api/history")
    assert history.status_code == 200
    assert len(history.get_json()["history"]) >= 5

    export = client.get("/api/history.csv")
    assert export.status_code == 200
    assert b"price_per_sqft" in export.data
