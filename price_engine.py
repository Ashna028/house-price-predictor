"""HomeValue engine: dataset generation, model training, prediction.

A reproducible synthetic housing dataset mirrors real property pricing
patterns: bigger homes cost more, premium neighbourhoods carry a premium,
age plus distance pull the price down, condition plus school quality push
it up. Three regressors race on held-out homes. The winner serves live
predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
N_HOMES = 5000

NUMERIC_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "floors",
    "garage_spaces",
    "distance_to_city_km",
    "school_rating",
]
CATEGORICAL_FEATURES = ["neighbourhood", "condition"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

NEIGHBOURHOODS = ["Premium", "Standard", "Budget"]
CONDITIONS = ["Excellent", "Good", "Fair", "Needs work"]

# Plausible input ranges. The API validates against these bounds.
BOUNDS = {
    "area_sqft": (300, 12000),
    "bedrooms": (1, 10),
    "bathrooms": (1, 8),
    "age_years": (0, 80),
    "floors": (1, 4),
    "garage_spaces": (0, 4),
    "distance_to_city_km": (0, 60),
    "school_rating": (1, 10),
}

EXAMPLES = {
    "luxury": {
        "label": "Luxury villa",
        "area_sqft": 6500, "bedrooms": 6, "bathrooms": 5, "age_years": 3,
        "floors": 3, "garage_spaces": 3, "distance_to_city_km": 4,
        "school_rating": 9.4, "neighbourhood": "Premium", "condition": "Excellent",
    },
    "family": {
        "label": "Family home",
        "area_sqft": 2400, "bedrooms": 4, "bathrooms": 3, "age_years": 12,
        "floors": 2, "garage_spaces": 2, "distance_to_city_km": 9,
        "school_rating": 7.6, "neighbourhood": "Standard", "condition": "Good",
    },
    "starter": {
        "label": "Starter home",
        "area_sqft": 950, "bedrooms": 2, "bathrooms": 1, "age_years": 28,
        "floors": 1, "garage_spaces": 0, "distance_to_city_km": 18,
        "school_rating": 5.8, "neighbourhood": "Budget", "condition": "Fair",
    },
}


def generate_dataset(n: int = N_HOMES, seed: int = SEED):
    """Return (rows, prices). Rows are feature dicts. Prices are in USD."""
    rng = np.random.default_rng(seed)

    neighbourhood = rng.choice(NEIGHBOURHOODS, size=n, p=[0.25, 0.5, 0.25])
    condition = rng.choice(CONDITIONS, size=n, p=[0.2, 0.45, 0.25, 0.10])

    # Premium areas hold bigger, newer homes closer to the city.
    area_base = np.where(neighbourhood == "Premium", 3400,
                         np.where(neighbourhood == "Standard", 2200, 1400))
    area = np.clip(rng.normal(area_base, 900), 350, 11000)
    bedrooms = np.clip(np.round(area / 650 + rng.normal(0, 0.8, n)), 1, 9)
    bathrooms = np.clip(np.round(bedrooms * rng.uniform(0.5, 0.9, n)), 1, 7)
    age = np.clip(rng.gamma(2.2, 9, n), 0, 75)
    floors = rng.choice([1, 2, 3], size=n, p=[0.4, 0.45, 0.15])
    garage = rng.choice([0, 1, 2, 3], size=n, p=[0.25, 0.35, 0.3, 0.1])
    distance = np.clip(rng.gamma(2.0, 6, n), 0.5, 55)
    school = np.clip(rng.normal(
        np.where(neighbourhood == "Premium", 8.6,
                 np.where(neighbourhood == "Standard", 7.0, 5.4)), 1.1), 1, 10)

    price_per_sqft = np.where(neighbourhood == "Premium", 310,
                              np.where(neighbourhood == "Standard", 195, 125))
    condition_factor = np.select(
        [condition == "Excellent", condition == "Good", condition == "Fair"],
        [1.14, 1.0, 0.88], default=0.74)

    price = (
        area * price_per_sqft
        + bedrooms * 9000
        + bathrooms * 14000
        + garage * 11000
        + (floors - 1) * 16000
        + school * 7000
        - age * 1400
        - distance * 2600
    ) * condition_factor
    price = np.clip(price * rng.normal(1.0, 0.10, n), 25000, None)

    rows = []
    for i in range(n):
        rows.append({
            "area_sqft": float(round(area[i])),
            "bedrooms": int(bedrooms[i]),
            "bathrooms": int(bathrooms[i]),
            "age_years": float(round(age[i], 1)),
            "floors": int(floors[i]),
            "garage_spaces": int(garage[i]),
            "distance_to_city_km": float(round(distance[i], 1)),
            "school_rating": float(round(school[i], 1)),
            "neighbourhood": str(neighbourhood[i]),
            "condition": str(condition[i]),
        })
    return rows, price


def _matrix(rows):
    """Feature matrix as a list of lists in FEATURES order (no pandas needed)."""
    return [[row[f] for f in FEATURES] for row in rows]


def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer([
        ("num", numeric, list(range(len(NUMERIC_FEATURES)))),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         list(range(len(NUMERIC_FEATURES), len(FEATURES)))),
    ])


class HomeValueModel:
    """Trains three regressors once, keeps the best by held-out MAE."""

    def __init__(self):
        rows, prices = generate_dataset()
        X_train, X_test, y_train, y_test = train_test_split(
            _matrix(rows), prices, test_size=0.2, random_state=SEED)

        candidates = {
            "Ridge Regression": Pipeline([
                ("prep", _preprocessor(scale_numeric=True)),
                ("model", Ridge(alpha=10.0)),
            ]),
            "Random Forest": Pipeline([
                ("prep", _preprocessor(scale_numeric=False)),
                ("model", RandomForestRegressor(
                    n_estimators=300, max_depth=18, min_samples_leaf=2,
                    n_jobs=-1, random_state=SEED)),
            ]),
            "Gradient Boosting": Pipeline([
                ("prep", _preprocessor(scale_numeric=False)),
                ("model", GradientBoostingRegressor(
                    n_estimators=350, learning_rate=0.06, max_depth=3,
                    random_state=SEED)),
            ]),
        }

        self.scoreboard = []
        self.models = {}
        for name, pipe in candidates.items():
            pipe.fit(X_train, y_train)
            predicted = pipe.predict(X_test)
            self.models[name] = pipe
            self.scoreboard.append({
                "model": name,
                "mae": float(mean_absolute_error(y_test, predicted)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
                "r2": float(r2_score(y_test, predicted)),
            })

        self.scoreboard.sort(key=lambda s: s["mae"])
        self.best_name = self.scoreboard[0]["model"]
        self.best = self.models[self.best_name]
        self.test_size = len(y_test)
        # Typical error of the live model. Used for the honest price range.
        self.typical_error = self.scoreboard[0]["mae"]
        self.median_price = float(np.median(prices))
        self.feature_importance = self._importance()

    def _importance(self):
        """Readable feature importance from a tree model on the scoreboard."""
        for name in ("Random Forest", "Gradient Boosting"):
            pipe = self.models.get(name)
            if pipe is None:
                continue
            raw = pipe.named_steps["model"].feature_importances_
            labels = list(NUMERIC_FEATURES)
            encoder = pipe.named_steps["prep"].named_transformers_["cat"]
            for feature, categories in zip(CATEGORICAL_FEATURES, encoder.categories_):
                labels += [f"{feature}: {c}" for c in categories]
            grouped = {}
            for label, value in zip(labels, raw):
                key = label.split(":")[0]
                grouped[key] = grouped.get(key, 0.0) + float(value)
            pretty = {
                "area_sqft": "Living area", "bedrooms": "Bedrooms",
                "bathrooms": "Bathrooms", "age_years": "Home age",
                "floors": "Floors", "garage_spaces": "Garage spaces",
                "distance_to_city_km": "Distance to city",
                "school_rating": "School rating",
                "neighbourhood": "Neighbourhood", "condition": "Condition",
            }
            ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
            return [{"feature": pretty.get(k, k), "weight": round(v * 100, 1)}
                    for k, v in ranked]
        return []

    @staticmethod
    def validate(payload: dict) -> dict:
        """Clean one input dict. Raises ValueError with a friendly message."""
        cleaned = {}
        for field, (low, high) in BOUNDS.items():
            if field not in payload or payload[field] in ("", None):
                raise ValueError(f"Missing value for {field}.")
            try:
                value = float(payload[field])
            except (TypeError, ValueError):
                raise ValueError(f"{field} must be a number.")
            if not low <= value <= high:
                raise ValueError(f"{field} must be between {low} and {high}.")
            cleaned[field] = value
        for field, allowed in (("neighbourhood", NEIGHBOURHOODS),
                               ("condition", CONDITIONS)):
            value = str(payload.get(field, "")).strip()
            if value not in allowed:
                raise ValueError(f"{field} must be one of: {', '.join(allowed)}.")
            cleaned[field] = value
        return cleaned

    def predict_one(self, payload: dict) -> dict:
        home = self.validate(payload)
        price = float(self.best.predict(_matrix([home]))[0])
        price = max(price, 10000.0)
        margin = self.typical_error
        return {
            "price": round(price),
            "range_low": round(max(price - margin, 10000)),
            "range_high": round(price + margin),
            "price_per_sqft": round(price / home["area_sqft"]),
            "model": self.best_name,
            "drivers": self._drivers(home, price),
            "home": home,
        }

    def _drivers(self, home: dict, price: float):
        """Plain-language signals pushing the estimate up or down."""
        up, down = [], []
        if home["neighbourhood"] == "Premium":
            up.append("Premium neighbourhood carries a strong location premium")
        elif home["neighbourhood"] == "Budget":
            down.append("Budget neighbourhood keeps comparable prices lower")
        if home["area_sqft"] >= 3500:
            up.append(f"Large living area of {int(home['area_sqft']):,} sq ft")
        elif home["area_sqft"] <= 1100:
            down.append(f"Compact living area of {int(home['area_sqft']):,} sq ft")
        if home["condition"] == "Excellent":
            up.append("Excellent condition adds move-in-ready value")
        elif home["condition"] in ("Fair", "Needs work"):
            down.append(f"{home['condition']} condition means repair costs for the buyer")
        if home["school_rating"] >= 8.5:
            up.append(f"Top school rating of {home['school_rating']:.1f} out of 10")
        elif home["school_rating"] <= 5.5:
            down.append(f"School rating of {home['school_rating']:.1f} out of 10 limits family demand")
        if home["distance_to_city_km"] <= 5:
            up.append("Close to the city centre")
        elif home["distance_to_city_km"] >= 20:
            down.append(f"{home['distance_to_city_km']:.0f} km from the city centre")
        if home["age_years"] <= 5:
            up.append("Nearly new build")
        elif home["age_years"] >= 35:
            down.append(f"{home['age_years']:.0f}-year-old home may need updates")
        if home["bathrooms"] >= 4:
            up.append(f"{int(home['bathrooms'])} bathrooms suit a large family")
        if home["area_sqft"] >= 2000 and home["neighbourhood"] == "Standard":
            up.append("Generous family-sized layout in a standard neighbourhood")
        if home["condition"] == "Good" and home["age_years"] <= 15:
            up.append("Well kept for its age")
        if home["garage_spaces"] >= 2:
            up.append(f"Garage space for {int(home['garage_spaces'])} cars")
        if not up:
            up.append("Balanced mix of size and location")
        if not down:
            down.append("No major price drags spotted in this profile")
        return {"up": up[:4], "down": down[:4]}


_MODEL = None


def get_model() -> HomeValueModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = HomeValueModel()
    return _MODEL
