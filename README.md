# HomeValue — House Price Predictor

HomeValue estimates the selling price of a house in seconds. Describe the home with sliders for living area, bedrooms, bathrooms, age, floors, garage space, distance to the city plus school rating. Pick the neighbourhood tier plus the condition. The app returns an estimated price with an honest fair range plus plain-language reasons behind the number.

Automated valuation is a real product category. Property portals, banks plus estate agents all use models like this for instant estimates. HomeValue shows the full pipeline behind one: data generation, model comparison, live serving plus batch scoring for a whole portfolio.

## Features

- **Instant estimate** — animated price counter with a fair range built from the model's typical error
- **Plain-language reasons** — every estimate lists the signals pushing the price up plus the signals pulling it down
- **Price per square foot** — compare any home against the market at a glance
- **Versus the median** — see how the home sits against the typical home in the data
- **Three models compared** — Ridge Regression, Random Forest plus Gradient Boosting race on held-out homes. The winner serves live predictions
- **Honest scoreboard** — average error, RMSE plus R² measured on homes the models never saw in training
- **Feature importance chart** — location plus living area drive most of the value. The chart proves it
- **Batch CSV scoring** — upload a portfolio of homes. Estimates come back ranked from most to least valuable
- **One-click examples** — luxury villa, family home plus starter home ready to try
- **Estimate history** — every prediction is saved to SQLite with a CSV export
- **Polished interface** — warm cream plus forest-green design with a street-scene hero panel, icon stat cards, a fair-range bar, dark mode toggle plus matching house favicon. Fully responsive on phone plus desktop

## How it works

1. A reproducible dataset of 5,000 homes is generated with a fixed seed. The pricing patterns mirror real housing markets: premium neighbourhoods carry a premium, bigger homes cost more, age plus distance pull the price down.
2. Numeric features pass through scaling where the model needs it. Category features pass through `OneHotEncoder`.
3. The data splits into training plus held-out test sets.
4. Ridge Regression, Random Forest plus Gradient Boosting train inside scikit-learn pipelines.
5. The model with the lowest average error goes live. The other models stay visible on the scoreboard.

## Model results

Measured on 1,000 held-out homes the live model never saw during training:

| Metric | Score |
| --- | --- |
| R² | 0.960 |
| Average error (MAE) | $56,952 |
| RMSE | $85,075 |
| Median home price | $491,831 |

The average error sits near 11% of the median price. That is normal for automated valuation without photos, interior details or street-level data. Gradient Boosting won the race. Ridge Regression trailed because pricing is not a straight line: a premium neighbourhood multiplies the value of every extra square foot.

## Tech stack

- Python
- Flask
- scikit-learn
- NumPy
- SQLite
- HTML, CSS plus JavaScript

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser. Click the **luxury villa** example to see the estimate light up. Download the sample CSV from the page to try batch scoring.

## Project structure

```
house-price-predictor/
├── app.py               # Flask routes plus SQLite estimate history
├── price_engine.py      # Dataset, training, prediction plus explanations
├── static/
│   └── favicon.svg      # House favicon
├── templates/
│   └── index.html       # Single-page dashboard
├── tests/
│   └── test_price.py    # Engine plus route tests
└── requirements.txt
```

## Tests

```bash
python -m pytest tests/
```

The tests cover dataset reproducibility, model quality, example price ordering, explanation drivers, input validation plus every Flask route including batch CSV scoring.

## Built by

Ashna Irfan — BS Artificial Intelligence student at Green International University, Lahore. This is project two in my Machine Learning series.
