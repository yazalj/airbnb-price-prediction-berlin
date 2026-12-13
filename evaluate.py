"""Repeat the Berlin random-listing and host-disjoint comparisons from raw data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

SEEDS = (0, 21, 42, 84, 123)
CATEGORIES = ["room_type", "neighbourhood_group_cleansed"]
NUMERIC = """
accommodates bedrooms beds minimum_nights maximum_nights availability_30
availability_60 availability_90 availability_365 number_of_reviews
number_of_reviews_ltm number_of_reviews_l30d reviews_per_month review_scores_rating
review_scores_accuracy review_scores_cleanliness review_scores_checkin
review_scores_communication review_scores_location review_scores_value latitude
longitude host_listings_count host_total_listings_count
""".split()


def features(rows):
    """Only per-listing transforms. No prices, IDs, aggregates fitted here or future outcomes."""
    X = rows[NUMERIC].apply(pd.to_numeric, errors="coerce").astype(float)
    bath = pd.to_numeric(rows.bathrooms, errors="coerce")
    fallback = rows.bathrooms_text.str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    X["bathrooms_parsed"] = bath.where(bath > 0, pd.to_numeric(fallback))
    for name in ("host_is_superhost", "host_identity_verified", "instant_bookable"):
        X[name] = rows[name].map({"t": 1., "f": 0.})
    for name in ("name", "description", "neighborhood_overview"):
        s = rows[name].fillna("")
        X[name + "_length"] = s.str.len()
        X[name + "_words"] = s.str.split().str.len()
    lat, lon = np.radians(X.latitude), np.radians(X.longitude)
    center = np.radians(52.52)
    h = (np.sin((lat-center)/2)**2 + np.cos(center)*np.cos(lat)
         * np.sin((lon-np.radians(13.405))/2)**2)
    X["distance_to_center_km"] = 12742 * np.arcsin(np.sqrt(h.clip(0, 1)))
    for name in ("host_since", "first_review", "last_review",
                 "host_response_rate", "host_acceptance_rate"):
        X[name + "_missing"] = rows[name].isna().astype(int)
    return X.assign(**{c: rows[c].fillna("Unknown") for c in CATEGORIES})


def load(path):
    rows = pd.read_csv(path, low_memory=False)
    price = pd.to_numeric(rows.price.astype("string").str.replace(r"[$,]", "", regex=True),
                          errors="coerce").astype(float)
    valid = np.isfinite(price) & (price > 0)
    data = rows.loc[valid]
    if data.id.isna().any() or not data.id.is_unique or data.host_id.isna().any():
        raise ValueError("Require one record per listing and complete host IDs")
    return features(data), price[valid], data.host_id


def splits(groups):
    idx = np.arange(len(groups))
    for seed in SEEDS:
        train, test = train_test_split(idx, test_size=0.2, random_state=seed)
        yield "listing", seed, train, test
    for i, (train, test) in enumerate(GroupShuffleSplit(
            n_splits=len(SEEDS), test_size=0.2, random_state=42).split(idx, groups=groups)):
        if set(groups.iloc[train]) & set(groups.iloc[test]):
            raise ValueError("A host crossed the group split")
        yield "host", i, train, test


def fit(X, y, trees=200):
    cutoff = float(y.quantile(0.99))
    keep = y <= cutoff
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True),
         [c for c in X if c not in CATEGORIES]),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES)
    ])
    forest = RandomForestRegressor(n_estimators=trees, min_samples_leaf=2, max_depth=20,
                                   max_features=0.7, n_jobs=4, random_state=42)
    model = make_pipeline(prep, TransformedTargetRegressor(
        regressor=forest, func=np.log1p, inverse_func=np.expm1))
    model.fit(X.loc[keep], y.loc[keep])
    return cutoff, model


def evaluate(X, y, train, test, trees=200):
    cutoff, model = fit(X.iloc[train], y.iloc[train], trees)
    predicted = model.predict(X.iloc[test])
    actual = y.iloc[test].to_numpy()
    typical = actual <= cutoff
    return dict(train_n=len(train), fit_n=int((y.iloc[train] <= cutoff).sum()),
                cutoff_eur=cutoff, test_n=len(test), typical_n=int(typical.sum()),
                mae=mean_absolute_error(actual, predicted),
                rmse=root_mean_squared_error(actual, predicted), r2=r2_score(actual, predicted),
                typical_mae=mean_absolute_error(actual[typical], predicted[typical])
                if typical.any() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listings", type=Path)
    parser.add_argument("--out", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()
    X, y, groups = load(args.listings)
    runs = []
    for design, run, train, test in splits(groups):
        row = dict(design=design, run=run, **evaluate(X, y, train, test))
        print(row, flush=True)
        runs.append(row)
    summary = pd.DataFrame(runs).groupby("design")[["mae", "typical_mae"]].agg(["mean", "std"])
    print(summary)
    args.out.write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

