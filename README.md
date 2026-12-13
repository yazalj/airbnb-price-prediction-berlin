# Airbnb Price Prediction in Berlin

How well does a price model transfer to listings from hosts outside the training data? We compared models for the University of Göttingen machine learning course (B.Inf.1236, summer 2026).

**Team** · Zeynep Sude Kırlı handled data preparation and exploration. Natasha Machate developed the features. Yazan Aljerro compared models, evaluated predictions and summarized the results. We shared the presentations, cleanup and discussion.

[Original coursework, notebooks and historical results](COURSEWORK.md) · [Current results by split](evaluation.json)

## Follow-up analysis

Use [evaluate.py](evaluate.py) for the current results. This follow-up re-evaluates the team project's log-price random forest directly from detailed listings. It bypasses the old cleaned table and the globally encoded predictors. The four original course notebooks remain as historical records. Their model comparisons, tuning and other analyses were **not** rerun under this protocol.

```bash
python -m pip install numpy==2.5.0 pandas==3.0.3 scikit-learn==1.9.0
python -m unittest test_evaluate
python evaluate.py data/raw/listings.csv.gz
```

Use the detailed CSV or CSV.gz from [Inside Airbnb](https://insideairbnb.com/get-the-data/), Berlin, 23–24 September 2025. Of 14,274 listings, 9,264 had a finite positive price (5,255 hosts). Reported prices ranged from €5 to €50,000, including 13 above €10,000. The file is not redistributed.

| Mean absolute error per night | Random listings | Unseen hosts |
| --- | ---: | ---: |
| All held-out positive prices | €119.27 ± 26.49 | €107.50 ± 126.40 |
| Held-out prices within the training cutoff | €29.28 ± 1.18 | €35.26 ± 2.61 |

Values are unweighted means ± sample standard deviations across five overlapping splits per design, not confidence intervals. [Per-split metrics](evaluation.json) include the actual cutoffs, subset sizes and all-price RMSE and R². The typical-price comparison is conditional on the observed test price, so it is not an estimate of performance for an arbitrary future listing. Very high prices make the overall comparison unstable. On one host split the full-test MAE reached €333.40.

### What changed

- Split before learning anything from the distribution. Use random 80/20 listing splits (seeds 0, 21, 42, 84, 123) and five 80/20 splits by host (group splitter seed 42). Listing splits no longer use global target quantiles.
- Fit the 99th-percentile price cutoff on each training partition. Fit medians, missingness indicators and the category vocabulary on the retained training rows. Ignore unfamiliar categories at prediction time. Neither listing IDs nor host IDs are predictors.
- Predict every eligible test row. Report full-test errors first, then score the typical-price subset using the same training cutoff. No test price changes fitting or prediction.
- Keep the original forest configuration fixed (200 trees, depth 20, minimum leaf size 2, feature fraction 0.7). The earlier coursework informed that choice on this snapshot, so this is a sensitivity analysis, not independent validation. Encoding and missingness features also changed. Differences from the historical numbers cannot be attributed to a single correction.

## Data verification

The SHA-256 of the uncompressed course CSV was `7d3a78a08d74f51541b4126940ed23c74947d1bdd34c52e68d8923991508699f`. The tests cover unseen categories, held-out prices and separation by host.
