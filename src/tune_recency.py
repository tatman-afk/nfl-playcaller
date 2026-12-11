"""Does weighting newer seasons help? Held-out test on 2025 for the play models (fold A: train
2022-23, stop on 2024; fold B: train 2022-24, stop on a quarter of 2024 games). Results in
report_recency.json. Takes ~30 minutes."""
import warnings; warnings.filterwarnings("ignore")
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.metrics import mean_squared_error, log_loss
from concepts import CONCEPTS
from features import FEATURES
from train_concepts import PARAMS, CALL, prep
from recency import weights
df = pd.read_parquet("data/plays_concepts.parquet")
cats = {"off_personnel": sorted(df.off_personnel.dropna().unique()), "concept": CONCEPTS, "pass_depth": ["short", "deep"]}
f = FEATURES + CALL
# Two folds: (train <=2023, stop on 2024 -> test 2025) and (train 2022, stop on 2023 -> test 2024... too few seasons)
# Instead fold B: train <=2024 except, stop on random 15% of 2024 games, test 2025.
rng = np.random.default_rng(0)
g24 = df[df.season == 2024].game_id.unique(); stop = set(rng.choice(g24, int(len(g24) * .25), replace=False))
folds = {"A: train 22-23": (df[df.season <= 2023], df[df.season == 2024]),
         "B: train 22-24": (df[(df.season <= 2024) & ~df.game_id.isin(stop)], df[df.game_id.isin(stop)])}
te = df[df.season == 2025]
rows = []
for fold, (tr, va) in folds.items():
    for hl in [None, 3, 2, 1, 0.5]:
        w = weights(tr.season, half_life=hl)
        r = {"fold": fold, "half_life": hl or "none"}
        for name, y, kind, cols in [("epa", "epa", "reg", f), ("wpa", "wpa", "reg", f), ("tendency", "concept", "cls", FEATURES)]:
            yt = tr[y] * (100 if y == "wpa" else 1); yv = va[y] * (100 if y == "wpa" else 1)
            if kind == "cls":
                yt, yv = tr.concept.map(CONCEPTS.index), va.concept.map(CONCEPTS.index)
                m = lgb.LGBMClassifier(objective="multiclass", n_estimators=3000, **PARAMS)
            else:
                m = lgb.LGBMRegressor(n_estimators=3000, **PARAMS)
            m.fit(prep(tr, cols, cats), yt, sample_weight=w, eval_set=[(prep(va, cols, cats), yv)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            X = prep(te, cols, cats)
            if kind == "cls":
                r[name + "_logloss"] = log_loss(te.concept.map(CONCEPTS.index), m.predict_proba(X), labels=range(len(CONCEPTS)))
            else:
                r[name + "_rmse"] = float(np.sqrt(mean_squared_error(te[y] * (100 if y == "wpa" else 1), m.predict(X))))
        rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv("report_recency.csv", index=False)
