"""Train the play-calling model and test it on seasons it never saw.

Approach ("two-model" setup): one model learns what runs produce in each situation, a second
learns what passes produce. To recommend, we ask both models about the same situation and
compare. A third model learns how often teams actually pass there, which tells us when
coaches rarely make a choice (so the data on it is thin).

Split by time: train 2016-2022, tune on 2023, final test on 2024-2025.
"""
import json
import pickle
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score

from features import CATEGORICAL, FEATURES

PARAMS = dict(learning_rate=0.03, num_leaves=31, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def prep(df):
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X


def fit(X, y, Xv, yv, objective):
    model = lgb.LGBMRegressor(objective=objective, n_estimators=3000, **PARAMS) \
        if objective != "binary" else lgb.LGBMClassifier(n_estimators=3000, **PARAMS)
    model.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def main():
    df = pd.read_parquet("data/plays.parquet")
    df["off_personnel"] = df.off_personnel.astype("category")
    train, valid, test = df[df.season <= 2022], df[df.season == 2023], df[df.season >= 2024]
    print(f"train {len(train):,} | valid {len(valid):,} | test {len(test):,}")

    models, report = {}, {}
    for kind, flag in [("run", 0), ("pass", 1)]:
        tr, va, te = (d[d.is_pass == flag] for d in (train, valid, test))
        # Plain squared error so predictions are AVERAGE EPA. (Huber/median-style losses shift
        # pass and run by different amounts because pass outcomes are more lopsided, which
        # would bias the run-vs-pass comparison.) Big min_child_samples keeps it from chasing noise.
        m = fit(prep(tr), tr.epa, prep(va), va.epa, "regression")
        pred = m.predict(prep(te))
        base = np.full(len(te), tr.epa.mean())
        report[kind] = {
            "test_plays": len(te),
            "rmse_model": float(np.sqrt(mean_squared_error(te.epa, pred))),
            "rmse_baseline_avg": float(np.sqrt(mean_squared_error(te.epa, base))),
            "corr_pred_vs_actual": float(np.corrcoef(pred, te.epa)[0, 1]),
        }
        models[kind] = m

    prop = fit(prep(train), train.is_pass, prep(valid), valid.is_pass, "binary")
    report["pass_tendency_auc"] = float(roc_auc_score(test.is_pass, prop.predict_proba(prep(test))[:, 1]))
    models["pass_tendency"] = prop
    models["categories"] = {c: list(df[c].cat.categories) for c in CATEGORICAL}

    # ---- Backtest on 2024-2025 -------------------------------------------------------
    Xt = prep(test)
    t = test.assign(pred_run=models["run"].predict(Xt), pred_pass=models["pass"].predict(Xt),
                    p_pass=prop.predict_proba(Xt)[:, 1])
    t["edge_pass"] = t.pred_pass - t.pred_run
    t["model_says_pass"] = (t.edge_pass > 0).astype(int)
    t["followed"] = t.model_says_pass == t.is_pass

    # Only judge plays where both choices are realistic (teams pass 15-85% of the time),
    # so we compare like with like instead of e.g. 3rd-and-15 runs vs passes.
    fair = t[t.p_pass.between(0.15, 0.85)]
    bt = fair.groupby("followed").epa.agg(["mean", "count"])
    report["backtest"] = {
        "plays_judged": len(fair),
        "epa_when_followed": float(bt.loc[True, "mean"]),
        "epa_when_ignored": float(bt.loc[False, "mean"]),
        "share_followed": float(fair.followed.mean()),
        "model_says_pass_rate": float(fair.model_says_pass.mean()),
        "coaches_pass_rate": float(fair.is_pass.mean()),
        # Stricter baseline: would "just always pass" look as good as following the model?
        "epa_all_passes": float(fair[fair.is_pass == 1].epa.mean()),
        "epa_all_runs": float(fair[fair.is_pass == 0].epa.mean()),
    }
    # Did plays the model liked more actually go better? Bucket by predicted edge.
    fair = fair.assign(edge_bucket=pd.qcut(fair.edge_pass, 5, labels=["strong run", "lean run",
                                                                      "toss-up", "lean pass", "strong pass"]))
    tbl = fair.groupby(["edge_bucket", "is_pass"], observed=True).epa.mean().unstack()
    tbl.columns = ["actual EPA when ran", "actual EPA when passed"]
    report["edge_buckets"] = tbl.round(3).to_dict()

    with open("models.pkl", "wb") as f:
        pickle.dump(models, f)
    with open("report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "edge_buckets"}, indent=2))
    print("\nWhere the model leaned (2024-25 test, realistic situations only):")
    print(tbl.round(3))


if __name__ == "__main__":
    main()
