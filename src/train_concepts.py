"""Train the play-TYPE model: which call is worth the most in this situation?

Three models:
  outcome   - expected EPA for (situation + play type + motion yes/no)
  tendency  - how often teams call each play type here. Used to only recommend calls that
              teams really make in this spot, so the model isn't guessing about e.g. a QB
              sneak on 3rd-and-12 where it has almost no examples.
  depth     - for passes that are thrown: short vs deep. Throws only (see concepts.py).
  outcome_wp - like outcome, but predicts win probability added (WPA, in percentage points).
              Points (EPA) ignore the clock; late in games, winning is what matters, so the
              call sheet ranks by WPA in the 4th quarter and overtime.

Split by time: train 2022-2023, tune on 2024, test on 2025. Those held-out models are saved as
models_concepts_eval.pkl and every backtest (tune_mix, uncertainty, train_box) uses them. The app
then uses models_concepts.pkl: the same models refit on every season through 2025, with newer
seasons weighted more (half-life HALF_LIFE seasons, picked on held-out 2025 by src/tune_recency.py).
"""
import json
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score

from concepts import CONCEPTS
from features import CREW_FLAGS, FEATURES, OLD_FEATURES
from recency import weights

warnings.filterwarnings("ignore")
PARAMS = dict(learning_rate=0.03, num_leaves=31, min_child_samples=150, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, verbose=-1)
MIN_TENDENCY = 0.03  # a call must happen at least 3% of the time in this spot to be recommended
CALL = ["concept", "motion"]
HALF_LIFE = 3  # src/tune_recency.py: a wash on held-out 2025 (within ±0.0005 RMSE), kept mild
CATS = ["off_personnel", "concept", "pass_depth"]


def prep(df, cols, cats):
    X = df[cols].copy()
    for c in cols:
        if c in cats:
            X[c] = pd.Categorical(X[c], categories=cats[c])
    return X


def fit(model, X, y, Xv, yv, w=None):
    model.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def refit_all(models, df, cats):
    """Refit the app's models on every season, newest weighted most. Tree counts come from the
    held-out fits, scaled up a little for the extra data."""
    f, w = FEATURES + CALL, weights(df.season, half_life=HALF_LIFE)
    thrown = df.concept.isin(["Dropback pass", "Play-action pass"]) & df.pass_depth.notna()
    jobs = {"outcome": (f, df.epa, None), "outcome_wp": (f, df.wpa * 100, None), "flag": (f, df.drew_flag, None),
            "tendency": (FEATURES, df.concept.map(CONCEPTS.index), None),
            "depth": (FEATURES + ["concept", "pass_depth"], df.epa, thrown)}
    out = {"cats": cats}
    for k, (cols, y, rows) in jobs.items():
        old = models[k]
        m = old.__class__(**{**old.get_params(), "n_estimators": max(int(old.best_iteration_ * 1.15), 50)})
        r = slice(None) if rows is None else rows.values
        out[k] = m.fit(prep(df[r], cols, cats), y[r], sample_weight=w[r])
    return out


LATE_QTR = 4  # rank by win probability from the 4th quarter on


def predict_all(models, df, key="outcome"):
    """Predicted EPA (or WPA with key="outcome_wp") for every play type, with and without
    motion, in each row's situation."""
    out = {}
    for c in CONCEPTS:
        for m in (0, 1):
            X = prep(df.assign(concept=c, motion=m), FEATURES + CALL, models["cats"])
            out[(c, m)] = models[key].predict(X)
    return out


def late_game_backtest(models, te, tend):
    """4th quarter/OT of 2025: does ranking calls by the WPA model separate winning calls from
    losing ones better than ranking by the EPA model? Both judged on actual WPA."""
    late = (te.qtr >= LATE_QTR).values
    t, tnd = te[late], tend[late]
    wp_preds = {k: v[late] for k, v in predict_all(models, te, "outcome_wp").items()}
    ep_preds = {k: v[late] for k, v in predict_all(models, te, "outcome").items()}
    wp_mat = np.column_stack([wp_preds[(c, 0)] for c in CONCEPTS])
    ep_mat = np.column_stack([ep_preds[(c, 0)] for c in CONCEPTS])
    wp_expected = (wp_mat * tnd).sum(1)  # what an average call is worth in win prob here
    actual_vs_exp = t.wpa.values * 100 - wp_expected
    out = {"plays": int(late.sum())}
    for name, preds, mat in [("rank_by_win_prob", wp_preds, wp_mat), ("rank_by_points", ep_preds, ep_mat)]:
        called = np.array([preds[(c, m)][i] for i, (c, m) in enumerate(zip(t.concept, t.motion))])
        edge = called - (mat * tnd).sum(1)
        b = pd.qcut(edge, 5, labels=False)
        by = pd.Series(actual_vs_exp).groupby(b).mean()
        out[name] = {"buckets_win_pct_vs_expected": [round(float(v), 3) for v in by],
                     "best_minus_worst_bucket": round(float(by.iloc[-1] - by.iloc[0]), 3)}
    return out


def main():
    df = pd.read_parquet("data/plays_concepts.parquet")
    cats = {"off_personnel": sorted(df.off_personnel.dropna().unique()),
            "concept": CONCEPTS, "pass_depth": ["short", "deep"]}
    tr, va, te = df[df.season <= 2023], df[df.season == 2024], df[df.season == 2025]
    w = weights(tr.season, half_life=HALF_LIFE)
    print(f"train {len(tr):,} | valid {len(va):,} | test {len(te):,} | half-life {HALF_LIFE}")
    models = {"cats": cats}
    report = {}

    # Outcome model
    f = FEATURES + CALL
    models["outcome"] = fit(lgb.LGBMRegressor(n_estimators=3000, **PARAMS),
                            prep(tr, f, cats), tr.epa, prep(va, f, cats), va.epa, w)
    pred = models["outcome"].predict(prep(te, f, cats))
    concept_avg = te.concept.map(tr.groupby("concept").epa.mean())
    report["outcome_rmse"] = {
        "model": float(np.sqrt(mean_squared_error(te.epa, pred))),
        "baseline_play_type_average": float(np.sqrt(mean_squared_error(te.epa, concept_avg))),
    }

    # Do players + crew help? Same data, same split, model without them.
    old = fit(lgb.LGBMRegressor(n_estimators=3000, **PARAMS), prep(tr, OLD_FEATURES + CALL, cats), tr.epa,
              prep(va, OLD_FEATURES + CALL, cats), va.epa)
    report["outcome_rmse"]["model_without_players_and_crew"] = float(
        np.sqrt(mean_squared_error(te.epa, old.predict(prep(te, OLD_FEATURES + CALL, cats)))))
    report["outcome_rmse"]["corr_with_players_and_crew"] = float(np.corrcoef(pred, te.epa)[0, 1])
    report["outcome_rmse"]["corr_without"] = float(
        np.corrcoef(old.predict(prep(te, OLD_FEATURES + CALL, cats)), te.epa)[0, 1])
    gain = pd.Series(models["outcome"].booster_.feature_importance("gain"), index=f)
    report["importance_share"] = (gain / gain.sum()).sort_values(ascending=False).round(3).head(15).to_dict()

    # Flag model: chance the defense is flagged after the snap (pass interference, holding, ...)
    models["flag"] = fit(lgb.LGBMClassifier(n_estimators=3000, **PARAMS),
                         prep(tr, f, cats), tr.drew_flag, prep(va, f, cats), va.drew_flag, w)
    no_crew = [c for c in f if c not in CREW_FLAGS]
    flag_nc = fit(lgb.LGBMClassifier(n_estimators=3000, **PARAMS),
                  prep(tr, no_crew, cats), tr.drew_flag, prep(va, no_crew, cats), va.drew_flag)
    report["flag_model"] = {
        "test_flag_rate": float(te.drew_flag.mean()),
        "auc": float(roc_auc_score(te.drew_flag, models["flag"].predict_proba(prep(te, f, cats))[:, 1])),
        "auc_without_crew": float(roc_auc_score(te.drew_flag, flag_nc.predict_proba(prep(te, no_crew, cats))[:, 1])),
    }
    # How much does the crew move the flag chance? Same 2025 plays, every crew rate at a
    # flag-happy (90th pct) vs strict (10th pct) crew.
    lo, hi = te.assign(**{c: te[c].quantile(0.1) for c in CREW_FLAGS}), \
             te.assign(**{c: te[c].quantile(0.9) for c in CREW_FLAGS})
    crew = {}
    for c in CONCEPTS:
        pl = models["flag"].predict_proba(prep(lo.assign(concept=c), f, cats))[:, 1].mean()
        ph = models["flag"].predict_proba(prep(hi.assign(concept=c), f, cats))[:, 1].mean()
        crew[c] = {"strict_crew": round(float(pl) * 100, 2), "flag_happy_crew": round(float(ph) * 100, 2)}
    report["flag_chance_by_crew_pct"] = crew

    # Win-probability model (percentage points, so 1.0 = +1% chance to win)
    models["outcome_wp"] = fit(lgb.LGBMRegressor(n_estimators=3000, **PARAMS),
                               prep(tr, f, cats), tr.wpa * 100, prep(va, f, cats), va.wpa * 100, w)
    pred_wp = models["outcome_wp"].predict(prep(te, f, cats))
    wp_avg = te.concept.map(tr.groupby("concept").wpa.mean() * 100)
    report["win_prob_rmse"] = {
        "model": float(np.sqrt(mean_squared_error(te.wpa * 100, pred_wp))),
        "baseline_play_type_average": float(np.sqrt(mean_squared_error(te.wpa * 100, wp_avg))),
    }

    # Tendency model (what teams actually call here)
    y_tr, y_va = tr.concept.map(CONCEPTS.index), va.concept.map(CONCEPTS.index)
    models["tendency"] = fit(lgb.LGBMClassifier(objective="multiclass", n_estimators=3000, **PARAMS),
                             prep(tr, FEATURES, cats), y_tr, prep(va, FEATURES, cats), y_va, w)

    # Depth model (throws only)
    thrown = lambda d: d[d.concept.isin(["Dropback pass", "Play-action pass"]) & d.pass_depth.notna()]
    fd = FEATURES + ["concept", "pass_depth"]
    models["depth"] = fit(lgb.LGBMRegressor(n_estimators=3000, **PARAMS),
                          prep(thrown(tr), fd, cats), thrown(tr).epa,
                          prep(thrown(va), fd, cats), thrown(va).epa,
                          weights(thrown(tr).season, newest=tr.season.max(), half_life=HALF_LIFE))

    # ---- Backtest on 2025 ---------------------------------------------------------
    preds = predict_all(models, te)
    tend = models["tendency"].predict_proba(prep(te, FEATURES, cats))
    no_motion = np.column_stack([preds[(c, 0)] for c in CONCEPTS])
    realistic = tend >= MIN_TENDENCY
    masked = np.where(realistic, no_motion, -np.inf)
    best = np.array(CONCEPTS)[masked.argmax(1)]
    expected_here = (no_motion * tend).sum(1)  # what an average call is worth in this spot
    called = np.array([preds[(c, m)][i] for i, (c, m) in enumerate(zip(te.concept, te.motion))])

    t = te.assign(best=best, followed=(best == te.concept.values),
                  edge=called - expected_here, vs_expected=te.epa.values - expected_here)
    report["backtest_2025"] = {
        "epa_when_called_model_top_pick": float(t[t.followed].epa.mean()),
        "epa_otherwise": float(t[~t.followed].epa.mean()),
        "share_followed": float(t.followed.mean()),
    }
    t["edge_bucket"] = pd.qcut(t.edge, 5, labels=["model hated it", "model disliked", "neutral",
                                                  "model liked", "model loved it"])
    tbl = t.groupby("edge_bucket", observed=True).agg(
        plays=("epa", "size"), actual_epa=("epa", "mean"),
        actual_minus_expected=("vs_expected", "mean"))
    report["edge_buckets"] = tbl.round(3).reset_index().astype(str).to_dict("records")
    picks = pd.Series(best).value_counts(normalize=True).round(3).to_dict()
    calls = te.concept.value_counts(normalize=True).round(3).to_dict()
    report["model_vs_coaches_mix"] = {c: {"model": picks.get(c, 0), "coaches": calls.get(c, 0)}
                                      for c in CONCEPTS}

    report["late_game_backtest_2025"] = late_game_backtest(models, te, tend)

    pickle.dump(models, open("models_concepts_eval.pkl", "wb"))
    pickle.dump(refit_all(models, df, cats), open("models_concepts.pkl", "wb"))
    json.dump(report, open("report_concepts.json", "w"), indent=2)
    print(json.dumps({k: report[k] for k in ["outcome_rmse", "importance_share", "flag_model",
                                             "flag_chance_by_crew_pct", "backtest_2025"]}, indent=2))
    print("\nDid calls the model liked go better? (2025, unseen)")
    print(tbl.round(3))
    print("\nHow often each play type is the top pick vs how often coaches call it:")
    print(pd.DataFrame(report["model_vs_coaches_mix"]).T)


if __name__ == "__main__":
    main()
