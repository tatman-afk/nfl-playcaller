"""Which route to feature on a pass: value and how often it's targeted, for each route group.

Data: the TARGETED receiver's route on dropback and play-action passes, 2022-25 (src/routes.py).
That's the route the QB threw to after reading the defense, not every route on the play, so this
says which route to design the pass around, not the full concept, and values are "when this route
is the target". Screens are their own play type.

  value     expected EPA when this route is the target, in this situation
  value_wp  same in win-probability points (late game)
  tendency  how often each route is the target here (only routes targeted >= MIN_SHARE are suggested)

A targeted post or go looks great because QBs throw it when it's open, so ranking by value alone says
"post" almost every snap. Like the play-type mix (src/tune_mix.py), the app recommends a route MIX:
how often each route is the target here, tilted toward higher value by beta, the largest beta whose
off-policy estimate stays trustworthy (ESS >= 0.93) on 2024, confirmed on 2025.

Test (train 2022-23, stop on 2024, test 2025): when the model rated a route above an average target
for the situation, it went better by about as much as predicted. The app uses models refit on
2022-25 with newer seasons weighted more (half-life HALF_LIFE).
"""
import json
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_squared_error

from features import FEATURES
from recency import weights
from routes import ROUTE_LIST, targeted_routes
from train_concepts import HALF_LIFE, LATE_QTR, PARAMS, prep
from tune_mix import GRID, MIN_ESS, tilt

warnings.filterwarnings("ignore")
MIN_SHARE = 0.04
CALL = ["concept", "route"]


def main():
    df = pd.read_parquet("data/plays_concepts.parquet")
    d = df[df.concept.isin(["Dropback pass", "Play-action pass"])].merge(targeted_routes(), on=["game_id", "play_id"])
    d = d[d.route.isin(ROUTE_LIST)].reset_index(drop=True)
    cats = {"off_personnel": sorted(df.off_personnel.dropna().unique()),
            "concept": ["Dropback pass", "Play-action pass"], "route": ROUTE_LIST}
    tr, va, te = d[d.season <= 2023], d[d.season == 2024], d[d.season == 2025]
    f, w = FEATURES + CALL, weights(tr.season, half_life=HALF_LIFE)
    yr = lambda x: x.route.map(ROUTE_LIST.index)
    jobs = {"value": (lgb.LGBMRegressor, f, lambda x: x.epa),
            "value_wp": (lgb.LGBMRegressor, f, lambda x: x.wpa * 100),
            "tendency": (lambda **k: lgb.LGBMClassifier(objective="multiclass", **k), FEATURES + ["concept"], yr)}
    ev = {}
    for k, (cls, cols, y) in jobs.items():
        ev[k] = cls(n_estimators=3000, **PARAMS).fit(
            prep(tr, cols, cats), y(tr), sample_weight=w, eval_set=[(prep(va, cols, cats), y(va))],
            callbacks=[lgb.early_stopping(100, verbose=False)])

    # ---- Checks on 2025 ----------------------------------------------------------------
    rep = {"targeted_passes": {str(k): int(v) for k, v in d.groupby("season").size().items()}}
    pred = ev["value"].predict(prep(te, f, cats))
    rep["rmse_2025"] = {"model": float(np.sqrt(mean_squared_error(te.epa, pred))),
                        "route_average": float(np.sqrt(mean_squared_error(te.epa, te.route.map(tr.groupby("route").epa.mean()))))}
    T = ev["tendency"].predict_proba(prep(te, FEATURES + ["concept"], cats))
    base = tr.route.value_counts(normalize=True).reindex(ROUTE_LIST).values
    rep["tendency_log_loss_2025"] = {"model": float(log_loss(yr(te), T, labels=range(len(ROUTE_LIST)))),
                                     "base_rates": float(log_loss(yr(te), np.tile(base, (len(te), 1)), labels=range(len(ROUTE_LIST))))}
    V = np.column_stack([ev["value"].predict(prep(te.assign(route=r), f, cats)) for r in ROUTE_LIST])
    here = (V * T).sum(1)
    edge, resid = pred - here, te.epa.values - here
    rng, games = np.random.default_rng(0), te.game_id.values
    idx = {g: np.where(games == g)[0] for g in np.unique(games)}
    bs = [np.polyfit(edge[ii], resid[ii], 1)[0] for ii in
          (np.concatenate([idx[g] for g in rng.choice(list(idx), len(idx))]) for _ in range(1000))]
    rep["edge_slope_2025"] = {"estimate": float(np.polyfit(edge, resid, 1)[0]),
                              "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])], "games": len(idx)}
    q = pd.qcut(edge, 5, labels=["model hated it", "disliked", "neutral", "liked", "model loved it"])
    rep["edge_buckets_2025"] = (pd.DataFrame({"bucket": q, "vs_average_target": resid})
                                .groupby("bucket", observed=True).vs_average_target.agg(["size", "mean"])
                                .round(3).reset_index().astype(str).to_dict("records"))
    t3 = te[(te.down == 3) & (te.ydstogo >= 7)]
    rep["third_and_7plus_2025_epa_by_route"] = t3.groupby("route").epa.agg(["size", "mean"]).round(3).to_dict("index")

    # ---- Route mix: how far to lean from coaches' targets toward value (off-policy, like tune_mix)
    def offp(x, key):
        P = np.clip(ev["tendency"].predict_proba(prep(x, FEATURES + ["concept"], cats)), 1e-4, None)
        P /= P.sum(1, keepdims=True)
        Q = np.column_stack([ev[key].predict(prep(x.assign(route=r), f, cats)) for r in ROUTE_LIST])
        return P, Q, yr(x).values, (x.wpa * 100 if key == "value_wp" else x.epa).values

    def score(P, Q, a, r, b):
        T, n = tilt(P, Q, b), np.arange(len(a))
        w = T[n, a] / P[n, a]
        return dict(beta=b, snips_gain=float((w * r).sum() / w.sum() - r.mean()),
                    dr_gain=float(((T * Q).sum(1) + w * (r - Q[n, a])).mean() - r.mean()),
                    ess=float(w.sum() ** 2 / (w ** 2).sum() / len(w)))
    betas = {}
    for name, key, late in (("points", "value", False), ("win", "value_wp", True)):
        sel = lambda x: x[(x.qtr >= LATE_QTR) if late else (x.qtr < LATE_QTR)].dropna(subset=["epa", "wpa"])
        v24, v25 = offp(sel(va), key), offp(sel(te), key)
        ok = [b for b in GRID if score(*v24, b)["ess"] >= MIN_ESS]
        betas[name] = max(ok)
        g25 = sel(te).game_id.values
        gi = {g: np.where(g25 == g)[0] for g in np.unique(g25)}
        bs = []
        for _ in range(1000):
            ii = np.concatenate([gi[g] for g in rng.choice(list(gi), len(gi))])
            bs.append(score(*(v[ii] for v in v25), betas[name])["snips_gain"])
        rep[f"route_mix_{name}"] = {"beta": betas[name], "check_2025": score(*v25, betas[name]),
                                    "snips_ci95_2025": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
                                    "always_top_route_2025": score(*v25, 1e4)}

    # ---- App models: refit on every season, newer weighted more ---------------------------
    wa = weights(d.season, half_life=HALF_LIFE)
    models = {"cats": cats, "min_share": MIN_SHARE, "beta": betas}
    for k, (cls, cols, y) in jobs.items():
        n = max(int(ev[k].best_iteration_ * 1.15), 50)
        models[k] = cls(n_estimators=n, **PARAMS).fit(prep(d, cols, cats), y(d), sample_weight=wa)
    pickle.dump(models, open("routes_models.pkl", "wb"))
    json.dump(rep, open("report_routes.json", "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ["rmse_2025", "tendency_log_loss_2025", "edge_slope_2025", "route_mix_points", "route_mix_win"]}, indent=2))
    print(pd.DataFrame(rep["edge_buckets_2025"]))


if __name__ == "__main__":
    main()
