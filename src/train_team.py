"""Team / coach habits (src/team_tendency.py): tested on held-out games, then the tables the app uses.

Three habits: the play-type mix, the routes a team targets on passes, and 4th-down choices. Each is
tested two ways: next season (learn 2022-24, predict 2025) and in season (learn through 2025 week 9,
predict weeks 10-18). Settings (K, half-life) are picked on the in-season test, since that's how the
app uses them: live, with this season's games so far. Writes team_models.pkl and report_team.json.
"""
import itertools
import json
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

import team_tendency as tt
from concepts import CONCEPTS
from features import FEATURES
from routes import ROUTE_LIST, targeted_routes
from train_concepts import PARAMS, prep

warnings.filterwarnings("ignore")
GRID = list(itertools.product([25, 50, 100, 200], [0.25, 0.5, 1, 2]))   # K, half-life (seasons)


def clipnorm(P):
    P = np.clip(P, 1e-4, None)
    return P / P.sum(1, keepdims=True)


def evaluate(d, P, y, b, n):
    """Pick K/half-life in season; report both tests. d needs unit, season, week."""
    units, t = d.unit.values, (d.season + d.week / 20).values
    L = lambda m, Q: float(log_loss(y[m], Q[m], labels=range(n)))
    rep = {}
    tests = {"in_season_2025_wk10plus": ((d.season < 2025) | ((d.season == 2025) & (d.week <= 9)), (d.season == 2025) & (d.week >= 10)),
             "next_season_2025": (d.season <= 2024, d.season == 2025)}
    for name, (trm, tem) in tests.items():
        trm, tem = trm.values, tem.values
        newest = t[trm].max()
        res = {}
        for K, hl in GRID:
            tab = tt.fit(units[trm], b[trm], y[trm], P[trm], t[trm], hl, K, newest)
            Q = P.copy()
            Q[tem] = tt.apply(tab, units[tem], b[tem], P[tem])
            res[(K, hl)] = L(tem, Q)
        rep[name] = {"league_model": L(tem, P), "results": {f"K={k} half_life={h}": v for (k, h), v in res.items()}}
        if name.startswith("in_season"):
            best = min(res, key=res.get)
    for name in rep:
        rep[name]["with_team_habits"] = rep[name]["results"][f"K={best[0]} half_life={best[1]}"]
    rep["K"], rep["half_life"] = best
    return rep


def build_table(d, P, y, b, K, hl):
    t = (d.season + d.week / 20).values
    return tt.fit(d.unit.values, b, y, P, t, hl, K, newest=t.max())


def main():
    report, models = {}, {}
    # ---- Play types ------------------------------------------------------------------
    ev = pickle.load(open("models_concepts_eval.pkl", "rb"))
    app = pickle.load(open("models_concepts.pkl", "rb"))
    d = tt.add_keys(pd.read_parquet("data/plays_concepts_all.parquet"))
    d = d[d.concept.isin(CONCEPTS)].reset_index(drop=True)
    y, b = d.concept.map(CONCEPTS.index).values, tt.bucket(d.down, d.ydstogo, d.yardline_100)
    m = (d.season <= 2025).values
    report["plays"] = evaluate(d[m].reset_index(drop=True), clipnorm(ev["tendency"].predict_proba(prep(d[m], FEATURES, ev["cats"]))),
                               y[m], b[m], len(CONCEPTS))
    K, hl = report["plays"]["K"], report["plays"]["half_life"]
    Pa = clipnorm(app["tendency"].predict_proba(prep(d, FEATURES, app["cats"])))
    models["plays"] = build_table(d, Pa, y, b, K, hl)
    models["plays_params"] = (K, hl)
    # How different are teams? Share of play-action / runs on 1st down vs the league model, this season.
    cur = d[(d.season == d.season.max())]
    report["plays_this_season_1st_down"] = (
        cur[cur.down == 1].assign(pa=lambda x: x.concept == "Play-action pass",
                                  run=lambda x: x.concept.isin(["QB sneak", "Inside run", "Outside run"]))
        .groupby("posteam")[["pa", "run"]].mean().round(3).sort_values("pa").to_dict("index"))

    # ---- Routes (targeted routes are charted through 2025) ------------------------------
    r = d[(d.season <= 2025) & d.concept.isin(["Dropback pass", "Play-action pass"])].merge(targeted_routes(), on=["game_id", "play_id"])
    r = r[r.route.isin(ROUTE_LIST)].reset_index(drop=True)
    RT = pickle.load(open("routes_models.pkl", "rb"))
    yr = r.route.map(ROUTE_LIST.index).values
    tr, va = r.season <= 2023, r.season == 2024
    rev = lgb.LGBMClassifier(objective="multiclass", n_estimators=3000, **PARAMS).fit(
        prep(r[tr], FEATURES + ["concept"], RT["cats"]), yr[tr], eval_set=[(prep(r[va], FEATURES + ["concept"], RT["cats"]), yr[va])],
        callbacks=[lgb.early_stopping(100, verbose=False)])
    br = tt.bucket(r.down, r.ydstogo, r.yardline_100)
    report["routes"] = evaluate(r, clipnorm(rev.predict_proba(prep(r, FEATURES + ["concept"], RT["cats"]))), yr, br, len(ROUTE_LIST))
    K, hl = report["routes"]["K"], report["routes"]["half_life"]
    models["routes"] = build_table(r, clipnorm(RT["tendency"].predict_proba(prep(r, FEATURES + ["concept"], RT["cats"]))), yr, br, K, hl)
    models["routes_params"] = (K, hl)

    # ---- 4th down ---------------------------------------------------------------------
    from train_fourth import OPTIONS, P as FP, SITU, load
    f4, _ = load()
    f4 = tt.add_keys(f4[f4.season >= 2020]).reset_index(drop=True)
    y4, b4 = f4.decision.map(OPTIONS.index).values, tt.fourth_bucket(f4.ydstogo, f4.yardline_100)
    dev = lgb.LGBMClassifier(objective="multiclass", **FP).fit(f4[f4.season <= 2023][SITU], y4[(f4.season <= 2023).values])
    m4 = (f4.season <= 2025).values
    report["fourth"] = evaluate(f4[m4].reset_index(drop=True), clipnorm(dev.predict_proba(f4[m4][SITU])), y4[m4], b4[m4], len(OPTIONS))
    K, hl = report["fourth"]["K"], report["fourth"]["half_life"]
    F = pickle.load(open("fourth_models.pkl", "rb"))
    models["fourth"] = build_table(f4, clipnorm(F["decision"].predict_proba(f4[SITU])), y4, b4, K, hl)
    models["fourth_params"] = (K, hl)

    # Who is calling plays for each team now: the latest game's head coach.
    hc = tt.head_coaches().merge(pd.read_parquet("data/pbp.parquet", columns=["game_id", "season", "week"]).drop_duplicates("game_id"))
    last = hc.sort_values(["season", "week"]).groupby("team").tail(1)
    models["unit"] = {t: f"{c} | {t}" for t, c in zip(last.team, last.coach)}
    models["coach"] = dict(zip(last.team, last.coach))

    pickle.dump(models, open("team_models.pkl", "wb"))
    json.dump(report, open("report_team.json", "w"), indent=2, default=float)
    for k in ["plays", "routes", "fourth"]:
        x = report[k]
        print(f"{k:7s} K={x['K']} half-life={x['half_life']} | in season: {x['in_season_2025_wk10plus']['league_model']:.4f} -> "
              f"{x['in_season_2025_wk10plus']['with_team_habits']:.4f} | next season: {x['next_season_2025']['league_model']:.4f} -> "
              f"{x['next_season_2025']['with_team_habits']:.4f}")


if __name__ == "__main__":
    main()
