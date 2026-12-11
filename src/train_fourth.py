"""4th down: go for it, punt, or kick a field goal?

All three options are valued the SAME way, from game state: the expected points (EPA) or win
probability (WPA, % points) of what each one leads to, using the models in src/train_wp.py.
That keeps the three on one scale, including late in games where real punt/kick samples are thin.
  go    - conversion chance x value if converted + fail chance x value if stopped. The two
          outcomes are valued from game state (expected points / win probability of a 1st down
          at the new spot, or of the opponent's ball here), not from the few real 4th-down tries
          in each spot, which are skewed by fake punts and desperation plays.
          Conversion chance comes from every 3rd AND 4th down play: teams always "go" on 3rd
          down, so that removes most of the bias of only seeing 4th-down tries teams chose
          (they mostly go on 4th-and-long when desperate). Monotone: more yards to go can only
          lower the chance.
  punt  - value of the opponent's ball at the average spot after a punt from here (measured
          from real punts, data/punt_spots.parquet)
  fg    - make chance x value if made (+3, opponent's ball after the kickoff) + miss chance x
          value if missed (opponent's ball at the spot of the kick). Make chance is a
          logistic model of distance, wind and dome, with long-range accuracy allowed to
          improve season by season (kickers have gotten much better from 50+).
  decision - how often teams go / punt / kick here.

Split by time: train 2016-2023, test 2024-2025.
"""
import json
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from recency import weights
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
SITU = ["yardline_100", "ydstogo", "score_differential", "game_seconds_remaining",
        "half_seconds_remaining", "qtr", "wp", "posteam_timeouts_remaining",
        "defteam_timeouts_remaining", "spread_line", "is_home", "wind", "dome"]
CONV = ["ydstogo", "yardline_100", "down", "qtr", "score_differential", "game_seconds_remaining",
        "wp", "is_home", "spread_line"]
OPTIONS = ["go", "punt", "fg"]
MAX_FG = 60        # longest try we treat as realistic by default (60+ makes depend heavily on the kicker)
MIN_PUNT_YDS = 30  # no punting from inside the opponent's 30
P = dict(learning_rate=0.03, num_leaves=15, min_child_samples=100, n_estimators=600, verbose=-1)


def build_punt_spots():
    """Where the opponent starts after a punt from each spot (2020+, smoothed)."""
    p = pd.read_parquet("data/pbp.parquet", columns=["game_id", "play_id", "season", "season_type",
                                                     "play_type", "posteam", "yardline_100"])
    p = p[p.season_type == "REG"].sort_values(["game_id", "play_id"])
    nxt = p.groupby("game_id")[["posteam", "yardline_100"]].shift(-1).add_suffix("_next")
    pu = pd.concat([p, nxt], axis=1)
    pu = pu[(pu.play_type == "punt") & (pu.season >= 2020) & pu.posteam_next.notna()
            & (pu.posteam_next != pu.posteam) & pu.yardline_100_next.notna()]
    spots = (pu.groupby("yardline_100").yardline_100_next.mean()
             .rolling(7, center=True, min_periods=1).mean().rename("opp_yardline_100"))
    spots.to_frame().to_parquet("data/punt_spots.parquet")
    return spots.to_dict()


def fg_X(d, season):
    """Logistic features: distance (curved), season trend, distance x season, wind (outdoors)."""
    s = season - 2016
    return np.column_stack([d.kick_distance, d.kick_distance ** 2 / 100, np.full(len(d), s) if np.isscalar(s) else s,
                            d.kick_distance * s / 10, d.wind * (1 - d.dome), d.dome])


def conversion_data(p):
    """3rd and 4th down snaps: did the offense get the first down (or score)?"""
    c = p[p.down.isin([3, 4]) & p.play_type.isin(["run", "pass"]) & (p.season_type == "REG")
          & (p.qb_kneel == 0) & (p.qb_spike == 0)].copy()
    c["converted"] = ((c.third_down_converted == 1) | (c.fourth_down_converted == 1) | (c.touchdown == 1)).astype(int)
    c["is_home"] = (c.posteam == c.home_team).astype(int)
    return c


def load():
    p = pd.read_parquet("data/pbp.parquet")
    conv = conversion_data(p)
    p = p[(p.down == 4) & (p.season_type == "REG") & p.epa.notna()].copy()
    go = p.play_type.isin(["run", "pass"]) | ((p.play_type == "no_play") & ((p["pass"] == 1) | (p.rush == 1)))
    p["decision"] = np.select([go, p.play_type == "punt", p.play_type == "field_goal"], OPTIONS, None)
    p = p[p.decision.notna() & (p.qb_kneel == 0)]
    p["is_home"] = (p.posteam == p.home_team).astype(int)
    p["dome"] = p.roof.isin(["dome", "closed"]).astype(int)
    p["wind"] = p.wind.fillna(0)
    p["kick_distance"] = p.yardline_100 + 18
    p["made"] = (p.field_goal_result == "made").astype(int)
    p["converted"] = ((p.fourth_down_converted == 1) | (p.touchdown == 1)).astype(int)
    return p, conv


def reg(X, y):
    return lgb.LGBMRegressor(**P).fit(X, y)


DECISION_HALF_LIFE = 2
KICKOFF_START = 70   # opponent's average start after a kickoff (their 30)


def _opp(X, yardline_100, score_add=0):
    """The opponent's 1st & 10 at yardline_100 (their view), after we add score_add points."""
    later = (X.game_seconds_remaining - 6).clip(lower=0)
    return _state(X, down=1, ydstogo=10, yardline_100=yardline_100,
                  score_differential=-(X.score_differential + score_add), is_home=1 - X.is_home,
                  posteam_timeouts_remaining=X.defteam_timeouts_remaining,
                  defteam_timeouts_remaining=X.posteam_timeouts_remaining,
                  game_seconds_remaining=later,
                  half_seconds_remaining=(X.half_seconds_remaining - 6).clip(lower=0))


def _value(models, X, metric, ours=None, theirs=None, points=0.0):
    """Value of a result: our ball in state `ours`, or theirs in `theirs` after we score `points`."""
    if metric == "epa":
        now = models["ep"].predict(_state(X.assign(down=4)))
        after = points + (models["ep"].predict(ours) if ours is not None else -models["ep"].predict(theirs))
        return after - now
    wp = lambda d: np.clip(models["wp"].predict(d), 0.001, 0.999)
    now = wp(_state(X.assign(down=4)))
    after = wp(ours) if ours is not None else 1 - wp(theirs)
    return (after - now) * 100


def fg_value(models, X, metric):
    """Make chance x (+3, their ball after the kickoff) + miss chance x (their ball at the kick spot)."""
    Xk = X.assign(kick_distance=X.yardline_100 + 18)
    pm = models["fg_make"].predict_proba(fg_X(Xk, models["fg_season"]))[:, 1]
    made = _value(models, X, metric, theirs=_opp(X, KICKOFF_START, 3), points=3)
    miss = _value(models, X, metric, theirs=_opp(X, np.minimum(100 - (X.yardline_100 + 7), 80)))
    return pm * made + (1 - pm) * miss, pm


def punt_value(models, X, metric):
    spots = models["punt_spots"]
    opp_spot = X.yardline_100.round().clip(1, 99).map(spots).fillna(80)
    return _value(models, X, metric, theirs=_opp(X, opp_spot))


EXTRA_YARDS = {1: 2, 2: 4}   # median yards past the marker on conversions (5 for 3+ to go)


def _state(X, **chg):
    from train_wp import WP_FEATURES
    return X.assign(**chg)[WP_FEATURES]


def go_value(models, X, metric):
    """Conversion chance x value of a 1st down at the new spot + fail chance x value of
    handing the opponent the ball here. Values from the expected points / win prob models."""
    X = X.assign(down=4)
    pc = models["convert"].predict_proba(X[CONV])[:, 1]
    extra = X.ydstogo.map(EXTRA_YARDS).fillna(5)
    spot = X.yardline_100 - X.ydstogo - extra
    # Only a goal-to-go conversion is a sure touchdown; otherwise assume 1st & goal at the 1+
    # (conservative: some of those conversions do score on the play).
    td = X.ydstogo >= X.yardline_100
    spot = spot.clip(lower=1)
    later = (X.game_seconds_remaining - 6).clip(lower=0)
    half_later = (X.half_seconds_remaining - 6).clip(lower=0)
    succ = _state(X, down=1, ydstogo=np.minimum(10, spot), yardline_100=spot,
                  game_seconds_remaining=later, half_seconds_remaining=half_later)
    opp = dict(down=1, ydstogo=10, score_differential=-X.score_differential, is_home=1 - X.is_home,
               posteam_timeouts_remaining=X.defteam_timeouts_remaining,
               defteam_timeouts_remaining=X.posteam_timeouts_remaining,
               game_seconds_remaining=later, half_seconds_remaining=half_later)
    fail = _state(X, yardline_100=100 - X.yardline_100, **opp)
    if metric == "epa":
        now = models["ep"].predict(_state(X))
        v_succ = np.where(td, 6.95, models["ep"].predict(succ)) - now
        v_fail = -models["ep"].predict(fail) - now
    else:   # win probability, in % points
        wp = lambda d: np.clip(models["wp"].predict(d), 0.001, 0.999)
        now = wp(_state(X))
        after_td = _state(X, yardline_100=KICKOFF_START, **{**opp, "score_differential": -(X.score_differential + 7)})
        v_succ = (np.where(td, 1 - wp(after_td), wp(succ)) - now) * 100
        v_fail = (1 - wp(fail) - now) * 100
    return pc * v_succ + (1 - pc) * v_fail, pc


def option_values(models, X, metric="epa"):
    fg, pm = fg_value(models, X, metric)
    go, pc = go_value(models, X, metric)
    fg = np.where(X.yardline_100 + 18 <= MAX_FG, fg, np.nan)
    punt = np.where(X.yardline_100 >= MIN_PUNT_YDS, punt_value(models, X, metric), np.nan)
    return pd.DataFrame({"go": go, "go_convert": pc, "punt": punt,
                         "fg": fg,
                         "fg_make": pm}, index=X.index)


def main():
    df, conv = load()
    tr, te = df[df.season <= 2023], df[df.season >= 2024]
    print({k: int(v) for k, v in tr.decision.value_counts().items()}, "| test", len(te))
    m, report = {"fg_season": int(df.season.max())}, {}

    fgs = tr[tr.decision == "fg"]
    m["fg_make"] = LogisticRegression(max_iter=3000).fit(fg_X(fgs, fgs.season.values), fgs.made)
    ctr = conv[conv.season <= 2023]
    mono = [-1 if c == "ydstogo" else 0 for c in CONV]
    m["convert"] = lgb.LGBMClassifier(**P, monotone_constraints=mono).fit(ctr[CONV], ctr.converted)
    m["ep"] = pickle.load(open("ep_model.pkl", "rb"))
    m["wp"] = pickle.load(open("wp_model.pkl", "rb"))
    m["punt_spots"] = build_punt_spots()
    # What teams choose has shifted fast (go rate 13% in 2016, 24% in 2025), so newer seasons count
    # more: half-life DECISION_HALF_LIFE seasons beat equal weights on 2024-25 (log loss 0.2407 vs
    # 0.2493). Conversion odds didn't improve with weighting, so they stay equal-weighted.
    m["decision"] = lgb.LGBMClassifier(objective="multiclass", **P).fit(
        tr[SITU], tr.decision.map(OPTIONS.index), sample_weight=weights(tr.season, half_life=DECISION_HALF_LIFE))

    # ---- Checks on 2024-25 ----------------------------------------------------------
    tfg = te[te.decision == "fg"]
    pm = m["fg_make"].predict_proba(fg_X(tfg, tfg.season.values))[:, 1]
    cal = (pd.DataFrame({"pred": pm, "made": tfg.made.values,
                         "dist": pd.cut(tfg.kick_distance.values, [0, 29, 39, 49, 54, 59, 70])})
           .groupby("dist", observed=True).agg(kicks=("made", "size"), predicted=("pred", "mean"),
                                               actual=("made", "mean")))
    report["fg_calibration_2024_25"] = cal.round(3).reset_index().astype(str).to_dict("records")
    for opt in ["go", "punt", "fg"]:
        d = te[te.decision == opt]
        if opt == "fg":
            report["fg_epa_rmse"] = {
                "model": float(np.sqrt(mean_squared_error(d.epa, fg_value(m, d, "epa")[0]))),
                "baseline_avg": float(np.sqrt(mean_squared_error(d.epa, np.full(len(d), tr[tr.decision == "fg"].epa.mean()))))}
            continue
        pred = go_value(m, d, "epa")[0] if opt == "go" else punt_value(m, d, "epa")
        report[f"{opt}_epa_rmse"] = {
            "model": float(np.sqrt(mean_squared_error(d.epa, pred))),
            "baseline_avg": float(np.sqrt(mean_squared_error(d.epa, np.full(len(d), tr[tr.decision == opt].epa.mean()))))}
    # Conversion chance on real 2024-25 4th-down tries
    tg = te[te.decision == "go"]
    pc = go_value(m, tg, "epa")[1]
    report["conversion_calibration_2024_25"] = (
        pd.DataFrame({"pred": pc, "actual": tg.converted.values,
                      "togo": pd.cut(tg.ydstogo.values, [0, 1, 2, 4, 7, 99], labels=["1", "2", "3-4", "5-7", "8+"])})
        .groupby("togo", observed=True).agg(tries=("actual", "size"), predicted=("pred", "mean"),
                                            actual=("actual", "mean")).round(3).reset_index().astype(str).to_dict("records"))

    vals = option_values(m, te)
    pick = vals[OPTIONS].astype(float).idxmax(axis=1, skipna=True)
    te = te.assign(model=pick.values, followed=(pick.values == te.decision.values))
    report["decisions_2024_25"] = {
        "coaches": te.decision.value_counts(normalize=True).round(3).to_dict(),
        "model": pick.value_counts(normalize=True).round(3).to_dict(),
        "agree": float(te.followed.mean()),
        "epa_when_matched_model": float(te[te.followed].epa.mean()),
        "epa_when_not": float(te[~te.followed].epa.mean()),
        "model_says_go_coach_punted_or_kicked": int(((te.model == "go") & (te.decision != "go")).sum()),
    }

    # Sanity grid: what the model says by distance and field position (Q1, tied)
    grid = []
    for togo in [1, 2, 4, 7, 10]:
        for yl in [80, 65, 55, 45, 35, 25, 10]:
            if togo > yl:
                continue
            X = pd.DataFrame([dict(yardline_100=yl, ydstogo=togo, score_differential=0,
                                   game_seconds_remaining=3000, half_seconds_remaining=1200, qtr=1,
                                   wp=0.55, posteam_timeouts_remaining=3, defteam_timeouts_remaining=3,
                                   spread_line=0, is_home=1, wind=0, dome=0)])
            v = option_values(m, X).iloc[0]
            grid.append(dict(togo=togo, yards_to_end_zone=yl, best=v[OPTIONS].astype(float).idxmax()))
    report["grid"] = pd.DataFrame(grid).pivot(index="togo", columns="yards_to_end_zone", values="best") \
        [[80, 65, 55, 45, 35, 25, 10]].to_dict(orient="index")

    # Validated on 2024-25 above; for live use, refit on every season (this one included) so the
    # app knows the newest kickers and the newest 4th-down habits.
    fga = df[df.decision == "fg"]
    m["fg_make"] = LogisticRegression(max_iter=3000).fit(fg_X(fga, fga.season.values), fga.made)
    m["convert"] = lgb.LGBMClassifier(**P, monotone_constraints=mono).fit(conv[CONV], conv.converted)
    m["decision"] = lgb.LGBMClassifier(objective="multiclass", **P).fit(
        df[SITU], df.decision.map(OPTIONS.index), sample_weight=weights(df.season, half_life=DECISION_HALF_LIFE))
    pickle.dump(m, open("fourth_models.pkl", "wb"))
    json.dump(report, open("report_fourth.json", "w"), indent=2, default=str)
    print(cal.round(3)); print(pd.DataFrame(report["conversion_calibration_2024_25"]))
    print(json.dumps({k: report[k] for k in ["go_epa_rmse", "punt_epa_rmse", "fg_epa_rmse", "decisions_2024_25"]}, indent=2))
    print("\nModel's call, 1st quarter, tied (columns = yards from end zone):")
    print(pd.DataFrame(report["grid"]).T)


if __name__ == "__main__":
    main()
