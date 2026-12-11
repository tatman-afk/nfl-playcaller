"""How hard should the model push away from what coaches actually call?

The old call sheet ranked plays by predicted value alone, and the top call was a pass on 98% of
snaps (coaches run about 31% of the time). Two reasons:
  1. Passing really is worth more on average. Analysts agree teams run too much on early downs.
  2. The data is biased: teams call play-action, screens and so on when they expect them to work,
     so those plays look better than they would if you called them anywhere.

So the model now recommends a call MIX. It starts from what coaches call in this situation (the
tendency model) and tilts toward plays the outcome model rates higher:

    mix(play) ∝ coaches(play) · exp(beta · (value(play) − best value))

beta = 0 copies the coaches, and a huge beta always calls the top-rated play (the old behaviour).
We judge each beta on REAL outcomes, not the outcome model's own predictions, using standard
off-policy evaluation:
  - SNIPS: reweight each real play by mix / coaches and average its actual EPA.
  - Doubly robust: the outcome model's estimate, corrected by real results.
Both are only trustworthy while the mix stays close to what coaches did (effective sample size,
ESS). We take the largest beta with ESS ≥ 0.93, chosen on 2024 and confirmed on unseen 2025 games.
Writes report_mix.json, read by the app.
"""
import json
import pickle
import warnings

import numpy as np
import pandas as pd

from concepts import CONCEPTS
from features import FEATURES
from train_concepts import LATE_QTR, predict_all, prep

warnings.filterwarnings("ignore")
RUN_IDX = [CONCEPTS.index(c) for c in ("QB sneak", "Inside run", "Outside run")]
MIN_ESS = 0.93
GRID = [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50, 1e4]


def tilt(P, Q, beta):
    T = P * np.exp(beta * (Q - Q.max(1, keepdims=True)))
    return T / T.sum(1, keepdims=True)


def evaluate(P, Q, a, r, beta):
    T = tilt(P, Q, beta)
    n = np.arange(len(a))
    w = T[n, a] / P[n, a]
    return dict(beta=beta,
                snips_gain=float((w * r).sum() / w.sum() - r.mean()),
                dr_gain=float(((T * Q).sum(1) + w * (r - Q[n, a])).mean() - r.mean()),
                ess=float(w.sum() ** 2 / (w ** 2).sum() / len(w)),
                run_share=float(T[:, RUN_IDX].sum(1).mean()),
                top_call_run=float(np.isin(T.argmax(1), RUN_IDX).mean()))


_TEAM = {}


def team_probs(df, M, yr):
    """Each play's call probabilities adjusted for that offense's habits (src/team_tendency.py),
    each week using only earlier games. Keyed by (game_id, play_id)."""
    if yr not in _TEAM:
        import team_tendency as tt
        K, hl = pickle.load(open("team_models.pkl", "rb"))["plays_params"]
        d = tt.add_keys(df[df.concept.isin(CONCEPTS) & (df.season <= yr)]).reset_index(drop=True)
        P = np.clip(M["tendency"].predict_proba(prep(d, FEATURES, M["cats"])), 1e-4, None)
        P /= P.sum(1, keepdims=True)
        Q = tt.rolling(d.unit.values, tt.bucket(d.down, d.ydstogo, d.yardline_100), d.concept.map(CONCEPTS.index).values,
                       P, (d.season + d.week / 20).values, (d.season == yr).values, hl, K)
        m = (d.season == yr).values
        _TEAM[yr] = dict(zip(zip(d.game_id[m], d.play_id[m]), Q[m]))
    return _TEAM[yr]


def season(df, M, yr, key, late=False, team=True):
    """team=True: the baseline is what THIS offense calls here (league model x its habits)."""
    te = df[(df.season == yr) & df.concept.isin(CONCEPTS)]
    te = te[te.qtr >= LATE_QTR] if late else te[te.qtr < LATE_QTR]
    te = te.dropna(subset=["epa", "wpa"]).reset_index(drop=True)
    if team:
        tp = team_probs(df, M, yr)
        P = np.array([tp[k] for k in zip(te.game_id, te.play_id)])
    else:
        P = np.clip(M["tendency"].predict_proba(prep(te, FEATURES, M["cats"])), 1e-4, None)
        P /= P.sum(1, keepdims=True)
    pr = predict_all(M, te, key)
    Q = np.column_stack([np.maximum(pr[(c, 0)], pr[(c, 1)]) for c in CONCEPTS])
    a = te.concept.map({c: i for i, c in enumerate(CONCEPTS)}).values
    r = (te.wpa * 100 if key == "outcome_wp" else te.epa).values
    return P, Q, a, r, te


def pick(rows):
    ok = [x for x in rows if x["ess"] >= MIN_ESS]
    return max(ok, key=lambda x: x["beta"])["beta"]


def main():
    M = pickle.load(open("models_concepts_eval.pkl", "rb"))
    df = pd.read_parquet("data/plays_concepts.parquet")
    report = {"min_ess": MIN_ESS}
    for name, key, late in [("points", "outcome", False), ("win", "outcome_wp", True)]:
        val = [evaluate(*season(df, M, 2024, key, late)[:4], b) for b in GRID]
        beta = pick(val)
        P, Q, a, r, te = season(df, M, 2025, key, late)
        test = [evaluate(P, Q, a, r, b) for b in GRID]
        chosen = next(x for x in test if x["beta"] == beta)
        T = tilt(P, Q, beta)
        by_down = {int(d): {"coaches_run": float(np.isin(a[te.down.values == d], RUN_IDX).mean()),
                            "model_run": float(T[te.down.values == d][:, RUN_IDX].sum(1).mean())}
                   for d in (1, 2, 3)}
        lg = season(df, M, 2025, key, late, team=False)[:4]
        league = dict(beta=pick([evaluate(*season(df, M, 2024, key, late, team=False)[:4], b) for b in GRID]))
        league["check_2025"] = evaluate(*lg, league["beta"])
        report[name] = dict(beta=beta, plays_2025=int(len(a)), chosen_2025=chosen, league_baseline=league,
                            old_top_call_2025=next(x for x in test if x["beta"] == GRID[-1]),
                            coaches_run_share_2025=float(np.isin(a, RUN_IDX).mean()),
                            run_share_by_down_2025=by_down,
                            grid_2024=val, grid_2025=test)
        print(f"{name}: beta {beta} | 2025 {chosen['snips_gain']:+.4f} (SNIPS) {chosen['dr_gain']:+.4f} (DR) "
              f"ESS {chosen['ess']:.2f} | run share {chosen['run_share']:.2f} vs coaches "
              f"{report[name]['coaches_run_share_2025']:.2f}")
    json.dump(report, open("report_mix.json", "w"), indent=2)


if __name__ == "__main__":
    main()
