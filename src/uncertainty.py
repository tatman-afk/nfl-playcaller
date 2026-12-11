"""How sure are the headline numbers? Confidence intervals and calibration on 2025 (never trained on).

- Call-mix gain vs coaches (points and late-game win chance): game-level bootstrap. Plays in the same
  game share weather, opponents and game script, so resampling whole games gives honest intervals.
- Play-value calibration: bin 2025 plays by the value the model predicted for the call that was made
  and compare with what actually happened. Also the slope of actual on predicted "edge" (the called
  play's value minus an average call here): 1 means the edges are the right size, 0 means noise.
- 4th-down conversion calibration: Wilson intervals on the actual rate per bucket.
Writes report_uncertainty.json.
"""
import json
import pickle
import warnings

import numpy as np

import pandas as pd

from tune_mix import season, tilt

warnings.filterwarnings("ignore")
B = 2000
RNG = np.random.default_rng(7)


def game_bootstrap(games, stat):
    """stat(weights per play) -> float. Resamples whole games B times; returns estimate and 90%/95% CI."""
    codes, uniq = pd.factorize(games)
    draws = []
    for _ in range(B):
        counts = RNG.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))
        draws.append(stat(counts[codes].astype(float)))
    d = np.array(draws)
    return dict(estimate=float(stat(np.ones(len(codes)))), ci90=[float(np.quantile(d, .05)), float(np.quantile(d, .95))],
                ci95=[float(np.quantile(d, .025)), float(np.quantile(d, .975))], share_above_zero=float((d > 0).mean()),
                games=int(len(uniq)))


def mix_gain(P, Q, a, r, beta, games):
    T = tilt(P, Q, beta)
    n = np.arange(len(a))
    w = T[n, a] / P[n, a]
    dr_terms = (T * Q).sum(1) + w * (r - Q[n, a]) - r   # doubly robust gain, per play

    def snips(k):
        return (k * w * r).sum() / (k * w).sum() - (k * r).sum() / k.sum()

    def dr(k):
        return (k * dr_terms).sum() / k.sum()
    return dict(snips=game_bootstrap(games, snips), doubly_robust=game_bootstrap(games, dr))


def calibration(Q, a, P, r, games):
    n = np.arange(len(a))
    pred = Q[n, a]
    edge = pred - (P * Q).sum(1)            # called play vs an average call here
    out = (r - (P * Q).sum(1))              # what happened vs an average call here
    bins = pd.qcut(pred, 10, labels=False, duplicates="drop")
    tbl = (pd.DataFrame(dict(b=bins, pred=pred, actual=r)).groupby("b")
           .agg(plays=("actual", "size"), predicted=("pred", "mean"), actual=("actual", "mean"))
           .round(3).reset_index(drop=True))

    def slope(k):
        x, y = edge, out
        mx, my = (k * x).sum() / k.sum(), (k * y).sum() / k.sum()
        return (k * (x - mx) * (y - my)).sum() / (k * (x - mx) ** 2).sum()

    def level_slope(k):
        mx, my = (k * pred).sum() / k.sum(), (k * r).sum() / k.sum()
        return (k * (pred - mx) * (r - my)).sum() / (k * (pred - mx) ** 2).sum()
    return dict(deciles=tbl.to_dict("records"), edge_slope=game_bootstrap(games, slope),
                value_slope=game_bootstrap(games, level_slope))


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 3), round(float(c + h), 3)]


def top_play_gain(P, Q, a, r, beta, games):
    """The app's call: always the realistic play the mix rates highest (no randomness)."""
    from train_concepts import MIN_TENDENCY
    T = np.where(P >= MIN_TENDENCY, tilt(P, Q, beta), -1)
    pi = T.argmax(1)
    n = np.arange(len(a))
    w = (pi == a) / P[n, a]
    dr_terms = Q[n, pi] + w * (r - Q[n, a]) - r

    def snips(k):
        return (k * w * r).sum() / (k * w).sum() - (k * r).sum() / k.sum()
    out = dict(snips=game_bootstrap(games, snips), doubly_robust=game_bootstrap(games, lambda k: (k * dr_terms).sum() / k.sum()))
    out["ess"] = float(w.sum() ** 2 / (w ** 2).sum() / len(w))
    out["coach_made_same_call"] = float((pi == a).mean())
    return out


def main():
    M = pickle.load(open("models_concepts_eval.pkl", "rb"))
    mix = json.load(open("report_mix.json"))
    df = pd.read_parquet("data/plays_concepts.parquet")
    rep = {"bootstrap_draws": B, "resampled_by": "game"}
    for name, key, late in [("points", "outcome", False), ("win", "outcome_wp", True)]:
        P, Q, a, r, te = season(df, M, 2025, key, late)
        rep[f"mix_gain_{name}"] = mix_gain(P, Q, a, r, mix[name]["beta"], te.game_id.values)
        rep[f"top_play_gain_{name}"] = top_play_gain(P, Q, a, r, mix[name]["beta"], te.game_id.values)
        t = rep[f"top_play_gain_{name}"]
        print(f"{name} top play: SNIPS {t['snips']['estimate']:+.4f} 95% {t['snips']['ci95']} | DR "
              f"{t['doubly_robust']['estimate']:+.4f} {t['doubly_robust']['ci95']} | ESS {t['ess']:.2f}")
        if name == "points":
            rep["calibration_points"] = calibration(Q, a, P, r, te.game_id.values)
        g = rep[f"mix_gain_{name}"]
        print(f"{name}: SNIPS {g['snips']['estimate']:+.4f} 95% {g['snips']['ci95']} "
              f"(above 0 in {g['snips']['share_above_zero']:.1%}) | DR {g['doubly_robust']['estimate']:+.4f} "
              f"95% {g['doubly_robust']['ci95']} | {g['snips']['games']} games")
    c = rep["calibration_points"]
    print("value slope", round(c["value_slope"]["estimate"], 2), c["value_slope"]["ci95"],
          "| edge slope", round(c["edge_slope"]["estimate"], 2), c["edge_slope"]["ci95"])
    print(pd.DataFrame(c["deciles"]).to_string())
    f4 = json.load(open("report_fourth.json"))
    rep["fourth_conversion"] = [dict(r, actual_ci95=wilson(float(r["actual"]), int(r["tries"])))
                                for r in f4["conversion_calibration_2024_25"]]
    rep["field_goals"] = [dict(r, actual_ci95=wilson(float(r["actual"]), int(r["kicks"])))
                          for r in f4["fg_calibration_2024_25"]]
    for r in rep["fourth_conversion"]:
        print("4th &", r["togo"], "pred", r["predicted"], "actual", r["actual"], r["actual_ci95"])
    json.dump(rep, open("report_uncertainty.json", "w"), indent=2)


if __name__ == "__main__":
    main()
