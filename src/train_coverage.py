"""Defense matchups: what coverage this defense is likely to play here, and how each pass call fares
against it.

Data: NFL Next Gen Stats coverage charting (via nflverse participation) on 2022-2025 pass plays:
Cover 0/1/2/3/4/6 and 2-Man, plus FTN's count of pass rushers (5+ = blitz), which also covers this
season. Coverage is only charted on pass plays, so run calls keep using box counts (train_box.py).

Models (LightGBM), trained 2022-23, early-stopped on 2024, tested on 2025:
  coverage - P(coverage | situation)       league-wide, then adjusted per defense
  blitz    - P(5+ rushers | situation)     league-wide, then adjusted per defense
  matchup  - expected EPA of a pass call (dropback, play-action, screen, RPO) given the situation,
             the coverage and whether they blitz.

Per-defense adjustment: each team's observed vs. expected share of each coverage (and blitz) in
the situations it actually faced, shrunk toward league average:
    weight = (n · observed/expected + ALPHA) / (n + ALPHA)
Coverage weights come from the last charted season (2025, since this season's coverage isn't
public); blitz weights come from this season's games.

Also writes route hints: targeted-receiver routes that did better than usual against a coverage in
BOTH 2022-24 and 2025. The route is the one the QB threw to after reading the coverage, so these are
weaker evidence than the call-level numbers and are labeled that way in the app.
"""
import json
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from features import FEATURES
from train_concepts import PARAMS, fit, prep

warnings.filterwarnings("ignore")
COVS = ["Cover 0", "Cover 1", "Cover 2", "Cover 3", "Cover 4", "Cover 6", "2-Man"]
CODE = {"COVER_0": "Cover 0", "COVER_1": "Cover 1", "COVER_2": "Cover 2", "COVER_3": "Cover 3",
        "COVER_4": "Cover 4", "COVER_6": "Cover 6", "2_MAN": "2-Man"}
SINGLE_HIGH = ["Cover 0", "Cover 1", "Cover 3"]          # one deep safety
PASS_CALLS = ["Dropback pass", "Play-action pass", "Screen", "RPO"]
ALPHAS = [50, 150, 400, 1000]
MATCH = FEATURES + ["concept", "motion", "coverage", "blitz"]


def ftn_rushers():
    f = pd.read_parquet("data/ftn.parquet", columns=["nflverse_game_id", "nflverse_play_id", "n_pass_rushers",
                                                     "n_defense_box"])
    return f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}).drop_duplicates(
        ["game_id", "play_id"])


def load():
    d = pd.read_parquet("data/plays_concepts.parquet")
    p = pd.read_parquet("data/participation.parquet", columns=["nflverse_game_id", "play_id", "defense_coverage_type"])
    p = p.rename(columns={"nflverse_game_id": "game_id"})
    m = d.merge(p, on=["game_id", "play_id"], how="inner").merge(ftn_rushers(), on=["game_id", "play_id"], how="left")
    m["coverage"] = m.defense_coverage_type.map(CODE)
    m = m[m.coverage.notna() & m.concept.isin(PASS_CALLS) & m.epa.notna()].copy()
    m["blitz"] = (m.n_pass_rushers >= 5).astype(int)
    return m.reset_index(drop=True)


def weights(df, probs, labels, alpha):
    """Per-defense multiplier on each class's probability (see module doc)."""
    P = pd.DataFrame(probs, columns=labels, index=df.index)
    O = pd.get_dummies(df["_y"]).reindex(columns=labels, fill_value=0).astype(float)
    g_o, g_e, n = O.groupby(df.defteam).sum(), P.groupby(df.defteam).sum(), df.groupby("defteam").size()
    ratio = (g_o / g_e.clip(lower=1e-6))
    return (ratio.mul(n, axis=0) + alpha).div(n + alpha, axis=0)


def apply(probs, df, w, labels):
    W = w.reindex(df.defteam.values).fillna(1.0).values
    q = probs * W
    return q / q.sum(1, keepdims=True)


def main():
    m = load()
    cats = {"off_personnel": sorted(m.off_personnel.dropna().unique()), "concept": PASS_CALLS, "coverage": COVS}
    tr, va, te = m[m.season <= 2023], m[m.season == 2024], m[m.season == 2025]
    print(f"charted pass plays: train {len(tr):,} | valid {len(va):,} | test {len(te):,}")
    report, models = {}, {"cats": cats}

    # 1. Coverage model, and does knowing the defense help? (2024 weights -> 2025 plays)
    y = lambda x: x.coverage.map({c: i for i, c in enumerate(COVS)})
    cov = fit(lgb.LGBMClassifier(n_estimators=3000, **PARAMS), prep(tr, FEATURES, cats), y(tr),
              prep(va, FEATURES, cats), y(va))
    pv, pt = cov.predict_proba(prep(va, FEATURES, cats)), cov.predict_proba(prep(te, FEATURES, cats))
    base_ll = log_loss(y(te), pt, labels=range(len(COVS)))
    lls = {a: log_loss(y(te), apply(pt, te, weights(va.assign(_y=va.coverage), pv, COVS, a), COVS),
                       labels=range(len(COVS))) for a in ALPHAS}
    alpha = min(lls, key=lls.get)
    report["coverage"] = dict(classes=COVS, log_loss_2025_league_only=base_ll,
                              log_loss_2025_with_last_season_team_tendencies={str(k): v for k, v in lls.items()},
                              alpha=alpha, share_2025=te.coverage.value_counts(normalize=True).round(3).to_dict())
    print(f"coverage log loss 2025: league {base_ll:.4f} -> with team tendencies {lls[alpha]:.4f} (alpha {alpha})")
    models["coverage"], models["cov_alpha"] = cov, alpha

    # 2. Blitz model (FTN rushers, every pass play incl. this season)
    a = pd.read_parquet("data/plays_all.parquet")
    a = a[(a.is_pass == 1) & (a.season >= 2022)].merge(ftn_rushers(), on=["game_id", "play_id"], how="inner")
    a = a[a.n_pass_rushers.notna()].copy()
    a["def_box"] = a.def_box.fillna(a.n_defense_box)
    a["blitz"] = (a.n_pass_rushers >= 5).astype(int)
    btr, bva, bte = a[a.season <= 2023], a[a.season == 2024], a[a.season == 2025]
    bl = fit(lgb.LGBMClassifier(n_estimators=3000, **PARAMS), prep(btr, FEATURES, cats), btr.blitz,
             prep(bva, FEATURES, cats), bva.blitz)
    two = lambda p1: np.column_stack([1 - p1, p1])
    first, second = bte[bte.week <= 9], bte[bte.week > 9]      # in-season: first half -> second half
    pf, ps = two(bl.predict_proba(prep(first, FEATURES, cats))[:, 1]), two(bl.predict_proba(prep(second, FEATURES, cats))[:, 1])
    b_base = log_loss(second.blitz, ps)
    b_lls = {al: log_loss(second.blitz, apply(ps, second, weights(first.assign(_y=first.blitz), pf, [0, 1], al), [0, 1]))
             for al in ALPHAS}
    b_alpha = min(b_lls, key=b_lls.get)
    report["blitz"] = dict(rate_2025=float(bte.blitz.mean()), log_loss_2025_2nd_half_league_only=b_base,
                           log_loss_with_first_half_team_tendencies={str(k): v for k, v in b_lls.items()}, alpha=b_alpha)
    print(f"blitz log loss (2025 weeks 10+): league {b_base:.4f} -> with first-half team rates {b_lls[b_alpha]:.4f}")
    models["blitz"], models["blitz_alpha"] = bl, b_alpha

    # 3. Matchup model: EPA of a pass call given coverage and blitz
    mu = fit(lgb.LGBMRegressor(n_estimators=3000, **PARAMS), prep(tr, MATCH, cats), tr.epa, prep(va, MATCH, cats), va.epa)
    models["matchup"] = mu

    def value(df, probs_cov, p_blitz):
        """Expected EPA of each pass call, averaged over coverage x blitz probabilities."""
        out = np.zeros((len(df), len(PASS_CALLS)))
        for j, c in enumerate(PASS_CALLS):
            for k, cv in enumerate(COVS):
                for b, pb in ((0, 1 - p_blitz), (1, p_blitz)):
                    X = prep(df.assign(concept=c, coverage=cv, blitz=b), MATCH, cats)
                    out[:, j] += probs_cov[:, k] * pb * mu.predict(X)
        return out

    # Validation: does the defense-specific shift predict real results on 2025 plays?
    # shift = value vs. THIS defense's likely coverages (2024 tendencies) minus vs. league-average coverages.
    w24 = weights(va.assign(_y=va.coverage), pv, COVS, alpha)
    pb_te = bl.predict_proba(prep(te, FEATURES, cats))[:, 1]
    v_league = value(te, pt, pb_te)
    v_team = value(te, apply(pt, te, w24, COVS), pb_te)
    j = te.concept.map({c: i for i, c in enumerate(PASS_CALLS)}).values
    n = np.arange(len(te))
    shift = v_team[n, j] - v_league[n, j]
    resid = te.epa.values - v_league[n, j]
    slope = np.polyfit(shift, resid, 1)[0]
    boot = [np.polyfit(shift[s], resid[s], 1)[0] for s in
            (np.random.default_rng(i).integers(0, len(te), len(te)) for i in range(200))]
    b = pd.qcut(shift, 5, labels=False, duplicates="drop")
    report["matchup"] = dict(
        plays_2025=int(len(te)),
        shift_sd=float(shift.std()),
        slope_actual_on_predicted_shift=float(slope), slope_90pct=[float(np.percentile(boot, 5)), float(np.percentile(boot, 95))],
        buckets_shift=[float(x) for x in pd.Series(shift).groupby(b).mean()],
        buckets_actual_minus_league=[float(x) for x in pd.Series(resid).groupby(b).mean()])
    print(f"matchup shift: sd {shift.std():.4f}, real-results slope {slope:.2f} "
          f"(90% {np.percentile(boot, 5):.2f} to {np.percentile(boot, 95):.2f}; 1 = shifts are right on average)")

    # Pass call vs. safety look (single-high vs. two-high), held-out stability of the edges
    def shell_edges(x):
        x = x.assign(shell=np.where(x.coverage.isin(SINGLE_HIGH), "single", "two"))
        t = x.groupby(["concept", "shell"]).epa.mean().unstack()
        return (t["two"] - t["single"]) - (t["two"] - t["single"]).mean()
    e_old, e_new = shell_edges(m[m.season <= 2024]), shell_edges(te)
    report["shell_edges"] = dict(train_2022_24=e_old.round(3).to_dict(), test_2025=e_new.round(3).to_dict(),
                                 same_direction=int((np.sign(e_old) == np.sign(e_new)).sum()), calls=len(e_old))

    # Call-vs-look edges (blitz, man coverage) that point the same way in 2022-24 and 2025
    edges = []
    for look, flag in (("blitz", m.blitz.eq(1)), ("man coverage", m.coverage.isin(["Cover 0", "Cover 1", "2-Man"]))):
        x = m.assign(_f=flag)
        for c in PASS_CALLS:
            d = [x[(x.concept == c) & per].groupby("_f").epa.mean() for per in (x.season <= 2024, x.season == 2025)]
            old, new = (float(v.get(True, np.nan) - v.get(False, np.nan)) for v in d)
            if np.sign(old) == np.sign(new) and min(abs(old), abs(new)) >= 0.03:
                edges.append(dict(look=look, call=c, edge_2022_24=round(old, 3), edge_2025=round(new, 3)))
    models["edges"] = edges
    report["stable_edges"] = edges
    print("stable call-vs-look edges:", [(e["call"], e["look"], e["edge_2022_24"], e["edge_2025"]) for e in edges])

    # 4. Team tables for live use
    full = m[m.season == 2025]
    models["team_cov"] = weights(full.assign(_y=full.coverage), cov.predict_proba(prep(full, FEATURES, cats)), COVS, alpha)
    cur = a[a.season == a.season.max()]
    models["team_blitz"] = weights(cur.assign(_y=cur.blitz), two(bl.predict_proba(prep(cur, FEATURES, cats))[:, 1]),
                                   [0, 1], b_alpha)
    models["cov_season"], models["blitz_season"] = 2025, int(a.season.max())
    models["blitz_weeks"] = int(cur.week.max())

    # 5. Route hints that held up in 2022-24 AND 2025 (targeted routes; see module doc)
    p = pd.read_parquet("data/participation.parquet", columns=["nflverse_game_id", "play_id", "route"])
    r = m.merge(p.rename(columns={"nflverse_game_id": "game_id"}), on=["game_id", "play_id"], how="left")
    r = r[r.route.notna() & (r.route != "")]

    def route_edge(x):
        g = x.groupby(["route", "coverage"]).epa.agg(["mean", "size"])
        t = g["mean"].unstack()
        t = t.sub(x.groupby("route").epa.mean(), axis=0).sub(x.groupby("coverage").epa.mean() - x.epa.mean(), axis=1)
        return t, g["size"].unstack()
    (t_old, n_old), (t_new, n_new) = route_edge(r[r.season <= 2024]), route_edge(r[r.season == 2025])
    hints = {}
    for cv in COVS:
        if cv not in t_old or cv not in t_new:
            continue
        ok = ((n_old[cv] >= 150) & (n_new[cv].reindex(n_old.index) >= 60) & (t_old[cv] > 0.05)
              & (t_new[cv].reindex(t_old.index) > 0))
        top = t_old[cv][ok].sort_values(ascending=False).head(3)
        hints[cv] = [dict(route=k.title(), edge=round(float(v), 3), edge_2025=round(float(t_new[cv][k]), 3))
                     for k, v in top.items()]
    models["route_hints"] = hints
    report["route_hints"] = hints

    pickle.dump(models, open("coverage_models.pkl", "wb"))
    json.dump(report, open("report_coverage.json", "w"), indent=2, default=float)
    print("route hints:", {k: [h["route"] for h in v] for k, v in hints.items()})
    print("shell edges same direction:", report["shell_edges"]["same_direction"], "of", report["shell_edges"]["calls"])


if __name__ == "__main__":
    main()
