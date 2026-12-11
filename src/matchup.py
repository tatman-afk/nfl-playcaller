"""Scout the defense for one situation (models: train_coverage.py).

    s = scout(row, "PIT")    # row = situation_row(...) as a one-row DataFrame
    s["coverage"]            # {"Cover 1": 0.31, ...}  this defense, this spot
    s["blitz"]               # chance of 5+ rushers, this defense, this spot
    s["notes"]               # call-vs-look edges that held up in 2022-24 AND 2025, when the look is likely
    s["hints"]               # routes that beat the two most likely coverages (targeted routes)

What it does NOT do: change the call mix. Valuing each pass call against this defense's likely
coverages was tested on 2025 games and didn't line up with real results (report_coverage.json),
so the scouting is shown as information next to the call.
"""
import os
import pickle

import numpy as np

from features import FEATURES
from train_concepts import prep
from train_coverage import COVS, SINGLE_HIGH

COV = pickle.load(open("coverage_models.pkl", "rb")) if os.path.exists("coverage_models.pkl") else None
SINGLE = np.array([c in SINGLE_HIGH for c in COVS])
MAN = np.array([c in ("Cover 0", "Cover 1", "2-Man") for c in COVS])


def _team_adjust(p, weights, team):
    if team is None or team not in weights.index:
        return p
    q = p * weights.loc[team].values
    return q / q.sum()


def scout(row, defense=None):
    if COV is None:
        return None
    X = prep(row, FEATURES, COV["cats"])
    league = COV["coverage"].predict_proba(X)[0]
    cov = _team_adjust(league, COV["team_cov"], defense)
    b_league = float(COV["blitz"].predict_proba(X)[0, 1])
    b = float(_team_adjust(np.array([1 - b_league, b_league]), COV["team_blitz"], defense)[1])
    man = float(cov[MAN].sum())
    notes = []
    for e in COV.get("edges", []):
        p, p_lg = (b, b_league) if e["look"] == "blitz" else (man, float(league[MAN].sum()))
        notes.append(dict(e, chance=p, chance_league=p_lg))
    likely = sorted(COVS, key=lambda c: -cov[COVS.index(c)])[:2]
    return dict(defense=defense if defense in COV["team_cov"].index else None,
                coverage=dict(zip(COVS, cov)), coverage_league=dict(zip(COVS, league)),
                one_high=float(cov[SINGLE].sum()), one_high_league=float(league[SINGLE].sum()),
                man=man, blitz=b, blitz_league=b_league, notes=notes,
                hints={c: COV["route_hints"].get(c, []) for c in likely},
                cov_season=COV["cov_season"], blitz_season=COV["blitz_season"], blitz_weeks=COV["blitz_weeks"])
