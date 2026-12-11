"""Check the clock rules (src/clock.py) against every 2016-25 regular-season play in the 2nd and 4th quarters.

  - Kneels: when the rule says kneel, how often did the coach kneel? And how many real kneels does it catch?
  - Run the clock / two-minute drill: what coaches called, and the win probability added (WPA) of runs
    vs passes in those spots. WPA is from nflverse's win probability model, which knows the clock.
Writes report_clock.json.
"""
import json

import pandas as pd

from clock import clock_plan

COLS = ["season", "season_type", "qtr", "down", "ydstogo", "yardline_100", "score_differential",
        "quarter_seconds_remaining", "posteam_timeouts_remaining", "defteam_timeouts_remaining", "play_type", "wpa"]


def main():
    d = pd.read_parquet("data/pbp.parquet", columns=COLS)
    d = d[(d.season.between(2016, 2025)) & (d.season_type == "REG") & d.qtr.isin([2, 4]) & d.down.notna()
          & d.play_type.isin(["run", "pass", "qb_kneel", "field_goal"]) & d.quarter_seconds_remaining.notna()].copy()
    d = d[(d.quarter_seconds_remaining <= 330)]
    modes = []
    for r in d.itertuples():
        s = int(r.quarter_seconds_remaining)
        p = clock_plan(int(r.down), int(r.ydstogo), int(r.yardline_100), int(r.score_differential), int(r.qtr),
                       f"{s // 60}:{s % 60:02d}", int(r.posteam_timeouts_remaining or 0), int(r.defteam_timeouts_remaining or 0))
        modes.append(p["mode"] if p else "none")
    d["rule"] = modes
    rep = {}
    d = d[(d.play_type != "field_goal") | (d.rule == "kick_now")]
    k = d[d.rule == "kneel"]
    real_k = d[d.play_type == "qb_kneel"]
    rep["kneel"] = dict(rule_says_kneel=int(len(k)), coach_kneeled_then=float((k.play_type == "qb_kneel").mean()),
                        real_kneels=int(len(real_k)), real_kneels_rule_caught=float((real_k.rule == "kneel").mean()),
                        real_kneels_by_mode=real_k["rule"].value_counts().to_dict())
    for m, want in (("kick_now", "field_goal"), ("hail", "pass")):
        x = d[(d["rule"] == m) & (d.down <= 3)]
        rep[m] = dict(plays=int(len(x)), coaches_did_it=float((x.play_type == want).mean()),
                      what_coaches_did=x.play_type.value_counts(normalize=True).round(3).to_dict())
    for m, want in (("clock", "run"), ("hurry", "pass")):
        x = d[(d["rule"] == m) & d.play_type.isin(["run", "pass"])]
        by = x.groupby(["down", "play_type"]).wpa.agg(["size", "mean"]).unstack()
        rep[m] = dict(plays=int(len(x)), coaches_call_it=float((x.play_type == want).mean()),
                      wpa_run=float(x[x.play_type == "run"].wpa.mean()), wpa_pass=float(x[x.play_type == "pass"].wpa.mean()),
                      by_down={int(dn): {"runs": int(by.loc[dn, ("size", "run")]) if ("size", "run") in by else 0,
                                         "passes": int(by.loc[dn, ("size", "pass")]) if ("size", "pass") in by else 0,
                                         "wpa_run": round(float(by.loc[dn, ("mean", "run")]), 4),
                                         "wpa_pass": round(float(by.loc[dn, ("mean", "pass")]), 4)}
                               for dn in by.index})
    print(json.dumps(rep, indent=1))
    json.dump(rep, open("report_clock.json", "w"), indent=2)


if __name__ == "__main__":
    main()
