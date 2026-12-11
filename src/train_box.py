"""Which box look is the defense likely to show? (for kill / check-with-me calls)

The QB's classic pre-snap read is the number of defenders in the box: light box -> run,
stacked box -> throw. This model predicts the chance of each look (5 or fewer, 6, 7, 8+)
from the situation and the offense's personnel, so the call sheet can pair a primary play
with a "kill" play for the other look.
"""
import json
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from features import FEATURES
from train_concepts import PARAMS, prep

warnings.filterwarnings("ignore")
BOX_LOOKS = {"5 or fewer": 5, "6": 6, "7": 7, "8+": 8}   # label -> box count fed to the play model
BOX_FEATURES = [f for f in FEATURES if f != "def_box"]


def box_bin(s):
    return pd.cut(s, [-1, 5, 6, 7, 20], labels=False)   # 0..3 = the four looks


if __name__ == "__main__":
    df = pd.read_parquet("data/plays_concepts.parquet").dropna(subset=["def_box"])
    cats = {"off_personnel": sorted(df.off_personnel.dropna().unique())}
    tr, va, te = df[df.season <= 2023], df[df.season == 2024], df[df.season == 2025]
    m = lgb.LGBMClassifier(objective="multiclass", n_estimators=3000, **PARAMS)
    m.fit(prep(tr, BOX_FEATURES, cats), box_bin(tr.def_box),
          eval_set=[(prep(va, BOX_FEATURES, cats), box_bin(va.def_box))],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict_proba(prep(te, BOX_FEATURES, cats))
    y = box_bin(te.def_box)
    base = np.tile(np.bincount(box_bin(tr.def_box), minlength=4) / len(tr), (len(te), 1))
    report = {"log_loss_model": float(log_loss(y, p)), "log_loss_base_rates": float(log_loss(y, base)),
              "accuracy": float((p.argmax(1) == y).mean())}

    # Evidence table: actual 2022-25 EPA by play type and box look (1st & 2nd down)
    d = df[df.down.isin([1, 2])].assign(look=pd.cut(df.def_box, [-1, 5, 6, 7, 20], labels=list(BOX_LOOKS)))
    report["epa_by_box_1st_2nd_down"] = (
        d.pivot_table(index="concept", columns="look", values="epa", aggfunc="mean", observed=True)
        .round(3).to_dict(orient="index"))
    # ---- Box adjustments per play type ------------------------------------------------
    # The main play model smooths over box x play-type interactions (EPA is noisy), so it
    # shifts every play by about the same amount for a heavy box. Measure how far actual
    # results land from its predictions in each (play type, look) cell, shrunk toward zero
    # when a cell has few plays. Fit on 2024, check that it holds on 2025, then use 2024-25.
    M = pickle.load(open("models_concepts_eval.pkl", "rb"))
    f = FEATURES + ["concept", "motion"]
    d = df[df.season >= 2024].copy()
    d["look"] = box_bin(d.def_box)
    d["res_epa"] = d.epa - M["outcome"].predict(prep(d, f, M["cats"]))
    d["res_wp"] = d.wpa * 100 - M["outcome_wp"].predict(prep(d, f, M["cats"]))
    K = 300  # plays of "no adjustment" mixed into each cell

    def cells(x, col):
        g = x.groupby(["concept", "look"])[col].agg(["sum", "size"])
        return g["sum"] / (g["size"] + K)

    a24, a25 = cells(d[d.season == 2024], "res_epa"), cells(d[d.season == 2025], "res_epa")
    both = pd.concat([a24, a25], axis=1, keys=["y2024", "y2025"]).dropna()
    t25 = d[d.season == 2025]
    adj = t25.set_index(["concept", "look"]).index.map(a24).fillna(0).to_numpy()
    base_pred = t25.epa - t25.res_epa
    report["box_adjustment_check"] = {
        "cell_corr_2024_vs_2025": float(both.y2024.corr(both.y2025)),
        "mse_2025_without": float(((t25.epa - base_pred) ** 2).mean()),
        "mse_2025_with_2024_adjustment": float(((t25.epa - base_pred - adj) ** 2).mean()),
    }
    adj_all = {"epa": cells(d, "res_epa"), "win": cells(d, "res_wp")}
    report["box_adjustment_epa"] = {f"{c} | {list(BOX_LOOKS)[l]}": round(float(v), 3)
                                    for (c, l), v in adj_all["epa"].items()}

    pickle.dump({"model": m, "cats": cats, "adjust": {k: v.to_dict() for k, v in adj_all.items()}},
                open("box_model.pkl", "wb"))
    json.dump(report, open("report_box.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("epa_by_box_1st_2nd_down",)}, indent=2))
