"""Label each play with the play TYPE a coach called, using FTN charting data (2022+).

Play types are defined by the design of the call (known before the snap), not by how it
turned out. A sacked play-action pass is still "Play-action pass", so sacks and scrambles count
against the call that produced them. Pass depth is NOT a play type here: sacks and scrambles
have no depth recorded, so splitting by depth would quietly drop the bad outcomes of deep
calls. Depth is handled separately (throws only) in train_concepts.py.
"""
import numpy as np
import pandas as pd

from features import build

CONCEPTS = ["QB sneak", "Inside run", "Outside run", "RPO", "Screen",
            "Dropback pass", "Play-action pass", "Trick play"]


def label(df: pd.DataFrame) -> pd.Series:
    # Penalty-nullified runs have no direction recorded; read it from the play text instead.
    text_inside = df.desc.str.contains(r" (?:up the middle|left guard|right guard) ", na=False)
    inside = df.run_location.eq("middle") | df.run_gap.eq("guard") | (df.run_location.isna() & text_inside)
    conds = [
        df.is_trick_play == True,
        df.is_qb_sneak == True,
        df.is_rpo == True,
        df.is_screen_pass == True,
        (df.is_pass == 1) & (df.is_play_action == True),
        df.is_pass == 1,
        (df.is_pass == 0) & inside,
        df.is_pass == 0,
    ]
    names = ["Trick play", "QB sneak", "RPO", "Screen", "Play-action pass", "Dropback pass",
             "Inside run", "Outside run"]
    return pd.Series(np.select(conds, names, default="Other"), index=df.index)


def main():
    df = build()
    df = df[df.season >= 2022]
    ftn = pd.read_parquet("data/ftn.parquet").rename(
        columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    ftn_cols = ["is_play_action", "is_screen_pass", "is_rpo", "is_trick_play", "is_qb_sneak",
                "is_motion", "n_defense_box", "qb_location"]
    df = df.merge(ftn[["game_id", "play_id"] + ftn_cols], on=["game_id", "play_id"], how="inner")

    df["concept"] = label(df)
    df["motion"] = df.is_motion.fillna(False).astype(int)
    df["def_box"] = df.def_box.fillna(df.n_defense_box)
    df["pass_depth"] = df.pass_length  # only for throws; NaN on sacks/scrambles/runs

    keep = [c for c in df.columns if c in set(
        __import__("features").FEATURES + ["concept", "motion", "pass_depth", "epa", "wpa", "success", "drew_flag",
                                           "is_pass", "season", "week", "game_id", "play_id",
                                           "posteam", "defteam", "official_name", "desc"])]
    # Every season incl. this one (for team tendencies); the models train on seasons with full
    # "who was on the field" data only.
    df[keep].to_parquet("data/plays_concepts_all.parquet")
    df = df[df.season <= __import__("features").MODEL_LAST_SEASON]
    df[keep].to_parquet("data/plays_concepts.parquet")
    print(f"{len(df):,} plays (2022-2025)\n")
    s = df.groupby("concept").agg(plays=("epa", "size"), avg_epa=("epa", "mean"),
                                  success=("success", "mean"))
    print(s.sort_values("plays", ascending=False).round(3))


if __name__ == "__main__":
    main()
