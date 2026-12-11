"""Pre-snap win probability from the game state, so the dashboard can fill in a realistic
win probability for any situation a user types in (the play models use it as an input).
Target is nflverse's own win probability for each play; we learn to reproduce it."""
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
WP_FEATURES = ["score_differential", "game_seconds_remaining", "half_seconds_remaining", "qtr",
               "yardline_100", "down", "ydstogo", "posteam_timeouts_remaining",
               "defteam_timeouts_remaining", "spread_line", "is_home"]

if __name__ == "__main__":
    df = pd.read_parquet("data/plays.parquet").dropna(subset=["wp"])
    tr, te = df[df.season <= 2023], df[df.season >= 2024]
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1)
    m.fit(tr[WP_FEATURES], tr.wp)
    err = np.abs(m.predict(te[WP_FEATURES]) - te.wp)
    print(f"win prob model: mean error {err.mean():.3f}, 95th pct {np.percentile(err, 95):.3f} (2024-25)")
    pickle.dump(m, open("wp_model.pkl", "wb"))

    # Expected points for any game state, same inputs (used to value 4th-down outcomes)
    d2 = pd.read_parquet("data/pbp.parquet")
    d2 = d2[d2.ep.notna() & d2.down.notna() & (d2.season_type == "REG")]
    d2 = d2.assign(is_home=(d2.posteam == d2.home_team).astype(int))
    tr2, te2 = d2[d2.season <= 2023], d2[d2.season >= 2024]
    ep = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1)
    ep.fit(tr2[WP_FEATURES], tr2.ep)
    print(f"expected points model: mean error {np.abs(ep.predict(te2[WP_FEATURES]) - te2.ep).mean():.3f} pts (2024-25)")
    pickle.dump(ep, open("ep_model.pkl", "wb"))
