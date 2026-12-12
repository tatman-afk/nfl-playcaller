"""Backtest: how to pick ONE primary route for a pass call (2025 Q1-3, vs what each offense
actually targeted, team habits included). The app uses the top of the route mix at beta 1 among routes that beat an
average target (PRIMARY_ROUTE_BETA in playbook.py). Run: PYTHONPATH=src python src/backtest_route_pick.py"""
import warnings, pickle; warnings.filterwarnings("ignore")
import lightgbm as lgb, numpy as np, pandas as pd
from features import FEATURES
from routes import ROUTE_LIST, targeted_routes
from train_concepts import PARAMS, prep, HALF_LIFE, LATE_QTR
from recency import weights
from tune_mix import tilt
import team_tendency as tt
RT = pickle.load(open("routes_models.pkl", "rb")); cats = RT["cats"]
df = pd.read_parquet("data/plays_concepts.parquet")
d = df[df.concept.isin(["Dropback pass", "Play-action pass"])].merge(targeted_routes(), on=["game_id", "play_id"])
d = tt.add_keys(d[d.route.isin(ROUTE_LIST)]).reset_index(drop=True)
tr, va, te = d[d.season <= 2023], d[d.season == 2024], d[d.season == 2025]
yr = lambda x: x.route.map(ROUTE_LIST.index)
f = FEATURES + ["concept", "route"]; w = weights(tr.season, half_life=HALF_LIFE)
fit = lambda m, cols, y: m.fit(prep(tr, cols, cats), y(tr), sample_weight=w, eval_set=[(prep(va, cols, cats), y(va))], callbacks=[lgb.early_stopping(100, verbose=False)])
val = fit(lgb.LGBMRegressor(n_estimators=3000, **PARAMS), f, lambda x: x.epa)
ten = fit(lgb.LGBMClassifier(objective="multiclass", n_estimators=3000, **PARAMS), FEATURES + ["concept"], yr)
te = te[te.qtr < LATE_QTR].dropna(subset=["epa"]).reset_index(drop=True)
P = np.clip(ten.predict_proba(prep(te, FEATURES + ["concept"], cats)), 1e-4, None); P /= P.sum(1, keepdims=True)
# team habits (rolling, same as the app)
K, hl = pickle.load(open("team_models.pkl", "rb"))["routes_params"]
dd = d[d.season <= 2025].reset_index(drop=True)
Pall = np.clip(ten.predict_proba(prep(dd, FEATURES + ["concept"], cats)), 1e-4, None); Pall /= Pall.sum(1, keepdims=True)
Qall = tt.rolling(dd.unit.values, tt.bucket(dd.down, dd.ydstogo, dd.yardline_100), yr(dd).values, Pall,
                  (dd.season + dd.week / 20).values, (dd.season == 2025).values, hl, K)
m = dict(zip(zip(dd.game_id, dd.play_id), Qall)); P = np.array([m[k] for k in zip(te.game_id, te.play_id)])
Q = np.column_stack([val.predict(prep(te.assign(route=r), f, cats)) for r in ROUTE_LIST])
a, r = yr(te).values, te.epa.values; n = np.arange(len(a))
g = te.game_id.values; gi = {x: np.where(g == x)[0] for x in np.unique(g)}; rng = np.random.default_rng(0)
def show(label, pi=None, T=None):
    w = (T[n, a] if T is not None else (pi == a).astype(float)) / P[n, a]
    est = lambda ii: (w[ii] * r[ii]).sum() / w[ii].sum() - r[ii].mean()
    bs = [est(np.concatenate([gi[x] for x in rng.choice(list(gi), len(gi))])) for _ in range(1000)]
    top = pd.Series(np.array(ROUTE_LIST)[pi]).value_counts(normalize=True).head(4).round(2).to_dict() if pi is not None else ""
    print(f"{label:34s} {est(n):+.4f} (CI {np.percentile(bs,2.5):+.4f} to {np.percentile(bs,97.5):+.4f}) ESS {w.sum()**2/(w**2).sum()/len(w):.3f} match {(T[n,a].mean() if T is not None else (pi==a).mean()):.0%} {top}")
show("route mix, beta 1 (current card)", T=tilt(P, Q, 1))
for b in [1, 3, 5, 10, 20]:
    show(f"top of route mix, beta {b}", pi=np.where(P >= .04, tilt(P, Q, b), -1).argmax(1))
show("highest-value realistic route", pi=np.where(P >= .04, Q, -np.inf).argmax(1))
here = (Q * P).sum(1, keepdims=True)          # what an average target is worth here
for b in [1, 3, 5, 10]:
    show(f"top of mix, beta {b}, must beat avg", pi=np.where((P >= .04) & (Q > here), tilt(P, Q, b), -1).argmax(1))
