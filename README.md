# NFL Play-Caller

**Calls the next play for any NFL situation, live, before every snap.** It picks among eight play
types, decides go / punt / kick on 4th down, pairs each call with an audible against the likely box,
and scouts the defense. It's trained on nflverse play-by-play, charting and participation data, and
every model is tested on a season it never saw.

**Live app: [nflplaycaller.streamlit.app](https://nflplaycaller.streamlit.app/)** (it may take ~30 seconds to wake up) · Built with Python, LightGBM, Streamlit and ESPN's public game feed.

![Live page during MIN @ NE: the scorebug, the call mix, the best play and a scouting card](assets/shot_live.png)

## What I'd want an analyst to know
| Question | Answer (tested on 2025, never seen in training) |
|---|---|
| Does following the model help? | The model's call (the realistic play its mix rates highest, no randomness) beats what each offense actually called by **+0.046 EPA/play** (95% CI +0.029 to +0.063, off-policy self-normalized IPS against that team's own habits; doubly robust +0.043). Leaning the whole mix gives a smaller but sturdier +0.016 (+0.012 to +0.020). Game-level bootstrap over 272 games. |
| Is it just "always pass"? | No. Ranking by predicted value alone said "pass" on 98% of snaps, and its estimated gains rested on 0.7% of the data. The mix runs 33% / 26% / 13% on 1st / 2nd / 3rd down (coaches: 45% / 32% / 16%). |
| 4th down? | Goes for it 44% of the time vs coaches' 23% on 2024–25 4th downs, agreeing with the coach 67% of the time. Every conversion and field-goal bucket's prediction falls inside the 95% interval of the actual rate (e.g. 4th & 1: 69% predicted, 66% actual, 62–70%). |
| Are the play values calibrated? | Yes. On 2025, actual EPA vs predicted has slope **1.17** (95% CI 0.97 to 1.37), and the model's edge over an average call has slope 1.15 (0.88 to 1.42). Slightly above 1 means the values are a bit too cautious, not overconfident. One play's result is mostly luck, so a single-play prediction is only slightly better than an average (RMSE 1.104 vs 1.107). The signal shows up across many plays. |
| Does it know each team? | Yes: each offense's own play-calling, route and 4th-down habits, keyed by head coach, with this season's games weighted most. Predicting which play gets called, held-out 2025 weeks 10+: log loss 1.306 → 1.286. Team strength, players and the defense's habits were already in. |
| Routes? | Every pass call names a primary route (+0.11 EPA per targeted pass on 2025, 95% CI +0.04 to +0.18, thin sample). Which route to feature as the target: when the model rated a route above an average target here, it did better by about that much (slope **1.09**, 95% CI 0.90 to 1.30). The route mix gains **+0.018 EPA per targeted pass** (+0.015 to +0.022). Only the targeted route is charted, so this isn't a full concept. |
| Late game? | Ranking by win probability: +0.05% win chance per play (95% CI −0.004 to +0.095; doubly robust −0.02 to +0.09). Both intervals reach zero, so this one is suggestive, not proven. |
| Late-game clock? | Kneels when the clock can be run out (coaches knelt 81% of the time the rule fires), kicks or throws to the end zone on the last play (85% / 92% agreement) and always runs when protecting a lead in the last 5:00, which beat passing in win chance on every down in 2016–25. |
| Does knowing the defense help? | Its blitz habits, yes (log loss 0.549 → 0.540). Its coverage habits, a little (1.659 → 1.645). Picking pass calls to beat its likely coverage did **not** hold up, so it's shown as scouting and kept out of the call. |
| Referees? | Holding and roughing rates are stable by crew; pass interference isn't. Even a flag-happy crew moves a pass play's flag chance only from about 3.3% to 3.7%. |

**Things I'd flag myself:** the app's call is fixed for a given situation, so it's predictable; the backtest assumes defenses don't adjust to it. the intervals cover which 2025 games happened, not refitting the models ([src/uncertainty.py](src/uncertainty.py)). Also, the data only contains the calls coaches chose, so plays called when
they're expected to work look better than they are (selection bias). The call mix is limited to how
far off-policy evaluation can vouch for it, for that reason. ESPN's feed is free but unofficial.

## How it's organized
| Piece | Code | Tested how |
|---|---|---|
| Play type values (EPA, and win probability late) | [train_concepts.py](src/train_concepts.py) | 2025 backtest by model view of the call |
| Call mix | [tune_mix.py](src/tune_mix.py) | β tuned on 2024, off-policy evaluation on 2025 |
| Box looks and call + kill | [train_box.py](src/train_box.py) | pass-vs-run edge by box, 2024–25 |
| 4th down | [train_fourth.py](src/train_fourth.py) | calibration of conversion and FG make rates |
| Defense scouting | [train_coverage.py](src/train_coverage.py) | log loss vs league-only, 2025 |
| Routes for the pass | [train_routes.py](src/train_routes.py) | route-value slope and off-policy route mix, 2025 |
| Team and coach habits | [train_team.py](src/train_team.py) | log loss vs league-only, later 2025 weeks and next season |
| Recency weighting | [tune_recency.py](src/tune_recency.py) | half-lives compared on held-out 2025 |
| Live feed and replays | [espn.py](src/espn.py) | replay snaps checked against nflverse (118 of 129 exact; the rest are penalties or rows nflverse lacks) |
| Dashboard | [app.py](app.py), [views/](views) | Streamlit |

## Play-type call sheet (2022–2025)
Beyond run vs pass, [src/playbook.py](src/playbook.py) ranks **eight play types** for a situation,
using FTN charting labels on 133,000 plays: QB sneak, inside run, outside run, RPO, screen,
dropback pass, play-action pass and trick play. It also says whether pre-snap motion helps, and
for passes whether to look short or deep.

```
3 & 10, 55 yds from end zone
  #  Play type          Exp. pts  Motion       Teams call it  Note
  1  Dropback pass         -0.11  either                88%  look deep
  2  Screen                -0.14  either                 4%  thin data (113 similar plays)
  -- Rarely called here: the model is guessing, treat as ideas only --
  ?  Play-action pass      +0.06  either                 1%  look deep, thin data (25 similar plays)
```

**How it's built** ([src/concepts.py](src/concepts.py), [src/train_concepts.py](src/train_concepts.py)):
- Play types are labeled by the **call**, not the result. A sacked play-action pass still counts as
  play-action, so bad outcomes stay with the call that caused them.
- Pass depth is not its own play type. Sacks and scrambles have no depth recorded, so splitting by
  depth would hide the sacks that deep drops cause. Depth advice comes from a separate model on
  thrown balls only.
- A tendency model learns how often teams call each type in each spot. Only calls made at least 3% of
  the time get a rank. The rest are shown as "ideas only", because the model has little data there.
- Trained on 2022–23, tuned on 2024, **tested on 2025**.

**2025 backtest:** Group each 2025 call by how much the model liked it, and compare the result to an
average call in the same spot:

| Model's view of the call | Actual EPA vs. expected |
|---|---|
| Hated it | −0.071 |
| Disliked | −0.046 |
| Neutral | +0.011 |
| Liked | +0.023 |
| Loved it | **+0.084** |

**Findings and caveats:**
- **Play-action is the model's top pick about 64% of the time; coaches call it about 12%.**
  Play-action is efficient, but it works partly *because* it's used sparingly. Defenses would adjust
  if a team called it 60% of the time. Read the ranking as "call play-action more," not "always."
- Motion makes almost no difference once the situation is accounted for, so the sheet usually says "either."
- 3rd-and-long play-action looks promising (+0.06 vs −0.11 for a dropback), but only ~25 similar plays
  back it up. That's worth studying, not trusting.

## The call: a mix, not just the top-rated play ([src/tune_mix.py](src/tune_mix.py))
The first version ranked every play type by predicted value and showed the top one. On real 2025 snaps
that meant a pass **98%** of the time; coaches run about 31%. Two reasons: passing really is worth more
on early downs (analysts agree teams over-run), and the data is biased, because teams call play-action and
screens when they expect them to work, so those plays look better than they would anywhere else.

Now the model recommends a **call mix**: what coaches call in this spot, tilted toward what the outcome
model rates higher, `mix ∝ coaches · exp(β · value)`. β is chosen with **off-policy evaluation** on real
2024 results (self-normalized importance sampling and a doubly robust estimate). It's the strongest tilt
the real outcomes can still vouch for (effective sample size ≥ 93%), then checked on 2025.

| 2025, unseen | Result |
|---|---|
| Mix vs. what coaches called | **+0.017 EPA/play** (reweighted), +0.015 (doubly robust) |
| Late game (win probability, β=1) | +0.053% win chance per play |
| Run share, 1st / 2nd / 3rd down | model 32% / 25% / 13% vs coaches 45% / 32% / 16% |
| Old "always the top play" | only 0.7% effective sample size, so its gains can't be trusted |

**The call itself is the realistic play the mix rates highest, with no randomness.** That's different
from the old "always the top play", which ranked by value alone: it said pass on 98% of snaps and
rested on 0.7% of the data. The mix's top play still runs about 15% of the time (when running is
both common for this offense and rated well), and the coach made the same call on 46% of 2025 plays,
so there's plenty of real data behind it. Backtested on 2025 against what each offense actually called
([src/uncertainty.py](src/uncertainty.py)):

| How the call is picked (Q1–3) | Gain per play | Effective sample |
|---|---|---|
| **Mix's top play (what the app does)** | **+0.046** (95% CI +0.029 to +0.063); doubly robust +0.043 | 35% |
| Random draw from the mix (earlier version) | +0.016 (+0.012 to +0.020) | 94% |
| Highest-rated realistic play, no lean | +0.070 (+0.040 to +0.101), but runs only 4% | 15% |

Late in games (win chance) the top play's gain can't be told apart from zero (−0.07 to +0.14). One
thing a backtest can't show: a fixed call is predictable, and a defense that saw it every week could
adjust. The estimate assumes it doesn't.

## Scouting the defense ([src/train_coverage.py](src/train_coverage.py))
Next Gen Stats coverage charting (2022–25 pass plays: Cover 0/1/2/3/4/6, 2-Man) and FTN pass-rusher counts
(through this season) feed a scouting card next to every call: the coverages this defense is likely to
play in this exact spot, how often it shows one deep safety, and its blitz rate. League models (LightGBM)
are adjusted per defense with shrunk observed-vs-expected ratios, tuned on held-out data.

What held up, tested on 2025:
- Team coverage habits from the prior season help a little (log loss 1.659 → 1.645).
  This season's coverage charting isn't public, so that's the best available.
- Team blitz habits from earlier in the same season help more (0.549 → 0.540).
- Edges that pointed the same way in 2022–24 and 2025: Screen vs blitz (+0.05 / +0.12 EPA); RPO vs blitz (-0.09 / -0.07 EPA); RPO vs man coverage (-0.05 / -0.10 EPA).

What didn't: valuing each pass call against the defense's likely coverages. The model learned that some
coverages are harder to pass against in general, but the call-specific differences were about
0.001 points per play and didn't match 2025 results, and only 2 of 4 pass calls kept the
same edge vs. one-high or two-high safeties. So scouting is shown next to the call, not baked into it.
Route hints (routes thrown to that beat a coverage in both periods) are labeled as weaker evidence,
because the QB picks the target after reading the coverage.

## Team and coach habits ([src/team_tendency.py](src/team_tendency.py), [src/train_team.py](src/train_team.py))

The league models already know each team's strength, its players on the field, its personnel and the
defense's habits, but not **who is calling plays**. So each offense gets its own habits on top: how
often it calls each play type, which routes it targets and how often it goes for it on 4th down, in
situation buckets (1st down, 2nd & long/short, 3rd/4th & short/long, goal to go; field position and
distance for 4th down).

    ratio = (called + K · share) / (expected + K · share)

*called* is how often the offense actually made that call in the bucket, *expected* is how often the
league model expected it to on those same plays, and K plays of "no adjustment" keep a team with few
plays near the league. Newer games count more. Habits are keyed by **head coach + team**, so they
follow a coach to a new team and reset when a team changes coaches. nflverse has head coaches, not
offensive coordinators, so a coordinator change under the same head coach isn't caught.

Tested on games the habits never saw (log loss, lower is better). K and half-life were picked on the
in-season test, because that's how the app uses them: live, with this season's games so far.

| Habit | Settings | Same season (2025 wk 10+) | Next season (2025) |
|---|---|---|---|
| Play-type calls | K=50, half-life 0.5 season | 1.306 → 1.286 | 1.309 → 1.304 |
| Route targets | K=100, half-life 1 season | 1.918 → 1.906 | 1.910 → 1.902 |
| 4th-down choices | K=25, half-life 2 seasons | 0.246 → 0.238 | 0.249 → 0.245 |

Keying by team, by coach, or by both made almost no difference on these tests. The differences are
real: on 1st & 10, Kansas City and Philadelphia call an RPO 22–24% of the time, the Rams 3%.

The call mix now starts from **this offense's** habits instead of the league's, and the off-policy test
compares against what each offense actually called. The gain held (+0.016 EPA/play, the same as
against the league baseline), and the tuned lean didn't change.

## Routes for the pass ([src/train_routes.py](src/train_routes.py))

When the call is a pass, the app suggests which route to feature as the target. The data has a limit:
nflverse charts only the **targeted** receiver's route (the one the QB threw to), not all five routes,
so it can't name a full concept like Mesh or Smash. The charting also changed its labels in 2023
(Flat and Out became Quick out, Deep out and Swing), so routes are grouped into ones that mean the same
thing in every season: slant, hitch/curl, out/flat, dig, crosser, angle, post, corner, go and wheel
([src/routes.py](src/routes.py)).

- **Value:** what a target on each route is worth in this situation vs an average target (EPA, or win
  chance late). Tested on 2025: when the model rated a route higher, it went better by about as much
  (slope 1.09, 95% CI 0.90–1.30, 272 games). Targets it "loved" averaged +0.21 pts vs an
  average target; ones it "hated", −0.11. On 3rd & 7+, short routes (out/flat, slant, crosser) lose
  value and routes past the sticks (dig, post, corner, go) gain it.
- **The mix:** ranking by value alone says "post" almost every snap, because a targeted post is
  thrown when it's open. So, like the play mix, the app starts from how often QBs target each route
  here and leans toward value. It leans as far as off-policy evaluation stays trustworthy (ESS ≥ 0.93
  on 2024): beta 1 for points, 0.5 late. On 2025: **+0.018 EPA per targeted pass** (95% CI
  +0.015 to +0.022) and +0.08% win chance late (+0.03 to +0.13).
- **The primary route on the call:** every pass call names one route. Among realistic routes that
  beat an average target here, it's the one this offense targets most, leaning gently toward value
  ([src/backtest_route_pick.py](src/backtest_route_pick.py)). On 2025 that beat what QBs actually
  targeted by **+0.11 EPA per targeted pass** (95% CI +0.04 to +0.18). It picks Go 45%, Dig 29%,
  Post 7% and Hitch/curl 5% of the time, e.g. a dig on 3rd & 10 and a slant or hitch on 3rd & 3.
  Two rules that failed: the route QBs target most (out/flat, even on 3rd & 10) did worse than
  QBs (−0.12), and the highest-value route alone (post/go) rests on 7% of the data. The +0.11
  rests on about 11% effective sample, much thinner than the play-call result.
- **Caveat:** "when this route was the target" isn't the same as "design the play around it". The QB
  threw there because it was open. Read it as a lean, the same way the coverage route hints are.

## Late game: win probability
Expected points ignore the clock. Up 4 with two minutes left, an incomplete pass stops the clock,
and that matters more than points. So the call sheet also predicts **win probability added**
(WPA: the change in chance of winning) for every play type, and ranks by it from the 4th quarter
on. You can switch the ranking either way.

- **Example:** 3rd & 2, up 4, 2:10 left, opponent out of timeouts. Ranked by points, runs look
  slightly negative. Ranked by win probability, inside run is #1 (+0.87% win chance) and a dropback
  pass is last (−0.35%).
- **Realistic starting win probability:** the dashboard fills in the current win chance for any
  situation from a model trained on game state ([src/train_wp.py](src/train_wp.py), average error of
  1.5 percentage points on 2024–25). An earlier rough formula put a 14-point lead with 4 minutes left at
  78%; the real figure is over 99%.
- **Decided games are flagged.** Above 97% or below 3% win chance, the sheet says no call matters much.
- **Honest test result:** late-game outcomes are very noisy. On 9,509 4th-quarter/OT plays in 2025,
  neither ranking showed skill clearly above chance (rank correlation with actual win-probability
  change: 0.008 ranking by win probability, 0.006 ranking by points; resampling whole games puts both
  within noise). An earlier version of the model scored 0.022 vs 0.013, also within noise. Win
  probability is used late because it's the right goal and it accounts for the clock, not because one
  season proves it ranks better. Proving that would take more seasons of data.

## Recency: newer seasons count more

The game changes: teams went for it on 13% of 4th downs in 2016 and 24% in 2025. So the models
the app uses are refit on every season through 2025, with newer seasons weighted more. A season
k years old counts 0.5^(k / half-life) ([src/recency.py](src/recency.py)). Every backtest above still
uses held-out copies that never saw 2025 (`models_concepts_eval.pkl`).

Each half-life was tested on held-out 2025 data ([src/tune_recency.py](src/tune_recency.py),
`report_recency.csv`):

| Model | Equal weights | Best half-life | Used |
|---|---|---|---|
| What 4th-down call teams make | log loss 0.2493 | 0.2407 at 2 seasons | **2 seasons** |
| 4th-down conversion chance | 0.6112 | worse with any weighting | equal weights |
| Play value (EPA), win value, play mix | — | within ±0.0005 of equal weights | 3 seasons (mild; a wash) |

Being honest about it: for the play models, weighting the seasons didn't matter. What helped was
training on newer seasons at all. Adding 2024 improved the play-mix prediction (log loss 1.309 →
1.305), and before this change the app's play models had only seen 2022–23.

## Late game: clock management ([src/clock.py](src/clock.py))
The play-type models never saw a kneel-down (it isn't a play type), and late in a game the call mix
could favor "pass" while protecting a lead. So clock rules come first. Each one was checked
against every 2016–25 regular-season play in the 2nd and 4th quarters ([src/validate_clock.py](src/validate_clock.py)):

| Rule | When | Check on 2016–25 |
|---|---|---|
| **Kneel down** | Leading late and kneels run out the clock, counting the defense's timeouts and the two-minute warning; tied or down 1–2 inside the 25 when kneels run the clock to the final seconds, then a timeout and the winning kick (how PIT beat HOU 13–10 this month); or 20 seconds or less before the half at your own 30 or deeper | When the rule says kneel, coaches knelt **81%** of the time |
| **Last play: kick or throw to the end zone** | 7 seconds or less on 1st–3rd down: a field goal now if it ties or wins (or before the half), else a throw into the end zone, else kneel | Coaches kicked **85%** of the time the rule says kick, and threw **92%** of the time it says throw |
| **Run the clock** | Leading in the last 5:00 | Runs added more win chance than passes on every down (+0.0015 vs -0.0028 on 3rd down). Coaches ran 77%. |
| **Two-minute drill** | Trailing in the last 2:00 (or no timeouts in the last 4:00, or down 9+ in the last 5:00), or before the half | The mix's top play, nearly always a pass. Runs aren't ruled out, because they didn't do worse than passes here (+0.0021 vs -0.0013 WPA), likely against soft defenses. |

**Overtime** is its own period: 10 minutes, 2 timeouts a team, a two-minute warning, and a tie if
time runs out (the clock rules above all apply). On 4th down when trailing in overtime, punting is off the
table, since it ends the game, and so is a field goal that doesn't tie. In 2016–25, coaches punted 0 of 34
times in that spot. Replaying BAL @ HOU (week 12), the model calls the 57-yard overtime field goal Houston
made to win.

Deep-throw advice is also turned off inside your own 5: the depth model learns from thrown balls only, so it
can't see the safety risk of a long drop from your own end zone.

**Tested and dropped:** kneeling when tied at the end of regulation (coaches did it 28% of the time), and
running the clock down before a tying or winning field goal (passes did better in 468 plays). Runs vs
passes here are what coaches chose, so the same selection-bias caveat applies.

## Players on the field and referee crews
**Players** ([src/players.py](src/players.py)). Every play lists the 22 players on the field. Each
skill player gets a rating from games *before* that play, pulled toward the league average when
the sample is small:
- QB: expected points per dropback; RB: per carry; receivers: per target (top 3 on the field)
- Offensive line and defense: individual linemen and defenders don't have usable stats, so the model
  counts how many *regulars* (60%+ of recent snaps) are on the field versus backups.

The ratings pass the eye test (2025 top QBs going in: Lamar Jackson, Jared Goff, Josh Allen), and
QB rating is the model's #6 most-used input. Same data, same split, with vs. without players and crew:
prediction correlation **0.087 → 0.091**. On the 2025 backtest, the "model loved it" group now beats
expectations by **+0.084** EPA/play. Example: Baltimore, 3rd & 6 at midfield. With Lamar Jackson a
dropback is worth +0.12; with Cooper Rush it's +0.03, tied with an inside run.

**Bias fix found along the way:** penalty plays are marked "no play" in the data, and the first
version dropped them. That threw away **every pass interference call**, which undervalued passing. They're
now included (about 15,000 plays), labeled by the call that drew them, with run direction read from the
play text when the data doesn't record it.

**Referee crews: can you call plays to draw flags?** I tested whether crews are *consistent*
by splitting each crew's games in half and correlating the halves:

| Call | Split-half correlation | Verdict |
|---|---|---|
| Offensive holding | 0.56 | Consistent by crew |
| Roughing the passer | 0.44 | Consistent |
| Defensive holding | 0.20–0.40 | Somewhat consistent |
| Pass interference | ≈ 0.00 | **Noise.** No crew tendency, including for the deep officials who make most of these calls |

A flag model ([src/train_concepts.py](src/train_concepts.py)) predicts each play type's chance of
drawing a defensive flag. Passing draws about **3–4×** more than running (3.7% vs ~1%). But going from a
strict crew to a flag-happy one only moves a pass from **3.3% to 3.7%**, about one extra flag per 250
passes (≈0.006 EPA/play). Adding the crew to the flag model barely helped (AUC 0.669 → 0.672).
**Conclusion: call passes to draw flags no matter who's officiating. Planning around a specific crew
isn't supported by the data.**

## Call + kill (audibles)
Coaches often call two plays in the huddle, and the QB "kills" to the second one at the line based on
the defense's look. The classic read is the **box count** (defenders near the line): light box → run,
stacked box → throw. [src/playbook.py](src/playbook.py) `kill_pairs` recommends these pairs:

1. A box model ([src/train_box.py](src/train_box.py)) predicts which looks the defense is likely to
   show in this situation (5 or fewer / 6 / 7 / 8+), beating the overall average mix on 2025 (log loss
   1.01 vs 1.16).
2. Every realistic run/pass pair is scored assuming the QB checks to whichever is better against the
   look he sees. The output is the call, the kill, which looks trigger it and how often, and the
   gain over making one call.
3. **"If you want a run"**: when a coach wants a run anyway (clock, balance, setting up play-action),
   it says which looks to check out of the run, and how much that saves.

```
2 & 3 at opp 40, 12 personnel
  Likely box looks: 5 or fewer: 7%, 6: 35%, 7: 40%, 8+: 19%
  1. Call Play-action pass, KILL to Inside run if box shows 5 or fewer (7% of the time)
  If you want a run: call Inside run, KILL to Play-action pass if box shows 6 / 7 / 8+ (93% of the time).
     Saves +0.096 pts vs running it straight.
```

**What held up and what didn't:**
- The raw data shows the classic pattern (1st & 2nd down, 2022–25): inside runs go from +0.002
  against a light box to −0.071 against 8+, while play-action improves to +0.127.
- But much of that is about *when* stacked boxes happen (short yardage, goal line). Box adjustments for
  individual play types measured on 2024 **did not carry over to 2025** (cell correlation 0.25,
  predictions slightly worse), so they aren't used.
- The **run vs pass** box effect does hold up. The separate run and pass models (10 seasons) predicted
  the 2024–25 pass-minus-run edge by box almost exactly: +0.07 / +0.11 / +0.15 / +0.22 vs actual
  +0.08 / +0.10 / +0.15 / +0.18. So every kill pairs a run with a pass.
- Because the model strongly prefers play-action, kills often add little, and many situations say "no
  kill needed." Play-action partly works *because* teams run, which a play-by-play model can't
  see. That's why the "if you want a run" option exists.

## 4th down: go, punt or kick ([src/train_fourth.py](src/train_fourth.py))
On 4th down the sheet first decides **go for it / punt / field goal**, then still shows the go-for-it
play and its kill, so the offense is ready either way.

All three options are valued the same way, from game state, using expected-points and win-probability
models trained on every play (the same structure published 4th-down models use):
- **Go:** conversion chance × (1st down at the new spot) + fail chance × (opponent's ball here). The
  conversion chance comes from every 3rd *and* 4th down, since teams always go on 3rd down. That
  avoids the bias of only seeing the 4th-down tries teams chose. It's calibrated on 2024–25 4th downs:
  4th & 1 predicted 69% vs 66% actual; 8+ to go 26% vs 26%.
- **Punt:** opponent's ball at the average spot after a punt from here (measured from real punts).
- **Field goal:** make chance × (+3, opponent's ball after the kickoff) + miss chance × (opponent's ball
  at the kick spot). The make model is logistic in distance, wind and dome, and lets long-range accuracy
  improve each season. On 2024–25 kicks: 40–49 yds 82% predicted vs 80% actual; 55–59 yds 63% vs 67%.
  Kicks over 60 yards aren't offered by default.
- Late in games it compares options by win probability. Decisions within 0.1 points (1% win chance)
  are labeled **close call**.

**What I fixed along the way:** the first version valued each option from the real 4th-down plays in
that spot. It said "go on 4th & 6 from your own 30," because the few tries there are mostly fake punts
and desperation plays. A curved distance term also briefly allowed a 98-yard field goal. Valuing outcomes
from game state fixed both.

**Results on 2024–25 4th downs:** the model would go for it 44% of the time vs coaches' 23%, punt 35% vs
52%, and kick 21% vs 26%. It agrees with the coach 67% of the time. That matches the long-standing
analytics finding that teams are too conservative on 4th down. One known disagreement: 4th & 4 from your
own 20 comes out as a close call (go by 0.06 points), where published models lean punt.

## Up to date with the current season
The dashboard uses the live 2026 season (play-by-play through week 13, games through Dec 7), not just
the training years:
- **Rosters:** each player's latest team and status, so trades, signings and cuts are reflected.
  Teams on bye still show their roster.
- **Default lineups:** this week's depth-chart starters (QB1, RB1, starting WRs + TE1), skipping
  anyone on injured reserve or listed Out/Doubtful. For example, with Jalen Hurts on IR the Eagles
  default to Joe Milton III. Injured players stay in the pickers, tagged with their status
  ("Injured reserve", "Out", "Limited in practice").
- **Player ratings, team strength and referee crews** include 2026 games. Team strength is each
  team's last 10 games, through its latest game.

The models themselves are still trained and tested on 2016–2025. nflverse hasn't published 2026
"who was on the field" data yet (personnel, box count, players per snap), and the models need it.
To refresh everything, run `src/download.py`, `src/features.py`, `src/concepts.py`, `src/train_team.py`
(team habits from this season's games) and `src/make_app_data.py`.

## Dashboard
A Streamlit app ([app.py](app.py)) with two pages picked at the top. It works on phones too.

**Test** ([views/call_sheet.py](views/call_sheet.py)): set any situation in the sidebar. You get a
TV-style scorebug and field strip, the 4th-down decision (on 4th down), the top call with its supporting
numbers, call + kill pairs against likely box looks, and every play type ranked. Sub-tabs show the 2025
backtest and the method.

**Live** ([views/live.py](views/live.py), the front page, no sidebar): calls the play automatically, before every snap.

*ESPN live feed (default).* Pick a game and the page checks ESPN's public scoreboard feed every few
seconds ([src/espn.py](src/espn.py)). It gets the exact down, distance, yard line, possession, score,
quarter, clock and timeouts, so there's nothing to set up. **Replay a finished game** steps through every
snap of a recent game with a slider and shows the call next to what the team actually did. The feed is
free but unofficial (ESPN can change it), so screen share stays as a backup.

*Screen share (backup):* reads the scorebug off the broadcast.
1. **Share screen.** Pick the window or tab showing the game (the browser's own screen-share prompt).
   **Use sample broadcast** loads a demo frame if no game is on.
2. **Drag a box around the scorebug.** It snaps to the scorebug's top and bottom edges, so a rough box
   is fine. The box is remembered next time.
3. **Start auto-read.** Every 1–5 seconds it reads the scorebug and the call on the right updates.

How the reading works ([capture.py](capture.py)): everything runs in the browser. The scorebug crop is
cleaned up so every panel becomes black text on white. Each column's background comes from the panel
color above and below the text, which handles white-on-team-color and dark-on-gold text alike. Then
[Tesseract.js](https://github.com/naptha/tesseract.js) reads it, twice at different contrast settings.
Only the text goes to Python, where [src/scorebug.py](src/scorebug.py) parses down, distance, ball spot,
quarter, clock, score and possession, fixes common OCR slips ("ath" → 4th), and keeps the more complete
reading. On the sample broadcast it reads every field correctly. Most real scorebugs show possession
with an icon, so **Settings → Team with the ball** lets you set it. If the scorebug doesn't show the
ball spot, a **Yard line** box appears above the call so you can set it each play. You can also type a scorebug instead.

```bash
.venv/bin/pip install streamlit altair
.venv/bin/streamlit run app.py
```

## Appendix: the first model (run vs pass)
The project started as a run-or-pass model trained on 328,000 plays (2016–2025). It's still used for
the box-look kills and the league pass rate.

### How it works
1. **Data** ([src/download.py](src/download.py)): play-by-play, on-field personnel, and officiating
   crews from [nflverse](https://github.com/nflverse).
2. **Features** ([src/features.py](src/features.py)): only what a coach knows *before the snap*:
   down, distance, field position, score, clock, win probability, timeouts, personnel, defenders in
   the box, home/away, weather, the betting spread, each team's recent run/pass efficiency (previous
   10 games only), and the head referee's recent flags-per-game (previous 16 games only).
3. **Models** ([src/train.py](src/train.py)): one LightGBM model learns what runs produce in each
   situation, another learns what passes produce. A third learns how often teams actually pass
   there. Results are measured in EPA (expected points added).
4. **Recommendation** ([src/recommend.py](src/recommend.py)): run the same situation through both
   models and compare, with a note on how much history backs up the answer.

### Testing it honestly
*(Numbers below are from the current model, which includes players, crews and penalty plays.)*
- **Split by time:** trained on 2016–2022, tuned on 2023, tested on 2024–2025.
- **Beats a baseline:** lower prediction error than "always guess the average" for both runs and passes.
- **Backtest:** in 2024–25 situations where both calls were realistic (teams pass 15–85% of the time):

| | EPA / play |
|---|---|
| When the coach's call matched the model | **+0.080** |
| When it didn't | −0.042 |
| Every pass (the "just always pass" baseline) | +0.071 |
| Every run | −0.030 |

- **Does a stronger lean mean a better result?** Yes. Where the model strongly preferred running,
  runs really did beat passes (+0.019 vs −0.020). Where it strongly preferred passing, passes won by
  a wide margin (+0.118 vs −0.059).

### Findings
- This first model called **pass 88%** of the time in realistic situations, versus coaches' **50%**. That
  pointed at the selection-bias problem the call mix (above) was built to handle.
- It still knows when to run: 3rd/4th-and-short and goal-line plays are strong run calls.

### Limitations it led to
- **Selection bias:** the model only learns from calls coaches chose. Teams that pass in "run
  situations" may do it because they spotted something. Team strength features help but don't remove it.
- **EPA ignores the clock** in this run-vs-pass model. *Addressed in the call sheet below, which
  ranks by win probability late in games.*
- **Run vs pass only.** *Addressed: the call sheet below ranks eight play types.*
- **Referee effect is small.** The ref feature is in the model but adds little, which is a finding in itself.

## Run it
```bash
python3 -m venv .venv && .venv/bin/pip install nflreadpy pandas pyarrow lightgbm scikit-learn
.venv/bin/python src/download.py                      # through the current season + this week's rosters
PYTHONPATH=src .venv/bin/python src/players.py
PYTHONPATH=src .venv/bin/python src/features.py
PYTHONPATH=src .venv/bin/python src/train.py
PYTHONPATH=src .venv/bin/python src/train_wp.py        # win probability + expected points
PYTHONPATH=src .venv/bin/python src/recommend.py --down 3 --togo 2 --yardline 40 --offense KC --defense BAL

# Play-type call sheet
PYTHONPATH=src .venv/bin/python src/concepts.py
PYTHONPATH=src .venv/bin/python src/train_concepts.py
PYTHONPATH=src .venv/bin/python src/train_box.py       # box looks (kill calls)
PYTHONPATH=src .venv/bin/python src/train_fourth.py    # 4th down
PYTHONPATH=src .venv/bin/python src/tune_mix.py         # call mix (off-policy evaluation)
PYTHONPATH=src .venv/bin/python src/train_routes.py     # routes for the pass
PYTHONPATH=src .venv/bin/python src/train_team.py       # team / coach habits (run before tune_mix)
PYTHONPATH=src .venv/bin/python src/train_coverage.py    # defense scouting
PYTHONPATH=src .venv/bin/python src/tune_recency.py     # does weighting newer seasons help? (~30 min)
PYTHONPATH=src .venv/bin/python src/uncertainty.py      # confidence intervals + calibration
PYTHONPATH=src .venv/bin/python src/validate_clock.py   # late-game clock rules vs 2016-25 games
PYTHONPATH=src .venv/bin/python src/make_app_data.py   # slim data the dashboard reads
PYTHONPATH=src .venv/bin/python src/playbook.py --down 3 --togo 10 --yardline 55
```
