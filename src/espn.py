"""Live game situation from ESPN's public scoreboard feed (no screen capture needed).

ESPN's site API is free and unauthenticated, but unofficial: it can change without notice, so the
Live page keeps screen share as a backup. We only read it every few seconds.

    games()            -> this week's games with status, score, clock
    live(event_id)     -> the situation right now (down, distance, spot, possession, score, timeouts)
    replay(event_id)   -> every snap of a game, for replaying finished games
"""
import json
import re
import urllib.request

from scorebug import _team

BASE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"


def _get(path):
    req = urllib.request.Request(f"{BASE}/{path}", headers={"User-Agent": "nfl-playcaller"})
    with urllib.request.urlopen(req, timeout=8) as r:
        return json.load(r)


def _teams(comp):
    """{espn team id: (abbr, score, timeouts key, home/away)} for one competition."""
    out = {}
    for c in comp["competitors"]:
        out[c["team"]["id"]] = dict(abbr=_team(c["team"]["abbreviation"]) or c["team"]["abbreviation"],
                                    score=int(c.get("score") or 0), side=c["homeAway"])
    return out


def games(query="scoreboard"):
    """This week's games, live ones first."""
    d = _get(query)
    out = []
    for e in d.get("events", []):
        comp = e["competitions"][0]
        st = comp["status"]
        t = _teams(comp)
        away = next(v for v in t.values() if v["side"] == "away")
        home = next(v for v in t.values() if v["side"] == "home")
        state = st["type"]["state"]          # pre / in / post
        if state == "in":
            q = st.get("period", 1)
            when = f'{"OT" if q > 4 else f"Q{q}"} {st.get("displayClock", "")}'
        elif state == "post":
            when = "Final"
        else:
            when = st["type"].get("shortDetail", "Scheduled")
        out.append(dict(id=e["id"], state=state, away=away["abbr"], home=home["abbr"],
                        label=f'{away["abbr"]} {away["score"]} @ {home["abbr"]} {home["score"]} · {when}'
                        if state != "pre" else f'{away["abbr"]} @ {home["abbr"]} · {when}'))
    order = {"in": 0, "pre": 1, "post": 2}
    return sorted(out, key=lambda g: order.get(g["state"], 3))


def finished():
    """Finished games from this week and last week, newest first, for Replay."""
    d = _get("scoreboard")
    wk, yr, typ = d["week"]["number"], d["season"]["year"], d["season"]["type"]
    done = []
    if wk > 1:
        done += [g for g in games(f"scoreboard?dates={yr}&seasontype={typ}&week={wk - 1}") if g["state"] == "post"]
    done += [g for g in games() if g["state"] == "post"]
    return done[::-1]


def _spot(s, offense):
    """Yards to the end zone from an ESPN situation/play-start block."""
    if s.get("yardsToEndzone") is not None:
        return int(s["yardsToEndzone"])
    m = re.match(r"\s*([A-Za-z]{2,3})\s+(\d{1,2})", s.get("possessionText") or "")
    if m:
        side, yd = _team(m.group(1)), int(m.group(2))
        return yd if yd == 50 else (100 - yd if side == offense else yd)
    return None


def _situation(s, poss_id, t, qtr, clock):
    """Turn an ESPN situation/play-start block into the dict the Live page uses."""
    if not poss_id or poss_id not in t or not s.get("down") or s.get("down", 0) < 1:
        return None
    off = t[poss_id]
    deff = next(v for k, v in t.items() if k != poss_id)
    yl = _spot(s, off["abbr"])
    if yl is None:
        return None
    togo = int(s.get("distance") or 10)
    return dict(down=int(s["down"]), togo=max(1, min(togo, yl)), yardline_100=yl, qtr=min(int(qtr or 1), 4),
                clock=clock or "15:00", offense=off["abbr"], defense=deff["abbr"],
                score_diff=off["score"] - deff["score"], scores={off["abbr"]: off["score"], deff["abbr"]: deff["score"]},
                text=s.get("downDistanceText") or s.get("shortDownDistanceText") or "")


def live(event_id):
    """The situation before the next snap, or a status message when there's no snap to call."""
    sb = _get("scoreboard")
    e = next((e for e in sb.get("events", []) if e["id"] == str(event_id)), None)
    if e is None:
        return dict(status="Game not found on this week's scoreboard.")
    comp = e["competitions"][0]
    st = comp["status"]
    state = st["type"]["state"]
    if state == "pre":
        return dict(status=f'Not started yet: {st["type"].get("shortDetail", "")}.')
    if state == "post":
        return dict(status="This game is over. Use Replay to step through it.")
    t = _teams(comp)
    s = comp.get("situation") or {}
    g = _situation(s, (s.get("possession") or ""), t, st.get("period"), st.get("displayClock"))
    if g is None:
        return dict(status=f'{st["type"].get("shortDetail", "Live")}: no snap to call right now '
                           f'(kickoff, extra point, timeout or break).',
                    last_play=(s.get("lastPlay") or {}).get("text"))
    home_id = next(k for k, v in t.items() if v["side"] == "home")
    home_to, away_to = s.get("homeTimeouts"), s.get("awayTimeouts")
    if home_to is not None and away_to is not None:
        mine, theirs = (home_to, away_to) if s.get("possession") == home_id else (away_to, home_to)
        g.update(timeouts=int(mine), opp_timeouts=int(theirs))
    g["last_play"] = (s.get("lastPlay") or {}).get("text")
    g["status"] = None
    return g


def _referee(summary):
    """The game's referee (the crew is filed under the referee's name), or None before kickoff."""
    offs = (summary.get("gameInfo") or {}).get("officials") or []
    return next((o.get("displayName") for o in offs
                 if (o.get("position") or {}).get("displayName") == "Referee"), None)


def referee(event_id):
    return _referee(_get(f"summary?event={event_id}"))


def replay(event_id):
    """Every scrimmage snap of a game, in order, each as a situation (for finished games)."""
    d = _get(f"summary?event={event_id}")
    comp = d["header"]["competitions"][0]
    ref = _referee(d)
    t = {c["team"]["id"]: dict(abbr=_team(c["team"]["abbreviation"]) or c["team"]["abbreviation"],
                               side=c["homeAway"]) for c in comp["competitors"]}
    snaps = []
    # Timeouts left: ESPN logs "Timeout #2 by HST at 01:52." (league codes, e.g. HST = HOU). Each team
    # gets 3 per half and 2 in overtime.
    code = {"HST": "HOU", "BLT": "BAL", "CLV": "CLE", "ARZ": "ARI", "SL": "LA", "SD": "LAC", "OAK": "LV"}
    abbr_key = {v["abbr"]: k for k, v in t.items()}
    used, period = {k: 0 for k in t}, 1
    for dr in (d.get("drives") or {}).get("previous", []):
        for p in dr.get("plays", []):
            s = p.get("start") or {}
            poss = (s.get("team") or {}).get("id")
            kind = (p.get("type") or {}).get("text", "")
            per = (p.get("period") or {}).get("number") or period
            if per != period and per in (3, 5):
                used = {k: 0 for k in t}
            period = per
            m = re.search(r"Timeout #(\d) by ([A-Z]+)", p.get("text", ""))
            if m:
                k = abbr_key.get(_team(code.get(m.group(2), m.group(2))) or code.get(m.group(2), m.group(2)))
                if k:
                    used[k] = int(m.group(1))
                continue
            if (not poss or not s.get("down") or not s.get("yardsToEndzone", 1)
                    or any(k in kind for k in ("Timeout", "End", "Kickoff", "Two-minute", "Two minute"))):
                continue
            away, home = p.get("awayScore", 0), p.get("homeScore", 0)
            # Score before this snap: the previous play's score (scores on a play update after it)
            prev = snaps[-1]["_score"] if snaps else (0, 0)
            sc = {v["abbr"]: (prev[0] if v["side"] == "away" else prev[1]) for v in t.values()}
            tt = {k: dict(v, score=sc[v["abbr"]]) for k, v in t.items()}
            g = _situation(s, poss, tt, (p.get("period") or {}).get("number"),
                           (p.get("clock") or {}).get("displayValue"))
            if g:
                cap = 2 if period >= 5 else 3
                opp = next(k for k in t if k != poss)
                g.update(timeouts=max(cap - used[poss], 0), opp_timeouts=max(cap - used[opp], 0))
                g["play"] = p.get("text", "")
                g["referee"] = ref
                g["_score"] = (away, home)
                snaps.append(g)
            elif snaps:
                snaps[-1]["_score"] = (away, home)
    return snaps


if __name__ == "__main__":
    for g in games()[:5]:
        print(g)
