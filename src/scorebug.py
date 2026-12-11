"""Read a TV scorebug into a game situation.

Today the input is text (typed, or pasted from anywhere). Screen reading will plug in later by
turning a screenshot of the broadcast scorebug into the same text (OCR), then calling parse().

    parse("KC 17  BUF 21  4th & 2  BUF 38  Q4 3:00  ball: KC")
    -> {'offense': 'KC', 'defense': 'BUF', 'score_diff': -4, 'down': 4, 'togo': 2,
        'yardline_100': 38, 'qtr': 4, 'clock': '3:00', ...}
"""
import re

TEAMS = {"ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU",
         "IND", "JAX", "KC", "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI",
         "PIT", "SEA", "SF", "TB", "TEN", "WAS"}
ALIASES = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "GNB": "GB", "KAN": "KC", "NWE": "NE",
           "NOR": "NO", "SFO": "SF", "TAM": "TB", "LVR": "LV", "OAK": "LV", "SD": "LAC", "STL": "LA"}
ORD = {"1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
TEAM = r"([A-Za-z]{2,3})"


def _team(t):
    t = (t or "").upper()
    t = ALIASES.get(t, t)
    return t if t in TEAMS else None


def parse(text: str) -> dict:
    """Pull down, distance, ball spot, quarter, clock, score and possession out of scorebug text.
    Returns the fields it found plus `missing` (what it couldn't read)."""
    s = " " + text.replace("–", "-").replace("—", "-").replace(" ", " ") + " "
    # Common OCR slips on scorebugs: "ath"/"Ath" for 4th, "lst"/"Ist" for 1st, "3ra" for 3rd
    s = re.sub(r"\b[aA4][tT][hH]\b", "4th", s)
    s = re.sub(r"\b[lI1][sS][tT]\b", "1st", s)
    s = re.sub(r"\b3r[ad]\b", "3rd", s)
    s = re.sub(r"\b2n[dl]\b", "2nd", s)
    s = re.sub(r"[_+*~=|\\]", " ", s)   # stray OCR marks ("KC_ +17")
    out, missing = {}, []

    # Down & distance: "3rd & 7", "4th and goal", "1ST & 10". OCR often turns the small "&" into
    # 2/8/s/a/e ("1sT 2 GOAL"), so accept those too, but only when spaced out or before "goal".
    m = (re.search(r"\b(1st|2nd|3rd|4th)\s*(?:&|and)\s*(goal|gl|inches|\d{1,2})\b", s, re.I)
         or re.search(r"\b(1st|2nd|3rd|4th)\s*[28sSaAeE]?\s*(goal|gl)\b", s, re.I)
         or re.search(r"\b(1st|2nd|3rd|4th)\s+[28sSaAeE]\s+(\d{1,2})\b", s, re.I))
    if m:
        out["down"] = ORD[m.group(1).lower()]
        d = m.group(2).lower()
        out["togo"] = "goal" if d in ("goal", "gl") else 1 if d == "inches" else int(d)
        s = s[:m.start()] + " " + s[m.end():]
    else:
        missing.append("down & distance")

    # Quarter "Q4" / "4th qtr" / "4th 1:12" / "OT", then the clock "3:00"
    m = (re.search(r"\b(?:Q|qtr\.?\s*)([1-4])\b", s, re.I)
         or re.search(r"\b([1-4])(?:st|nd|rd|th)\s*(?:qtr|quarter|q)\b", s, re.I)
         or re.search(r"\b([1-4])(?:st|nd|rd|th)\b(?=\s*\d{1,2}:\d{2})", s, re.I)
         or re.search(r"(?<=\d:\d\d)\s*([1-4])(?:st|nd|rd|th)\b", s, re.I)    # "11:14 2ND"
         or re.search(r"\b([1-4])(?:st|nd|rd|th)\b", s, re.I))   # any ordinal left over is the quarter
    if m:
        out["qtr"] = int(m.group(1))
        s = s[:m.start()] + " " + s[m.end():]
    elif re.search(r"\bOT\b", s):
        out["qtr"] = 4
        s = re.sub(r"\bOT\b", " ", s)
    else:
        missing.append("quarter")
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", s)
    if m and int(m.group(1)) <= 15 and int(m.group(2)) < 60:
        out["clock"] = f"{int(m.group(1))}:{m.group(2)}"
        s = s[:m.start()] + " " + s[m.end():]
    else:
        missing.append("clock")

    # Possession: "ball: KC", "KC ball", "poss KC", "▶KC", "KC◀", "•KC"
    m = (re.search(r"(?:ball|poss(?:ession)?)\s*[:\-]?\s*" + TEAM + r"\b", s, re.I)
         or re.search(r"\b" + TEAM + r"\s+ball\b", s, re.I))
    if m:
        poss = _team(m.group(1))
        s = s[:m.start()] + " " + s[m.end():]
    else:   # arrow / dot markers sit next to the score, so keep the text and drop only the marker
        m = re.search(r"[▶►•]\s*" + TEAM + r"\b", s) or re.search(r"\b" + TEAM + r"\s*[◀◄]", s)
        poss = _team(m.group(1)) if m else None
        s = re.sub(r"[▶►•◀◄]", " ", s)

    # Ball spot: "at the BUF 38", "on own 35", "opp 20", "midfield" / "50"
    spot = None
    cands = []
    for mm in re.finditer(r"\b(own|opp)\s+(\d{1,2})\b", s, re.I):
        cands.append((mm, mm.group(1).lower(), int(mm.group(2))))
    if not cands:
        # A TEAM NN pair preceded by "at"/"on", else the last TEAM NN pair when there are three
        for mm in re.finditer(r"\b(?:at|on)\s+(?:the\s+)?" + TEAM + r"\s+(\d{1,2})\b", s, re.I):
            if _team(mm.group(1)):
                cands.append((mm, _team(mm.group(1)), int(mm.group(2))))
    if not cands and re.search(r"\bmidfield\b|\bat\s+(?:the\s+)?50\b", s, re.I):
        spot = ("mid", 50)
        s = re.sub(r"\bmidfield\b|\bat\s+(?:the\s+)?50\b", " ", s, flags=re.I)
    pairs = [(mm, _team(mm.group(1)), int(mm.group(2)))
             for mm in re.finditer(r"\b" + TEAM + r"[^A-Za-z0-9]{0,3}(\d{1,2})\b", s) if _team(mm.group(1))]
    if not cands and spot is None and len(pairs) >= 3:
        cands.append(pairs[-1])
    if cands:
        mm, side, yd = cands[0]
        spot = (side, yd)
        s = s[:mm.start()] + " " + s[mm.end():]
        pairs = [(p, t, v) for p, t, v in
                 ((mm2, _team(mm2.group(1)), int(mm2.group(2)))
                  for mm2 in re.finditer(r"\b" + TEAM + r"[^A-Za-z0-9]{0,3}(\d{1,2})\b", s)) if t]

    # Score: the first two TEAM NN pairs with different teams ("KC 17 BUF 21" or "KC 17-21 BUF")
    score = {}
    for _, t, v in pairs:
        if t not in score:
            score[t] = v
        if len(score) == 2:
            break
    if len(score) < 2:
        m2 = re.search(r"\b" + TEAM + r"\s+(\d{1,2})\s*-\s*(\d{1,2})\s+" + TEAM + r"\b", s)
        if m2 and _team(m2.group(1)) and _team(m2.group(4)):
            score = {_team(m2.group(1)): int(m2.group(2)), _team(m2.group(4)): int(m2.group(3))}
    teams = list(score)
    if len(teams) == 2:
        if poss not in teams:
            if poss is None and spot and spot[0] in teams:
                poss = None   # can't tell from the spot alone
            missing.append("which team has the ball")
            poss = teams[0] if poss is None else poss
        other = teams[1] if poss == teams[0] else teams[0]
        out.update(offense=poss, defense=other, score_diff=score[poss] - score[other], scores=score)
    else:
        missing.append("score")
        if poss:
            out["offense"] = poss

    if spot is None:
        missing.append("ball spot")
    else:
        side, yd = spot
        if side == "mid" or yd == 50:
            out["yardline_100"] = 50
        elif side == "own" or side == out.get("offense"):
            out["yardline_100"] = 100 - yd
        else:   # "opp" or the defense's side
            out["yardline_100"] = yd
    if out.get("togo") == "goal":
        out["goal_to_go"] = True
        out["togo"] = out.get("yardline_100", 10)
    if "togo" in out and "yardline_100" in out:
        out["togo"] = max(1, min(out["togo"], out["yardline_100"]))
    out["missing"] = missing
    return out


def parse_best(text: str) -> dict:
    """OCR sends several readings of the same scorebug separated by "§"; keep the most complete.
    Down & distance and ball spot matter most, so missing either costs extra."""
    weight = {"down & distance": 10, "ball spot": 5}
    reads = [parse(t) for t in text.split("§") if t.strip()] or [parse(text)]
    return min(reads, key=lambda g: sum(weight.get(m, 1) for m in g["missing"]))


if __name__ == "__main__":
    for t in ["KC 17  BUF 21  4th & 2  BUF 38  Q4 3:00  ball: KC",
              "▶PHI 10 DAL 7 | 2nd Qtr 8:41 | 3rd & 7 at the PHI 28",
              "SF 24-20 SEA · 1st & Goal at the SEA 6 · 4th 1:12 · SF ball",
              "3rd and 4, own 35, Q1 12:30",
              "DET 3 GB 0 2nd & 10 midfield Q1 9:15 DET ball",
              "| : ' 1sT 2 GOAL :32\nPe 3 11:14 f= -\n«iY. 2ND IB 20%, >"]:
        print(t, "\n  ->", parse(t))
