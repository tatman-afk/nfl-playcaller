"""Clock management late in halves: when the clock matters more than the play's value.

The play-type models learn from coaches' calls, and they never saw a kneel-down (kneels aren't a
play type). And the call is normally drawn at random from the call mix, which late in a game could
come up "pass" while protecting a lead. These rules come first. Each was checked against every
2016-25 regular-season play in the 2nd and 4th quarters (src/validate_clock.py, report_clock.json):

  kneel   Leading late and kneel-downs can run out the clock (coaches knelt 97.7% of the time there).
          Also the end of the half: 20 seconds or less, at your own 30 or deeper (coaches knelt 60%).
  clock   Leading in the last 5:00: run. Runs added more win chance than passes there on every down,
          even 3rd down, because an incompletion stops the clock. Coaches ran 77%.
  hurry   Trailing in the last 2:00 (or with no timeouts in the last 4:00, or by 9+ in the last 5:00),
          or a 2-minute drill before the half: no random draw, call the mix's top play (a pass in
          almost every case). Runs are NOT ruled out: in 2016-25 they didn't do worse than passes in
          these spots, likely because defenses play soft against a hurry-up.

  kneel   Also: tied or down 1-2 inside the 25 with a timeout left, when kneels on the remaining
          downs before 4th run the clock to the final seconds: kneel, then kick as time expires.

  last    7 seconds or less on 1st-3rd down: field goal now if it ties or wins (or before the half),
          else throw to the end zone, else kneel.

Overtime (qtr 5) is treated as a late period: 10 minutes, 2 timeouts, a two-minute warning, and a
regular-season tie if it runs out. A field goal as time expires still wins, even on the first possession.

Tested and dropped: kneeling when tied at the end of regulation (coaches did it 28% of the time) and
forcing runs to set up a late field goal when kneels can't run the clock out (passes did better in 468 plays).

    can_kneel_out(seconds_left, down, opp_timeouts, qtr)
    clock_plan(down, togo, yardline, score_diff, qtr, clock, timeouts, opp_timeouts)
"""
KNEEL_SECS = 2          # clock time a kneel takes
PLAY_CLOCK = 40         # seconds that run off between snaps if the defense doesn't call timeout


def seconds(clock):
    m, s = map(int, str(clock).split(":"))
    return m * 60 + s


def _kneel_out(secs, down, opp_timeouts, qtr, last_down=4, then_kick=False):
    """Kneel on every remaining down. Returns the number of kneels when the clock hits 0:00 before the
    ball goes back, else None. The defense uses its timeouts to stop the clock after each kneel, and
    in the 2nd and 4th quarters the two-minute warning stops it once."""
    t, to, n = secs, opp_timeouts, 0
    for d in range(int(down), last_down + 1):
        t -= KNEEL_SECS
        n += 1
        if t <= 0:
            return n
        if d == last_down:
            if then_kick:                # the clock runs after the last kneel; timeout with ~3 s left, then kick
                return n if to == 0 and t <= PLAY_CLOCK else None
            return None                  # 4th-down kneel with time left: turnover on downs
        if to > 0:
            to -= 1                      # defense stops the clock
            continue
        if qtr in (2, 4, 5) and t > 120 and t - PLAY_CLOCK < 120:
            t = 120                      # two-minute warning stops it
            continue
        t -= PLAY_CLOCK
        if t <= 0:
            return n
    return None


def can_kneel_out(secs, down, opp_timeouts, qtr):
    return _kneel_out(secs, down, opp_timeouts, qtr) is not None


def kneels_needed(secs, down, opp_timeouts, qtr):
    return _kneel_out(secs, down, opp_timeouts, qtr)


def clock_plan(down, togo, yardline, score_diff=0, qtr=1, clock="15:00", timeouts=3, opp_timeouts=3, **_):
    """Returns None (no clock rule) or dict(mode, title, reason)."""
    s = seconds(clock)
    late = qtr >= 4
    lead = score_diff
    left = f"{s // 60}:{s % 60:02d}"
    if late and lead > 0 and can_kneel_out(s, down, opp_timeouts, qtr if qtr >= 4 else 0):
        n = kneels_needed(s, down, opp_timeouts, qtr if qtr >= 4 else 0)
        tos = f"{opp_timeouts} timeout{'s' if opp_timeouts != 1 else ''}"
        return dict(mode="kneel", title="Kneel down", kneels=n,
                    reason=f"Victory formation. With {left} left and the defense holding {tos}, "
                           f"{n} kneel{'s' if n != 1 else ''} run{'' if n != 1 else 's'} out the clock. "
                           "Any other play risks a fumble for nothing.")
    # Last play of the half (7 seconds or less) on 1st-3rd down: kick now if a field goal helps,
    # else throw to the end zone, or kneel if there's nothing to gain. 2016-25: inside the opponent's
    # 37 coaches kicked 71% of the time before the half and 73% when tied or down 1-3 late.
    if s <= 7 and down <= 3 and (qtr == 2 or late):
        if yardline + 18 <= 55 and (qtr == 2 or -3 <= lead <= 0):
            return dict(mode="kick_now", title="Field goal",
                        reason=f"{left} left: no time for another play. Kick the {yardline + 18}-yard field goal now"
                               + (" to " + ("win." if lead > -3 else "tie.") if late else "."))
        if (late and lead < 0) or (late and lead == 0 and yardline <= 50) or (qtr == 2 and yardline <= 55):
            return dict(mode="hail", title="Throw to the end zone",
                        reason=f"{left} left, " + (f"down {-lead}, so a field goal doesn't help"
                                                   if lead < -3 and yardline + 18 <= 55 else "out of field-goal range")
                               + ": one shot. Throw it into the end zone.")
        if qtr == 2 or (late and lead == 0):
            return dict(mode="kneel", title="Kneel down",
                        reason=f"{left} left, too far to score: kneel and " + ("go to the locker room." if qtr == 2 else
                                                                               "take it to overtime." if qtr == 4 else
                                                                               "settle for the tie."))
    # Tied or down 1-2 in easy field-goal range: kneel the clock down to the last seconds, call
    # timeout, and kick to win as time expires.
    if (late and -2 <= lead <= 0 and yardline <= 25 and down <= 3 and timeouts >= 1
            and _kneel_out(s, down, opp_timeouts, qtr if qtr >= 4 else 0, last_down=3, then_kick=True)):
        n = _kneel_out(s, down, opp_timeouts, qtr if qtr >= 4 else 0, last_down=3, then_kick=True)
        return dict(mode="kneel", title="Kneel down", kneels=n,
                    reason=f"Kneel, then kick. {n} kneel{'s' if n != 1 else ''} and the defense is out of timeouts, so the "
                           f"clock runs down to the final seconds. Call timeout and kick a {yardline + 18}-yard field goal to "
                           "win with no time left for them.")
    if qtr == 2 and s <= 20 and yardline >= 70:
        return dict(mode="kneel", title="Kneel down",
                    reason=f"End the half. With {left} left at your own {100 - yardline}, a drive is a long "
                           "shot and a turnover could hand them points. Most coaches kneel here.")
    if down >= 4:
        return None                                     # 4th down: go / punt / kick decides
    if late and lead > 0 and s <= 300:
        return dict(mode="clock", title="Run the clock",
                    reason=f"Protecting a lead with {left} left: a run keeps the clock moving, an "
                           "incomplete pass stops it. In 2016-25 games, runs added more win chance than "
                           "passes here on every down, even 3rd down.")
    if (late and lead < 0 and (s <= 120 or (timeouts == 0 and s <= 240) or (lead <= -9 and s <= 300))) \
            or (qtr == 2 and s <= 120 and yardline <= 70):
        why = (f"Down {-lead} with {left} left" if late else f"{left} before the half")
        stop = (f"{timeouts} timeout{'s' if timeouts != 1 else ''} left." if timeouts else "No timeouts left.")
        return dict(mode="hurry", title="Two-minute drill",
                    reason=f"{why}. {stop} Throw first and get out of bounds to stop the clock; a run "
                           "only makes sense against a soft, deep defense.")
    return None
