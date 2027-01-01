import numpy as np
import pandas as pd
import pytest

from helpers import frame
from tradebot.analysis import patterns as P


def path(*points, start=10.0):
    """Straight price legs: (days, level) pairs after `start`."""
    out = [start]
    for n, level in points:
        out += list(np.linspace(out[-1], level, n + 1)[1:])
    return out


def wobble(level, n, size=0.01):
    return [level * (1 - size * (i % 2)) for i in range(n)]


RUN = [(150, 12), (60, 20)]   # quiet, then a rise of more than 30%


def flat_base(days=30):
    return path(*RUN) + wobble(19.6, days)


def add(df, close, volume=1e6, high=None, low=None, open_=None):
    day = df.index[-1] + pd.offsets.BDay()
    row = {"Open": close if open_ is None else open_, "High": close * 1.002 if high is None else high,
           "Low": close * 0.998 if low is None else low, "Close": close, "Volume": volume}
    return pd.concat([df, pd.DataFrame([row], index=[day])])


def read(df, **kw):
    return P.read_chart(df, "us", **kw)


# ------------------------------------------------------------ the five shapes
def test_flat_base_and_its_levels():
    r = read(frame(flat_base()))
    assert r["pattern"] == "Flat base" and r["stage"] == "near"
    assert r["pivot"] == pytest.approx(20 * 1.005, rel=1e-3)
    assert r["fail"] == pytest.approx(19.6 * 0.99 * 0.995, rel=1e-3)


def test_a_short_pause_is_not_a_flat_base():
    assert read(frame(flat_base(days=12)))["pattern"] is None


def test_no_pattern_without_an_earlier_rise():
    assert read(frame(wobble(10, 260)))["pattern"] is None


def cup(bottom_days):
    side = (90 - bottom_days) // 2
    return path(*RUN, (side, 15), (bottom_days, 15), (side, 19.8), (4, 18.6), (4, 19.0))


def cup_volume(n):
    return [1e6] * (n - 8) + [5e5] * 8


def test_cup_with_handle_uses_the_handle_top():
    c = cup(50)
    r = P.found(frame(c, cup_volume(len(c))), "us")["Cup with handle"]
    assert r["pivot"] == pytest.approx(19.8 * 1.005, rel=1e-3) and r["fail"] == pytest.approx(18.6 * 0.995, rel=1e-3)


def test_a_sharp_v_is_not_a_cup():
    c = cup(0)
    names = {k for k in P.found(frame(c, cup_volume(len(c))), "us")}
    assert "Cup with handle" not in names


def test_a_cup_may_hold_a_flat_bottom_but_that_is_no_flat_base():
    c = cup(50)
    assert "Flat base" not in P.found(frame(c[:270]), "us")


def test_double_bottom_uses_the_middle_peak():
    c = path(*RUN, (15, 16), (15, 18.5), (15, 15.9), (12, 18.0))
    r = read(frame(c))
    assert r["pattern"] == "Double bottom" and r["pivot"] == pytest.approx(18.5 * 1.005, rel=1e-3)
    assert r["fail"] == pytest.approx(15.9 * 0.995, rel=1e-3)


def test_high_tight_flag_uses_the_top_of_the_flag():
    c = path((180, 10.5), (30, 21.5), (4, 20.0), (4, 20.6), (6, 19.0))
    r = read(frame(c))
    assert r["pattern"] == "High tight flag" and r["pivot"] == pytest.approx(21.5 * 1.005, rel=1e-3)
    assert "high risk" in " ".join(r["text"]).lower()


def vcp(depths):
    pts, top = list(RUN), 20.0
    for d in depths:
        pts += [(8, top * (1 - d)), (8, top * 0.99)]
    c = path(*pts)
    return frame(c, [1e6] * 220 + list(np.linspace(1e6, 4e5, len(c) - 220)))


def test_strict_vcp_needs_shrinking_pullbacks():
    assert "VCP" in P.found(vcp([0.20, 0.12, 0.06]), "us")
    assert "VCP" not in P.found(vcp([0.08, 0.09, 0.095]), "us")


def test_vcp_buy_point_is_the_top_of_the_last_pullback():
    """The rebound that completes the pattern can also be the breakout. Its own high must not become the buy point."""
    df = vcp([0.20, 0.12, 0.06]).iloc[:-8]            # stops at the last low
    x = P.Chart(add(df, 20.2, 2e6), "us")
    assert P._vcp(x, len(x.c) - 1, 0)[1] == pytest.approx(20 * 0.99 * 1.005, rel=1e-3)
    x = P.Chart(add(add(df, 20.2, 2e6), 20.1), "us")          # a day later it is too late to name it
    assert P._vcp(x, len(x.c) - 1, 0) is None


# ------------------------------------------------------------ after the pattern is found
def test_a_failed_base_does_not_come_back_with_a_lower_failure_level():
    df = add(frame(flat_base()), 18.9)
    for i in range(12):
        df = add(df, 19.4 - 0.1 * (i % 2))
        assert read(df)["stage"] in ("failed", None)


def test_a_confirmed_breakout_that_slips_says_so():
    df = add(frame(flat_base()), 20.4, 2e6, high=20.9, low=19.9)
    r = read(add(df, 20.0, high=20.2, low=19.8))
    assert r["stage"] == "confirmed" and "now just below it" in r["text"][0]
    assert "now just below" not in read(df)["text"][0]


def test_a_weak_breakout_is_confirmed_by_strong_volume_within_five_days():
    df = add(frame(flat_base()), 20.3, 1e6)
    assert read(df)["confirmedOn"] is None
    up = add(add(df, 20.35), 20.5, 2e6)
    r = read(up)
    assert r["stage"] == "confirmed" and r["confirmedOn"] == up.index[-1].date().isoformat() != r["brokeOut"]
    late = df
    for _ in range(6):
        late = add(late, 20.3)
    assert read(add(late, 20.5, 2e6))["stage"] == "weak"


def test_breakout_needs_volume_to_be_confirmed():
    df = frame(flat_base())
    loud, quiet = read(add(df, 20.4, 2e6)), read(add(df, 20.4, 1e6))
    assert loud["stage"] == "confirmed" and loud["volume"] == "strong"
    assert quiet["stage"] == "weak"
    assert read(add(df, 20.4, 3e6))["volume"] == "very strong"


def test_buy_point_does_not_follow_the_price_up():
    df = frame(flat_base())
    pivot = read(df)["pivot"]
    for i in range(1, 9):
        df = add(df, 20.4 * 1.012 ** i, 2e6)
        assert read(df)["pivot"] == pytest.approx(pivot)
    assert read(df)["stage"] == "passed"


def test_the_old_base_is_not_offered_again_after_a_breakout():
    df = frame(flat_base())
    df = add(df, 20.4, 2e6)
    for i in range(14):
        df = add(df, 20.4 - 0.1 * (i % 2))
    assert read(df)["pattern"] is None


def test_close_below_the_base_is_a_failure():
    r = read(add(frame(flat_base()), 18.9))
    assert r["stage"] == "failed"


def test_falling_back_after_a_breakout_is_only_a_remark():
    df = add(frame(flat_base()), 20.4, 2e6)
    r = read(add(df, 19.45))
    assert r["stage"] == "fell back" and "not a sell rule" in " ".join(r["text"])


def test_a_deep_pattern_points_back_to_the_maximum_stop():
    c = path(*RUN, (15, 16), (15, 18.5), (15, 15.9), (12, 18.0))
    assert "8% maximum stop" in read(frame(c))["text"][0]
    assert "maximum stop" not in read(frame(flat_base()))["text"][0]


def test_reading_uses_only_the_past():
    """Reading a chart cut off at day T must equal reading day T before the later days existed."""
    df = frame(flat_base())
    before = read(df)
    later = add(add(df, 25, 5e6), 30, 5e6)
    assert read(later.iloc[:len(df)]) == before


# ------------------------------------------------------------ candles
def pullback():
    """An uptrend that has pulled back about 4% to a recent low."""
    return frame(path((200, 20), (5, 19.2)), spread=0.012)


def candle(df, **kw):
    return {c["name"]: c for c in read(df, **kw)["candles"]}


def test_hammer_waits_for_the_next_day():
    df = add(pullback(), 19.15, open_=19.05, high=19.17, low=18.75)
    assert candle(df)["Hammer"]["confirmed"] is False
    assert candle(add(df, 19.4))["Hammer"]["confirmed"] is True
    assert "Hammer" not in candle(add(df, 19.0))


def test_hammer_shape_in_the_wrong_place_is_ignored():
    df = frame(path((200, 20)), spread=0.012)
    assert "Hammer" not in candle(add(df, 20.1, open_=20.0, high=20.12, low=19.35))


def test_bullish_engulfing_with_volume():
    df = add(pullback(), 18.9, open_=19.15, high=19.2, low=18.85)
    df = add(df, 19.4, 2e6, open_=18.8, high=19.45, low=18.75)
    assert candle(df)["Bullish engulfing"]["confirmed"] is True


def test_bearish_candle_needs_a_stretched_price():
    stretched = frame(path((200, 12), (25, 18)), spread=0.012)
    star = dict(open_=18.05, high=18.9, low=17.98)
    assert candle(add(stretched, 18.0, **star))["Shooting star"]["bias"] == "bearish"
    calm = frame(path((225, 18)), spread=0.012)
    assert "Shooting star" not in candle(add(calm, 18.0, **star))


def test_coarse_price_steps_switch_candles_off():
    df = pullback() / [40, 40, 40, 40, 1]      # about RM0.48, where a step is 1%
    r = P.read_chart(add(df, 0.48, open_=0.475, high=0.48, low=0.46), "bursa")
    assert r["coarse"] and r["candles"] == [] and "too coarse" in " ".join(r["text"])


def test_bitcoin_only_gets_candles_without_a_gap():
    assert set(P.CRYPTO_CANDLES) == {"Hammer", "Bullish engulfing", "Bearish engulfing"}


# ------------------------------------------------------------ warnings on holdings
def warned(df):
    return " ".join(read(df, held=True)["warnings"])


def test_climax_run_warning():
    c = path((220, 12), (14, 18))
    assert "Climax run" in warned(frame(c, [1e6] * 234 + [5e6]))
    assert "Climax run" not in warned(frame(path((234, 18))))


def test_warnings_only_for_holdings():
    c = path((220, 12), (14, 18))
    assert read(frame(c, [1e6] * 234 + [5e6]))["warnings"] == []


def test_head_and_shoulders_needs_the_neckline_break():
    c = path((150, 18), (10, 16.5), (12, 20), (12, 16.6), (10, 18.1), (8, 16.9))
    assert "Head and shoulders" not in warned(frame(c))
    assert "Head and shoulders" in warned(frame(c + [16.0]))


def test_distribution_counts_real_selling_only():
    calm = path((230, 20))
    df = frame([c * (1 - 0.004 * (i % 2)) for i, c in enumerate(calm)], spread=0.012)   # small dips
    assert "Distribution" not in warned(df)
    for i in range(6):
        df = add(add(df, 19.4, 2e6, high=19.9, low=19.3), 19.9)
    assert "Distribution: 6 heavy falling days" in warned(df)


def test_a_candle_is_new_only_on_the_day_it_is_confirmed():
    df = add(pullback(), 19.15, open_=19.05, high=19.17, low=18.75)
    assert candle(df)["Hammer"]["new"] is False
    assert candle(add(df, 19.4))["Hammer"]["new"] is True
    df = add(pullback(), 18.9, open_=19.15, high=19.2, low=18.85)
    df = add(df, 19.4, 2e6, open_=18.8, high=19.45, low=18.75)
    assert candle(df)["Bullish engulfing"]["new"] is True
    assert candle(add(df, 19.5))["Bullish engulfing"]["new"] is False


def test_gap_down_warning():
    df = frame(path((230, 20)), spread=0.012)
    assert "gap" in warned(add(df, 18.8, high=18.9, low=18.7)).lower()


# ------------------------------------------------------------ extra remarks
def test_relative_strength_line_leads_the_price():
    df = frame(path((240, 20), (20, 19.7)))
    falling = pd.Series(np.linspace(100, 60, len(df)), df.index)
    assert read(df, index_close=falling)["rsLineHigh"] is True
    assert read(df, index_close=pd.Series(np.linspace(60, 100, len(df)), df.index))["rsLineHigh"] is False


def test_three_tight_weeks():
    assert read(frame(path((230, 20)) + [20.0] * 21))["weeklyTight"] is True
    assert read(frame(path((230, 20), (21, 24))))["weeklyTight"] is False


def test_bitcoin_weeks_end_on_sunday():
    days = pd.date_range(end="2026-12-27", periods=260)      # a Sunday
    df = frame([100.0] * 260).set_axis(days)
    df.loc[days[-3]:, ["Open", "High", "Low", "Close"]] = 103.0   # Friday to Sunday
    assert P.read_chart(df, "crypto")["weeklyTight"] is False
    assert P.read_chart(df.iloc[:-1], "crypto")["weeklyTight"] is True    # Saturday: that week is not over


def test_a_young_holding_still_gets_warnings():
    c = path((86, 12), (14, 18))
    assert "Climax run" in " ".join(read(frame(c, [1e6] * 100 + [5e6]), held=True)["text"])


def test_short_history_is_no_pattern():
    r = read(frame([10.0] * 40))
    assert r["pattern"] is None and r["text"] == ["Not enough history to read the chart."]


def test_no_pattern_is_said_plainly():
    assert read(frame(wobble(10, 260)))["text"][0].startswith("No complete pattern yet.")


# ------------------------------------------------------------ every stock gets a plain description
def test_an_unfinished_base_says_what_is_closest_and_what_is_missing():
    r = read(frame(flat_base(days=12)))
    assert r["pattern"] is None
    assert r["shape"]["closest"] == "Flat base" and r["shape"]["start"]
    assert r["shape"]["low"] < r["shape"]["top"]
    assert r["text"][0].startswith("No complete pattern yet.")
    assert "5 weeks" in r["text"][0]


def test_a_stock_at_its_high_has_no_base_yet():
    r = read(frame(path((150, 12), (70, 24))))
    assert r["pattern"] is None and r["shape"]["closest"] is None and r["shape"]["start"] is None
    assert "no base yet" in r["text"][0]


def test_a_fall_of_more_than_35_percent_is_too_deep():
    r = read(frame(path(*RUN, (20, 11), (10, 12))))
    assert r["shape"]["closest"] is None and "35%" in r["text"][0]


def test_a_deeper_base_is_compared_with_cup_and_double_bottom():
    r = read(frame(path(*RUN, (15, 15), (5, 15.5))))
    assert r["shape"]["closest"] == "Cup with handle or double bottom" and "7 weeks" in r["text"][0]


def test_a_complete_pattern_has_no_unfinished_shape():
    assert read(frame(flat_base()))["shape"] is None


def test_the_latest_candle_is_always_named_and_an_ordinary_one_is_no_signal():
    for df in (frame(flat_base()), frame(path((150, 12), (70, 24))), frame(wobble(10, 260))):
        r = read(df)
        assert r["candle"]["name"] and not r["candle"]["signal"]
        assert sum("atest candle" in t for t in r["text"]) == 1


@pytest.mark.parametrize("bar, name", [
    (dict(close=20.0, open_=20.01, high=20.6, low=19.4), "Doji"),
    (dict(close=20.0, open_=19.9, high=20.02, low=19.0), "Hammer shape"),
    (dict(close=20.0, open_=20.1, high=21.0, low=19.98), "Shooting star shape"),
    (dict(close=21.5, open_=20.0, high=21.55, low=19.95), "Long rising candle"),
    (dict(close=18.5, open_=20.0, high=20.05, low=18.45), "Long falling candle"),
])
def test_candle_names(bar, name):
    assert read(add(frame(path((150, 12), (70, 20))), **bar))["candle"]["name"] == name


def test_a_candle_that_counts_is_told_once_as_a_signal():
    r = read(add(pullback(), 19.15, open_=19.05, high=19.17, low=18.75))
    assert [k["name"] for k in r["candles"]] == ["Hammer"]
    assert r["candle"]["signal"] and not any("atest candle" in t for t in r["text"])


def test_coarse_prices_still_name_the_candle_with_a_caution():
    df = frame(wobble(0.10, 260, size=0.0))
    r = P.read_chart(df, "bursa")
    assert r["coarse"] and r["candle"]["name"]
    assert any("too coarse" in t for t in r["text"])


def test_the_description_uses_no_later_days():
    df = frame(path(*RUN, (15, 15), (20, 19), (5, 18)))
    cut = df.iloc[:-7]
    later = df.copy()
    later.iloc[-7:] *= 3
    assert read(cut)["shape"] == read(later.iloc[:-7])["shape"]


def test_an_old_crash_does_not_hide_a_new_base():
    r = read(frame(path(*RUN, (20, 11), (60, 19.8)) + wobble(19.6, 15)))
    assert r["pattern"] is None and r["shape"]["closest"] == "Flat base" and r["shape"]["depth"] < 0.15


def test_missing_names_the_real_rules():
    long = read(frame(path((300, 10)) + wobble(10, 110)))["text"][0]
    assert "13 weeks" not in long and "no rise of 30%" in long
    lower = read(frame(path(*RUN, (15, 15), (40, 17.5)) + wobble(17.5, 40)))["text"][0]
    assert "below" in lower and "still" not in lower
    r = P.read_chart(frame(path(*RUN) + wobble(19.6, 12)), "crypto")
    assert "25 days" in r["text"][0] and "week" not in r["text"][0]


def test_the_right_shape_after_a_failed_one_is_explained():
    x = P.Chart(frame(flat_base()), "us")
    assert "already broke out or failed" in P._shape(x, "us")["text"]


def test_a_missing_low_does_not_break_the_description():
    df = frame(path(*RUN, (15, 15), (5, 15.5)))
    df.iloc[-3, df.columns.get_loc("Low")] = np.nan
    assert "nan" not in " ".join(read(df)["text"])
