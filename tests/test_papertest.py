import json

import numpy as np
import pandas as pd
from helpers import frame, uptrend

from tradebot.papertest import accounts, record_signals, report


def full(df):
    return df.assign(SplitClose=df["Close"], Raw=df["Close"])


def market():
    hist = {}
    for i in range(12):
        rng = np.random.default_rng(i)
        c = np.exp(np.cumsum(rng.normal(0.002, 0.012, 360)))
        hist[f"S{i}"] = full(frame(5 * c, np.full(360, 5e6)))
    return hist, full(uptrend(360, daily=0.001))


def test_stepwise_updates_equal_one_catch_up_run(tmp_path):
    hist, idx = market()
    start = str(idx.index[280].date())
    for end in (290, 291, 330, 359):
        cut = {s: d.iloc[:end + 1] for s, d in hist.items()}
        meta, sig = record_signals(tmp_path / "a", start, cut, idx.iloc[:end + 1])
    meta2, sig2 = record_signals(tmp_path / "b", start, hist, idx)
    assert meta == meta2 and len(sig) == len(sig2)
    a, b = accounts(sig, meta, hist, idx), accounts(sig2, meta2, hist, idx)
    assert sum(len(r["trades"]) for r in a.values()) > 0
    for n in a:
        pd.testing.assert_series_equal(a[n]["curve"]["equity"], b[n]["curve"]["equity"])


def test_recorded_signals_are_never_rewritten(tmp_path):
    hist, idx = market()
    record_signals(tmp_path, str(idx.index[300].date()), hist, idx)
    before = (tmp_path / "signals.csv").read_text()
    changed = {s: d.assign(Close=d["Close"] * 0.5) for s, d in hist.items()}
    record_signals(tmp_path, None, changed, idx)
    assert (tmp_path / "signals.csv").read_text() == before


def test_dividend_after_signal_keeps_quoted_entry(tmp_path):
    hist, idx = market()
    meta, sig = record_signals(tmp_path, str(idx.index[280].date()), hist, idx)
    a = accounts(sig, meta, hist, idx)
    paid = {s: d.assign(**{c: d[c] * 0.95 for c in ("Open", "High", "Low", "Close")}) for s, d in hist.items()}
    b = accounts(sig, meta, paid, idx)  # every price adjusted by the same dividend factor
    for n in a:
        np.testing.assert_allclose(a[n]["curve"]["equity"], b[n]["curve"]["equity"])


def test_first_day_and_empty_account_report(tmp_path):
    hist, idx = market()
    meta, sig = record_signals(tmp_path, str(idx.index[-1].date()), hist, idx)
    assert json.loads((tmp_path / "meta.json").read_text())["recorded_to"] == str(idx.index[-1].date())
    assert "RM10,000.00 (+0.0%)" in report(accounts(sig, meta, hist, idx), meta, "Correction", {})
