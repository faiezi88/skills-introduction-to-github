"""Streamlit dashboard.   Run:  streamlit run app/dashboard.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from tradebot.analysis.indicators import add_indicators
from tradebot.analysis.vcp import detect_vcp
from tradebot.config import MARKETS, SETTINGS
from tradebot.data.providers import get_provider
from tradebot.news.headlines import fetch_headlines
from tradebot.strategy.proposals import bitcoin_signal, market_overview, scan
from tradebot.trading.paper import OrderRejected, PaperAccount
from tradebot.trading.risk import market_of

st.set_page_config(page_title="Tradebot", page_icon="📈", layout="wide")
STATUS_ICON = {"Confirmed Uptrend": "🟢", "Uptrend Under Pressure": "🟡", "Correction": "🔴", None: "⚪"}


@st.cache_data(ttl=60 * 30, show_spinner="Checking markets…")
def _overview():
    return market_overview()


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def _scan(market: str, min_tt: int):
    return scan(market, min_tt=min_tt)


@st.cache_data(ttl=60 * 30, show_spinner=False)
def _history(symbol: str):
    return get_provider(market_of(symbol)).history(symbol)


@st.cache_data(ttl=60 * 30, show_spinner=False)
def _headlines():
    return fetch_headlines()


@st.cache_data(ttl=60 * 30, show_spinner=False)
def _btc():
    return bitcoin_signal()


acct = PaperAccount()

with st.sidebar:
    st.title("📈 Tradebot")
    st.caption("Manual-first proposal maker · Bursa · US · BTC")
    if SETTINGS.demo:
        st.warning("DEMO MODE - synthetic data")
    st.markdown("**Paper cash**")
    for cur in SETTINGS.capital:
        st.metric(cur, f"{acct.cash(cur):,.2f}")
    st.caption(f"Risk/trade {SETTINGS.risk_per_trade:.1%} · max position {SETTINGS.max_position_pct:.0%} · "
               f"max stop {SETTINGS.max_stop_pct:.0%}")
    if st.button("🔄 Refresh data"):
        st.cache_data.clear()
    st.caption("Decision support only - not financial advice.")

tab_mkt, tab_prop, tab_chart, tab_trade, tab_port, tab_jrnl = st.tabs(
    ["🌍 Market", "🔎 Proposals", "📊 Chart", "🛒 Trade", "💼 Portfolio", "📒 Journal"])

# ------------------------------------------------------------------ market
with tab_mkt:
    ov = _overview()
    st.subheader("Market direction (O'Neil 'M')")
    cols = st.columns(len(ov["markets"]))
    for col, (k, m) in zip(cols, ov["markets"].items()):
        with col:
            if not m.get("status"):
                st.info(f"{m['name']}: {m.get('note')}")
                continue
            lo, hi = m["exposure"]
            st.markdown(f"**{m['name']}**")
            st.markdown(f"### {STATUS_ICON[m['status']]} {m['status']}")
            st.caption(f"1M {m['chg_1m']:+.1%} · off high {m['pct_off_high']:+.1%} · "
                       f"distribution days {m['distribution_days']}")
            st.caption(f"Suggested exposure **{lo:.0%}–{hi:.0%}** · {m['advice']}")

    st.subheader("World situation")
    if ov["world"]:
        w = pd.DataFrame(ov["world"])
        w["1M change"] = (w["chg_1m"] * 100).round(1).astype(str) + "%"
        st.dataframe(w[["label", "last", "1M change", "note"]].rename(columns={"label": "Indicator", "last": "Last"}),
                     hide_index=True, use_container_width=True)
        risk = int(w["risk"].sum())
        st.caption(f"Macro risk flags: {risk} " + ("(calm)" if risk == 0 else "(caution)" if risk <= 2 else "(high risk)"))

    st.subheader("₿ Bitcoin")
    b = _btc()
    st.markdown(f"**{b['signal']}** — " + " · ".join(b["reasons"]))

    st.subheader("Headlines")
    st.caption("AI 'world situation' summary arrives in Phase 2.")
    news = _headlines()
    if not news:
        st.info("No headlines (offline or feeds unavailable).")
    for h in news[:20]:
        st.markdown(f"- [{h['title']}]({h['link']}) · *{h['source']}*")

# ------------------------------------------------------------------ proposals
with tab_prop:
    c1, c2, c3 = st.columns([1, 1, 2])
    market = c1.selectbox("Market", ["bursa", "us"], format_func=lambda k: MARKETS[k].name)
    min_tt = c2.slider("Min Trend Template criteria", 5, 8, 8)
    shariah_only = c3.checkbox("Show Shariah-compliant only (remark filter)", value=False)
    if st.button("▶ Run scan", type="primary") or f"scan_{market}_{min_tt}" in st.session_state:
        with st.spinner("Scanning… first run can take a few minutes for the full universe"):
            props, ms = _scan(market, min_tt)
        st.session_state[f"scan_{market}_{min_tt}"] = True
        st.markdown(f"Market: {STATUS_ICON[ms.get('status')]} **{ms.get('status')}** — {ms.get('advice', '')}")
        st.caption(f"Universe {ms['universe']} · with history {ms['with_history']} · "
                   f"liquid {ms['liquid']} · candidates {len(props)}")
        if props.empty:
            st.info("No stocks pass the filter right now. Lower the Trend Template minimum to see near-misses.")
        else:
            if shariah_only:
                props = props[props["shariah"] == "yes"]
            if MARKETS[market].buy_warning and (props["action"] == "BUY SETUP").any():
                st.warning(MARKETS[market].buy_warning)
            view = props[["symbol", "name", "action", "styles", "score", "rs", "close", "entry", "stop",
                          "stop_pct", "target", "shares", "position_value", "risk_amount", "canslim",
                          "contractions", "shariah", "reasons"]].copy()
            view["stop_pct"] = (view["stop_pct"] * 100).round(1)
            st.dataframe(view, hide_index=True, use_container_width=True, column_config={
                "score": st.column_config.ProgressColumn("score", min_value=0, max_value=100, format="%.0f"),
                "stop_pct": st.column_config.NumberColumn("stop %"),
                "canslim": st.column_config.TextColumn("CAN SLIM", help="UPPER=pass, lower=fail, ·=no data"),
                "contractions": st.column_config.TextColumn("VCP depths %"),
            })
            st.caption("Shariah: yes / no / ? (unknown — update data/universe/shariah_bursa.csv from the SC list).")
            st.session_state["proposals"] = props
            pick = st.selectbox("Open proposal in Chart / Trade tabs", props["symbol"].tolist())
            st.session_state["symbol"] = pick
    else:
        st.info("Press **Run scan**. The bot checks market direction, ranks RS across the whole universe, "
                "applies the Minervini Trend Template, looks for VCPs and scores CAN SLIM.")

# ------------------------------------------------------------------ chart
with tab_chart:
    sym = st.text_input("Symbol (e.g. 1155.KL, AAPL, BTC/MYR)", value=st.session_state.get("symbol", "1155.KL"))
    df = _history(sym)
    if df is None or df.empty:
        st.warning("No data for this symbol.")
    else:
        d = add_indicators(df).tail(260)
        vcp = detect_vcp(df)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
        fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                     name=sym), row=1, col=1)
        for n, color in ((50, "#1f77b4"), (150, "#ff7f0e"), (200, "#d62728")):
            fig.add_trace(go.Scatter(x=d.index, y=d[f"SMA{n}"], name=f"MA{n}", line=dict(width=1.3, color=color)),
                          row=1, col=1)
        if vcp["pivot"]:
            fig.add_hline(y=vcp["pivot"], line_dash="dash", line_color="green", annotation_text="pivot", row=1, col=1)
            fig.add_hline(y=vcp["stop"], line_dash="dot", line_color="red", annotation_text="contraction low",
                          annotation_position="bottom right", row=1, col=1)
        fig.add_trace(go.Bar(x=d.index, y=d["Volume"], name="Volume", marker_color="#888"), row=2, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["VOL50"], name="Vol MA50", line=dict(width=1, color="black")), row=2, col=1)
        fig.update_layout(height=620, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                          legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
        last = d.iloc[-1]
        c = st.columns(5)
        c[0].metric("Close", f"{last['Close']:,.3f}")
        c[1].metric("RSI 14", f"{last['RSI14']:.0f}")
        c[2].metric("From 52w high", f"{last['Close'] / last['HIGH52'] - 1:+.1%}" if pd.notna(last["HIGH52"]) else "-")
        c[3].metric("VCP", "Yes" if vcp["is_vcp"] else "No",
                    "-".join(f"{x['depth'] * 100:.0f}" for x in vcp["contractions"]) or None)
        c[4].metric("Volume dry-up", "Yes" if vcp["volume_dryup"] else "No")

# ------------------------------------------------------------------ trade
with tab_trade:
    props = st.session_state.get("proposals")
    default = st.session_state.get("symbol", "")
    prop = None
    if props is not None and default in set(props["symbol"]):
        prop = props[props["symbol"] == default].iloc[0]
    mode = st.radio("Mode", ["paper", "manual"], horizontal=True,
                    format_func=lambda m: "Paper trade (fake money)" if m == "paper"
                    else "Log a REAL trade I made at my broker")
    with st.form("order"):
        c = st.columns(3)
        symbol = c[0].text_input("Symbol", value=default)
        side = c[1].selectbox("Side", ["buy", "sell"])
        lot = MARKETS[market_of(symbol)].lot_size if symbol else 1
        qty = c[2].number_input("Quantity", min_value=0.0, step=float(lot),
                                value=float(prop["shares"]) if prop is not None else float(lot))
        c = st.columns(3)
        price = c[0].number_input("Price", min_value=0.0, format="%.4f",
                                  value=float(prop["entry"]) if prop is not None else 0.0)
        stop = c[1].number_input("Stop-loss", min_value=0.0, format="%.4f",
                                 value=float(prop["stop"]) if prop is not None else 0.0)
        target = c[2].number_input("Target (optional)", min_value=0.0, format="%.4f",
                                   value=float(prop["target"]) if prop is not None else 0.0)
        note = st.text_input("Note / reason", value=prop["styles"] if prop is not None else "")
        preview = st.form_submit_button("Preview order")
    if preview:
        st.session_state["pending"] = dict(symbol=symbol.strip(), side=side, qty=qty, price=price,
                                           stop=stop or None, target=target or None, note=note, mode=mode)
    pend = st.session_state.get("pending")
    if pend:
        ignore = pend["mode"] == "paper" and pend["side"] == "buy" and st.checkbox(
            "Place it even if it breaks a portfolio limit", key="ignore_limits")
        pv = acct.preview(pend["symbol"], pend["side"], pend["qty"], pend["price"], pend["stop"], pend["mode"], ignore)
        st.markdown(f"#### {pend['mode'].upper()} {pend['side'].upper()} {pend['qty']:g} **{pend['symbol']}** "
                    f"@ {pend['price']:,.4f} {pv['currency']}")
        st.write(f"Value **{pv['value']:,.2f}** · fees {pv['fees']:,.2f}"
                 + (f" · risk if stopped **{pv['risk_if_stopped']:,.2f}**" if pv["risk_if_stopped"] else ""))
        for w in pv["risk"].warnings:
            st.warning(w)
        for e in pv["risk"].errors:
            st.error(e)
        c1, c2 = st.columns(2)
        if c1.button("✅ Confirm", disabled=not pv["risk"].ok, type="primary"):
            try:
                tid = acct.place(pend["symbol"], pend["side"], pend["qty"], pend["price"], pend["stop"],
                                 pend["target"], note=pend["note"], mode=pend["mode"], confirmed=True,
                                 ignore_limits=ignore)
                st.success(f"Recorded trade #{tid}")
                st.session_state.pop("pending")
            except OrderRejected as e:
                st.error(str(e))
        if c2.button("Cancel"):
            st.session_state.pop("pending")
            st.rerun()

# ------------------------------------------------------------------ portfolio
with tab_port:
    for mode, title in (("paper", "Paper positions"), ("manual", "Real positions (logged)")):
        st.subheader(title)
        pos = acct.positions(mode)
        pos = pos[pos["qty"] > 0].copy() if not pos.empty else pos
        if pos.empty:
            st.caption("None")
            continue
        pos["last"] = [get_provider(market_of(s)).quote(s) for s in pos["symbol"]]
        pos["P&L"] = (pos["last"] - pos["avg_cost"]) * pos["qty"]
        pos["P&L %"] = (pos["last"] / pos["avg_cost"] - 1) * 100
        st.dataframe(pos[["symbol", "currency", "qty", "avg_cost", "last", "P&L", "P&L %", "stop", "target",
                          "realised"]].round(3), hide_index=True, use_container_width=True)
        for _, r in pos.iterrows():
            if r["stop"] and r["last"] and r["last"] <= r["stop"]:
                st.error(f"{r['symbol']} is at/below its stop {r['stop']} — sell rule triggered.")
            elif r["last"] and r["avg_cost"] and r["last"] >= r["avg_cost"] * 1.20:
                st.success(f"{r['symbol']} is up 20%+ — O'Neil/Minervini: consider taking partial profits.")

# ------------------------------------------------------------------ journal
with tab_jrnl:
    tr = acct.trades()
    if tr.empty:
        st.caption("No trades yet.")
    else:
        st.dataframe(tr, hide_index=True, use_container_width=True)
        st.download_button("Download CSV", tr.to_csv(index=False), "journal.csv", "text/csv")
