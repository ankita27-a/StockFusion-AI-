"""StockFusion AI pages: Live Markets, Stock Analysis, AI Predictions, News & FinBERT Sentiment,
Live Portfolio & Risk, Mutual Funds, IPO Tracker, Watchlist & Settings."""
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core import data, db, features, ipo, models, mutual_funds, portfolio, sentiment, utils

GREEN, MINT, RED, BLUE, GRID = "#16A34A", "#1877F2", "#DC2626", "#0EA5E9", "#E2E8F0"
PALETTE = ["#1877F2", "#0EA5E9", "#16A34A", "#F59E0B", "#8B5CF6", "#DC2626", "#06B6D4", "#EC4899"]


def style(fig, h=400):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=h,
        margin=dict(l=8, r=8, t=34, b=8),
        legend=dict(orientation="h", y=1.1),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def card(title, sub=""):
    st.markdown(
        f"<div class='sec'>{title}</div>" + (f"<div class='sub'>{sub}</div>" if sub else ""),
        unsafe_allow_html=True,
    )


def tag(ctx):
    badge = "🟢 Live / Delayed" if ctx["is_live"] else "📂 Historical CSV"
    st.caption(
        f"{badge} · Provider: **{ctx['provider']}** · Asset: **{ctx['symbol']}** · Updated: **{ctx['updated_at']}**"
    )


# ---------------------------------------------------------------- Cached Backend Wrappers
@st.cache_data(ttl=300, show_spinner="Loading market data...")
def cached_market_with_fallback(sym):
    return data.fetch_market_with_fallback(sym, years=3)


@st.cache_data(ttl=60, show_spinner=False)
def cached_intraday(sym, period="1d", interval="5m"):
    return data.fetch_intraday(sym, period=period, interval=interval)


@st.cache_data(ttl=60, show_spinner=False)
def cached_live_quotes(symbols_tuple):
    return data.fetch_live_quotes(list(symbols_tuple), allow_csv_fallback=True)


@st.cache_data(ttl=300, show_spinner=False)
def cached_batch_history(symbols_tuple, period="1y"):
    return data.fetch_batch_history(list(symbols_tuple), period=period, allow_csv_fallback=True)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_symbol_meta(sym):
    return data.fetch_symbol_meta(sym)


@st.cache_data(ttl=300, show_spinner=False)
def cached_live_news(sym=None, count=30):
    return data.fetch_live_news(sym, count=count)


@st.cache_data(ttl=300, show_spinner=False)
def cached_indicators(df):
    return features.add_indicators(df)


@st.cache_resource(show_spinner="Loading FinBERT NLP model...")
def cached_finbert_loader():
    return sentiment.get_finbert_pipeline()


@st.cache_data(ttl=300, show_spinner=False)
def cached_ipos():
    return ipo.fetch_live_ipos()


@st.cache_data(ttl=600, show_spinner=False)
def cached_mf_history(scheme_code):
    return mutual_funds.fetch_scheme_nav_history(scheme_code)


def _scored_news(sym=None, use_finbert=False, count=30):
    n = cached_live_news(sym, count=count)
    if n is None or n.empty:
        return pd.DataFrame()
    if use_finbert:
        try:
            cached_finbert_loader()
        except Exception:
            pass
    return sentiment.classify(n, use_finbert=use_finbert)


def _fmt_mcap(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if v >= 1e12:
        return f"{v / 1e12:.2f}T"
    if v >= 1e9:
        return f"{v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{v / 1e6:.2f}M"
    return f"{v:,.0f}"


def _go(page):
    # The sidebar radio owns the "nav" key, so it cannot be changed after the widget is drawn.
    # Store the request; app.py applies it on the next run before the radio is created.
    st.session_state["_nav_target"] = page


# ---------------------------------------------------------------- 1. Dashboard
def dashboard(ctx):
    u = st.session_state.user["username"].title()
    sym = ctx["symbol"]
    meta = ctx.get("meta") or {}
    comp_name = meta.get("name") or utils.company_name_for(sym)
    cur = utils.currency_for(sym)
    df = ctx["df"]
    c = df["Close"]

    quotes_all = cached_live_quotes(tuple(list(utils.INDIAN_STOCKS.keys()) + list(utils.INTL_STOCKS.keys()) + list(utils.MARKET_INDICES.keys())))
    q_active = quotes_all.get(sym)
    last_px = float(q_active["price"]) if q_active else float(c.iloc[-1])
    prev_px = float(q_active["prev_close"]) if q_active else float(c.iloc[-2])
    chg_abs = last_px - prev_px
    chg_pct = (chg_abs / prev_px) if prev_px else 0.0
    chg_color = "#4ADE80" if chg_abs >= 0 else "#FCA5A5"
    arrow = "▲" if chg_abs >= 0 else "▼"
    status_pill = "🟢 Live / Delayed" if ctx["is_live"] else "📂 Historical CSV"

    st.markdown(f"""
    <div class='hero'>
        <div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px'>
            <div>
                <div class='hi'>Welcome back, {u} 👋</div>
                <div class='hs'><b>{comp_name}</b> (<code>{sym}</code>) · {status_pill} · {ctx['provider']}</div>
            </div>
            <div style='text-align:right;background:rgba(255,255,255,0.12);padding:10px 18px;border-radius:14px'>
                <div style='font-size:1.55rem;font-weight:800;line-height:1.1'>{cur}{last_px:,.2f}</div>
                <div style='font-size:.9rem;font-weight:700;color:{chg_color};margin-top:3px'>{arrow} {chg_abs:+,.2f} ({chg_pct:+.2%})</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Major Market Indices Row
    card("Major Market Indices", "Indian & global benchmark snapshot")
    idx_syms = list(utils.MARKET_INDICES.keys())
    for row_syms in (idx_syms[:4], idx_syms[4:]):
        cols = st.columns(4)
        for col, isym in zip(cols, row_syms):
            iq = quotes_all.get(isym)
            label = utils.MARKET_INDICES[isym]
            if iq:
                col.metric(label, f"{iq['price']:,.2f}", f"{iq['change_pct']:+.2%}")
            else:
                col.metric(label, "—")

    # Market Overview & Live Price Chart
    a = cached_indicators(df)
    consensus = features.technical_consensus(df)
    rsi_latest = float(a["rsi"].iloc[-1])
    vol_annual = float(a["ret"].std() * np.sqrt(252))
    yr_ret = float(c.iloc[-1] / c.iloc[max(0, len(c) - 253)] - 1)
    hi52 = meta.get("high_52w") or float(c.tail(252).max())
    lo52 = meta.get("low_52w") or float(c.tail(252).min())

    card("Market Overview & AI Insights", f"{comp_name} ({sym})")
    st.markdown(f"""
    <div style='background:#FFFFFF;border:1px solid #E2E8F0;border-left:5px solid {consensus['color']};border-radius:14px;padding:14px 18px;margin-bottom:12px'>
        <div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px'>
            <span style='font-weight:700;color:#0F172A'>🤖 AI Market Insights — {sym}</span>
            <span style='background:{consensus['color']}18;color:{consensus['color']};font-weight:700;font-size:.85rem;padding:4px 12px;border-radius:999px'>
                {consensus['rating']} ({consensus['bullish']} Bullish · {consensus['bearish']} Bearish)
            </span>
        </div>
        <div style='color:#475569;font-size:.89rem;margin-top:6px'>
            RSI(14) is <b>{rsi_latest:.1f}</b> · Annualized volatility <b>{vol_annual:.1%}</b> · 1Y return <b>{yr_ret:+.1%}</b> · 52W range <b>{cur}{lo52:,.2f} – {cur}{hi52:,.2f}</b>.
        </div>
    </div>
    """, unsafe_allow_html=True)

    tf = st.radio("Timeframe", ["1D (Intraday)", "1W", "1M", "3M", "6M", "1Y"], index=5, horizontal=True, label_visibility="collapsed", key="dash_tf")
    fig = go.Figure()
    if tf == "1D (Intraday)":
        try:
            intra = features.add_intraday_vwap(cached_intraday(sym, period="1d", interval="5m"))
            fig.add_scatter(x=intra.index, y=intra["Close"], name="Live 5m", line=dict(color=MINT, width=2.4), fill="tozeroy", fillcolor="rgba(24,119,242,0.08)")
            fig.add_scatter(x=intra.index, y=intra["vwap"], name="VWAP", line=dict(color="#F59E0B", width=1.6, dash="dot"))
        except Exception:
            t = a.tail(5)
            fig.add_scatter(x=t.index, y=t["Close"], name="Close", line=dict(color=MINT, width=2.4))
    elif tf == "1W":
        try:
            intra = features.add_intraday_vwap(cached_intraday(sym, period="5d", interval="15m"))
            fig.add_scatter(x=intra.index, y=intra["Close"], name="1W 15m", line=dict(color=MINT, width=2.2), fill="tozeroy", fillcolor="rgba(24,119,242,0.08)")
            fig.add_scatter(x=intra.index, y=intra["ema21"], name="EMA 21", line=dict(color=BLUE, width=1.4))
        except Exception:
            t = a.tail(10)
            fig.add_scatter(x=t.index, y=t["Close"], name="Close", line=dict(color=MINT, width=2.4))
    else:
        nb = {"1M": 22, "3M": 63, "6M": 126, "1Y": 252}[tf]
        t = a.tail(nb)
        fig.add_scatter(x=t.index, y=t["Close"], name="Close", line=dict(color=MINT, width=2.4), fill="tozeroy", fillcolor="rgba(24,119,242,0.08)")
        fig.add_scatter(x=t.index, y=t["sma20"], name="SMA 20", line=dict(color=BLUE, width=1.4))
        fig.add_scatter(x=t.index, y=t["ema20"], name="EMA 20", line=dict(color="#F59E0B", width=1.4, dash="dot"))
    st.plotly_chart(style(fig, 340), use_container_width=True)

    # Top Gainers & Top Losers across tracked stocks
    stock_quotes = [q for s, q in quotes_all.items() if s not in utils.MARKET_INDICES]
    if stock_quotes:
        qdf = pd.DataFrame(stock_quotes)
        qdf["Day %"] = qdf["change_pct"] * 100.0
        g1, g2 = st.columns(2)
        with g1:
            card("Top Gainers")
            top_g = qdf.sort_values("Day %", ascending=False).head(5)[["symbol", "company", "price", "Day %"]].copy()
            top_g.columns = ["Symbol", "Company", "Price", "Change %"]
            st.dataframe(top_g.style.format({"Price": "{:,.2f}", "Change %": "{:+.2f}%"}), use_container_width=True, hide_index=True)
        with g2:
            card("Top Losers")
            top_l = qdf.sort_values("Day %", ascending=True).head(5)[["symbol", "company", "price", "Day %"]].copy()
            top_l.columns = ["Symbol", "Company", "Price", "Change %"]
            st.dataframe(top_l.style.format({"Price": "{:,.2f}", "Change %": "{:+.2f}%"}), use_container_width=True, hide_index=True)

    # Bottom split: Portfolio Summary + Watchlist | Latest Financial Headlines & Sentiment
    b1, b2 = st.columns(2)
    uid = st.session_state.user["id"]
    with b1:
        card("Portfolio & Watchlist Summary")
        rows = db.holdings(uid)
        if rows:
            h_syms = sorted({x["symbol"] for x in rows})
            hq = cached_live_quotes(tuple(h_syms))
            valid = [x for x in rows if x["symbol"] in hq]
            if valid:
                v = portfolio.valuation(valid, hq)
                c_p1, c_p2, c_p3 = st.columns(3)
                c_p1.metric("Current Value", f"{v['value'].sum():,.2f}")
                c_p2.metric("Total P&L", f"{v['pnl'].sum():+,.2f}")
                c_p3.metric("Day P&L", f"{v['day_pnl'].sum():+,.2f}")
        else:
            st.info("No holdings added yet.")
            st.button("Open Portfolio & Holdings →", on_click=_go, args=("Portfolio & Holdings",), key="dash_pf_go")

        w_syms = db.watchlist(uid)
        if w_syms:
            wq = cached_live_quotes(tuple(w_syms))
            st.markdown("**Pinned Watchlist**")
            for ws in w_syms[:5]:
                q = wq.get(ws)
                if q:
                    clr = GREEN if q["change_pct"] >= 0 else RED
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #F1F5F9;font-size:.86rem'>"
                        f"<span><b>{ws}</b> · {utils.company_name_for(ws)}</span>"
                        f"<span><b>{utils.currency_for(ws)}{q['price']:,.2f}</b> <span style='color:{clr};font-weight:700'>({q['change_pct']:+.2%})</span></span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    with b2:
        card("Latest Headlines & Market Sentiment")
        use_fb = bool(ctx["settings"].get("use_finbert"))
        n = _scored_news(sym, use_finbert=use_fb, count=15)
        if n.empty:
            n = _scored_news(None, use_finbert=use_fb, count=15)
        if not n.empty:
            summ = sentiment.sentiment_summary(n)
            m1, m2, m3 = st.columns(3)
            m1.metric("🟢 Positive", f"{summ['positive_pct']:.0f}%")
            m2.metric("⚪ Neutral", f"{summ['neutral_pct']:.0f}%")
            m3.metric("🔴 Negative", f"{summ['negative_pct']:.0f}%")
            for _, r in n.head(4).iterrows():
                dot = "🟢" if r["label"] == "positive" else "🔴" if r["label"] == "negative" else "⚪"
                st.markdown(
                    f"<div style='font-size:.84rem;padding:5px 0;border-bottom:1px solid #F1F5F9'>{dot} <b>{r['headline']}</b>"
                    f"<br><span style='color:#94A3B8;font-size:.75rem'>{r.get('source', '')} · {str(r['published'])[:16]}</span></div>",
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------- 2. Live Markets
def live_markets_page(ctx):
    card("Live Markets", "Indian NSE stocks, international equities & global indices")
    tab_in, tab_us, tab_idx = st.tabs(["🇮🇳 Indian Stocks (NSE)", "🇺🇸 International Stocks", "📊 Market Indices"])

    def _render_group(sym_dict, key_prefix):
        quotes = cached_live_quotes(tuple(sym_dict.keys()))
        rows = []
        for sym, cname in sym_dict.items():
            q = quotes.get(sym)
            if not q:
                continue
            chg_pct = q["change_pct"] * 100.0
            trend = "Bullish ▲" if chg_pct > 0.25 else ("Bearish ▼" if chg_pct < -0.25 else "Flat •")
            rows.append({
                "Symbol": sym,
                "Company": cname,
                "Latest Price": q["price"],
                "Prev Close": q["prev_close"],
                "Change": q["change"],
                "Change %": chg_pct,
                "Open": q["open"],
                "Day High": q["high"],
                "Day Low": q["low"],
                "Volume": q["volume"],
                "Trend": trend,
                "Provider": q["provider"],
                "Status": q["status"],
                "Updated": str(q["as_of"])[:16],
            })
        if not rows:
            st.warning("No quotes available right now.")
            return
        df_m = pd.DataFrame(rows)
        st.dataframe(
            df_m.style.format({
                "Latest Price": "{:,.2f}", "Prev Close": "{:,.2f}",
                "Change": "{:+,.2f}", "Change %": "{:+.2f}%",
                "Open": "{:,.2f}", "Day High": "{:,.2f}", "Day Low": "{:,.2f}", "Volume": "{:,}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        c1, c2, c3 = st.columns([2, 1, 1])
        pick = c1.selectbox("Quick Action Symbol", list(sym_dict.keys()), key=f"{key_prefix}_pick")
        if c2.button("📈 Open Stock Analysis", key=f"{key_prefix}_go", use_container_width=True):
            st.session_state["active_symbol"] = pick
            _go("Stock Analysis")
            st.rerun()
        if c3.button("⭐ Add to Watchlist", key=f"{key_prefix}_wl", use_container_width=True):
            db.add_watchlist(st.session_state.user["id"], pick)
            st.success(f"Pinned {pick} to Watchlist.")

    with tab_in:
        _render_group(utils.INDIAN_STOCKS, "in")
    with tab_us:
        _render_group(utils.INTL_STOCKS, "us")
    with tab_idx:
        _render_group(utils.MARKET_INDICES, "idx")


# ---------------------------------------------------------------- 3. Stock Analysis
def stock_analysis_page(ctx):
    card("Stock Analysis", "Live Intraday VWAP, Short-Term Momentum & Long-Term Technicals")
    tag(ctx)
    df = ctx["df"]
    sym = ctx["symbol"]
    a = cached_indicators(df)
    cur = utils.currency_for(sym)

    tab_st, tab_lt = st.tabs([
        "⚡ Intraday & Short-Term Trends (1D / 1W / 1M)",
        "📊 Long-Term Historical Chart (3M – 3Y)",
    ])

    with tab_st:
        sig = features.short_term_signals(df)
        pivots = features.compute_pivot_points(df)

        c1, c2, c3 = st.columns(3)
        for col, lbl, key in [(c1, "DAILY (1-Day)", "daily"), (c2, "WEEKLY (5-Day)", "weekly"), (c3, "MONTHLY (21-Day)", "monthly")]:
            s = sig[key]
            with col:
                st.markdown(f"""
                <div class='card-box'>
                    <div style='display:flex;justify-content:space-between;align-items:center'>
                        <span style='font-size:.83rem;color:#64748B;font-weight:700'>{lbl}</span>
                        <span style='font-size:.83rem;font-weight:700'>{s['bias']}</span>
                    </div>
                    <div style='font-size:1.5rem;font-weight:800;color:#0F172A;margin:6px 0'>{s['return']:+.2%}</div>
                    <div style='font-size:.85rem;color:#475569'><b>Target:</b> {cur}{s['target']:,.2f}</div>
                    <div style='font-size:.78rem;color:#94A3B8;margin-top:3px'>Range: {cur}{s['range'][0]:,.2f} – {cur}{s['range'][1]:,.2f}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style='background:#F8FAFC;border:1px solid #E2E8F0;border-radius:12px;padding:12px 18px;margin-bottom:12px;display:flex;flex-wrap:wrap;justify-content:space-around;gap:10px;text-align:center'>
            <div><span style='color:#64748B;font-size:.8rem'>Support 2</span><br><b style='color:#DC2626'>{cur}{pivots['s2']:,.2f}</b></div>
            <div><span style='color:#64748B;font-size:.8rem'>Support 1</span><br><b style='color:#EA580C'>{cur}{pivots['s1']:,.2f}</b></div>
            <div><span style='color:#64748B;font-size:.8rem'>Pivot Point</span><br><b style='color:#1877F2'>{cur}{pivots['pivot']:,.2f}</b></div>
            <div><span style='color:#64748B;font-size:.8rem'>Resistance 1</span><br><b style='color:#16A34A'>{cur}{pivots['r1']:,.2f}</b></div>
            <div><span style='color:#64748B;font-size:.8rem'>Resistance 2</span><br><b style='color:#059669'>{cur}{pivots['r2']:,.2f}</b></div>
        </div>
        """, unsafe_allow_html=True)

        horizon = st.radio(
            "Resolution",
            ["Live Intraday (5m)", "Daily Swing (15 sessions)", "Weekly (30 sessions)", "Monthly (60 sessions)"],
            horizontal=True,
            key="sa_horizon",
        )
        if horizon == "Live Intraday (5m)":
            try:
                intra = features.add_intraday_vwap(cached_intraday(sym, period="1d", interval="5m"))
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.04)
                fig.add_trace(go.Candlestick(x=intra.index, open=intra["Open"], high=intra["High"], low=intra["Low"], close=intra["Close"],
                                               name="5m Live", increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
                fig.add_scatter(x=intra.index, y=intra["vwap"], name="Session VWAP", line=dict(color="#F59E0B", width=1.8), row=1, col=1)
                fig.add_scatter(x=intra.index, y=intra["ema9"], name="EMA 9", line=dict(color=BLUE, width=1.3), row=1, col=1)
                vcols = [GREEN if c >= o else RED for c, o in zip(intra["Close"], intra["Open"])]
                fig.add_bar(x=intra.index, y=intra["Volume"], name="Volume", marker_color=vcols, opacity=0.65, row=2, col=1)
                fig.update_layout(xaxis_rangeslider_visible=False)
                st.plotly_chart(style(fig, 520), use_container_width=True)
            except Exception as e:
                st.warning(f"Intraday feed unavailable ({e}); showing daily swing candles.")
                horizon = "Daily Swing (15 sessions)"

        if horizon != "Live Intraday (5m)":
            win = 15 if horizon.startswith("Daily") else (30 if horizon.startswith("Weekly") else 60)
            sub = a.tail(win)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.04)
            fig.add_trace(go.Candlestick(x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
                                           name="OHLC", increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
            fig.add_scatter(x=sub.index, y=sub["sma5"], name="SMA 5", line=dict(color=BLUE, width=1.4), row=1, col=1)
            fig.add_scatter(x=sub.index, y=sub["ema10"], name="EMA 10", line=dict(color="#F59E0B", width=1.4), row=1, col=1)
            fig.add_scatter(x=sub.index, y=sub["bb_upper"], name="BB Upper", line=dict(color="rgba(148,163,184,0.4)", width=1, dash="dash"), row=1, col=1, showlegend=False)
            fig.add_scatter(x=sub.index, y=sub["bb_lower"], name="Bollinger Bands", line=dict(color="rgba(148,163,184,0.4)", width=1, dash="dash"), fill="tonexty", fillcolor="rgba(203,213,225,0.12)", row=1, col=1)
            mcols = [GREEN if v >= 0 else RED for v in sub["macd_hist"]]
            fig.add_bar(x=sub.index, y=sub["macd_hist"], name="MACD Hist", marker_color=mcols, row=2, col=1)
            fig.update_layout(xaxis_rangeslider_visible=False)
            st.plotly_chart(style(fig, 520), use_container_width=True)

    with tab_lt:
        rng = st.select_slider("Range", ["3M", "6M", "1Y", "All"], value="1Y", key="sa_long_rng")
        long_df = a.tail({"3M": 63, "6M": 126, "1Y": 252, "All": len(a)}[rng])
        f = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
        f.add_trace(go.Candlestick(x=long_df.index, open=long_df["Open"], high=long_df["High"], low=long_df["Low"], close=long_df["Close"],
                                   name="OHLC", increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
        f.add_scatter(x=long_df.index, y=long_df["sma20"], name="SMA 20", line=dict(color=BLUE, width=1.3), row=1, col=1)
        f.add_scatter(x=long_df.index, y=long_df["ema20"], name="EMA 20", line=dict(color="#F59E0B", width=1.3), row=1, col=1)
        if len(long_df) >= 50:
            f.add_scatter(x=long_df.index, y=long_df["sma50"], name="SMA 50", line=dict(color="#8B5CF6", width=1.3, dash="dot"), row=1, col=1)
        if len(long_df) >= 200:
            f.add_scatter(x=long_df.index, y=long_df["sma200"], name="SMA 200", line=dict(color="#0F172A", width=1.3, dash="dash"), row=1, col=1)
        vcols = [GREEN if c >= o else RED for c, o in zip(long_df["Close"], long_df["Open"])]
        f.add_bar(x=long_df.index, y=long_df["Volume"], name="Volume", marker_color=vcols, opacity=0.6, row=2, col=1)
        f.add_scatter(x=long_df.index, y=long_df["rsi"], name="RSI (14)", line=dict(color=MINT), row=3, col=1)
        f.add_hline(y=70, line_dash="dot", line_color=RED, row=3, col=1)
        f.add_hline(y=30, line_dash="dot", line_color=GREEN, row=3, col=1)
        f.update_layout(xaxis_rangeslider_visible=False)
        st.plotly_chart(style(f, 600), use_container_width=True)


# ---------------------------------------------------------------- 4. AI Predictions (Hybrid + Models)
def ai_predictions_page(ctx):
    card("AI Predictions & Model Evaluation", "Chronological 80/20 evaluation across Baseline, Linear Regression, Random Forest & Hybrid Sentiment")
    tag(ctx)
    sym = ctx["symbol"]
    cur = utils.currency_for(sym)
    use_fb = bool(ctx["settings"].get("use_finbert"))

    if st.button("▶ Run AI Prediction & Model Benchmark", type="primary", use_container_width=True):
        with st.spinner("Training models and evaluating out-of-sample performance..."):
            df = ctx["df"]
            # Combine live news + backend historical news archive cleanly
            n_live = _scored_news(sym, use_finbert=use_fb, count=30)
            n_hist = data.load_backend_news(sym)
            if not n_hist.empty:
                n_hist = sentiment.classify(n_hist, use_finbert=use_fb)
            n_comb = pd.concat([n_live, n_hist], ignore_index=True).drop_duplicates(subset=["headline"]) if (not n_live.empty or not n_hist.empty) else pd.DataFrame()

            sent_series = sentiment.daily_sentiment(n_comb, df.index) if not n_comb.empty else pd.Series(0.0, index=df.index)
            avg_sent = float(n_live["score"].mean()) if not n_live.empty else (float(n_comb["score"].mean()) if not n_comb.empty else 0.0)

            d_price = models.build(df)
            d_hybrid = models.build(df, sent_series)

            res_naive = models.evaluate(d_price, models.FEATS, models.MODELS[0])
            res_lr = models.evaluate(d_price, models.FEATS, models.MODELS[1])
            res_rf = models.evaluate(d_price, models.FEATS, models.MODELS[2])
            res_hyb = models.evaluate(d_hybrid, models.FEATS + ["sentiment"], "Random Forest")

            fc_rf = models.forecast_next(df, "Random Forest")
            fc_lr = models.forecast_next(df, "Linear Regression")

            # Calibrated Hybrid next-session adjustment incorporating current news sentiment
            news_days = int((sent_series != 0).sum())
            if news_days >= 30:
                fc_hyb = models.forecast_next(df, "Random Forest", sentiment=sent_series, latest_sentiment=avg_sent)
            else:
                hyb_ret = fc_rf["pred_ret"] + (avg_sent * 0.0035)
                fc_hyb = dict(fc_rf, model="Hybrid (RF + News Sentiment)", pred_ret=hyb_ret,
                              pred_close=fc_rf["last_close"] * (1 + hyb_ret),
                              trend="Bullish" if hyb_ret > 0.0015 else ("Bearish" if hyb_ret < -0.0015 else "Neutral"))

            uid = st.session_state.user["id"]
            db.save_run(uid, sym, "Linear Regression", "price-only", res_lr, res_lr["train"][1])
            db.save_run(uid, sym, "Random Forest", "price-only", res_rf, res_rf["train"][1])
            db.save_run(uid, sym, "Random Forest", "hybrid", res_hyb, res_hyb["train"][1])

        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        trend_color = GREEN if fc_hyb["trend"] == "Bullish" else (RED if fc_hyb["trend"] == "Bearish" else MINT)

        st.markdown(f"""
        <div style='background:#FFFFFF;border:1px solid #E2E8F0;border-left:5px solid {trend_color};border-radius:14px;padding:16px 20px;margin:12px 0'>
            <div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px'>
                <div>
                    <span style='color:#64748B;font-size:.82rem;font-weight:700'>NEXT-SESSION HYBRID AI ESTIMATE · {now_ts}</span>
                    <div style='font-size:1.45rem;font-weight:800;color:#0F172A;margin-top:2px'>
                        Latest: {cur}{fc_rf['last_close']:,.2f} → Predicted: {cur}{fc_hyb['pred_close']:,.2f}
                        <span style='font-size:1.05rem;color:{trend_color}'>({fc_hyb['pred_ret']:+.2%})</span>
                    </div>
                    <div style='font-size:.84rem;color:#64748B;margin-top:3px'>
                        Model: <b>Random Forest + Sentiment</b> · 80% Uncertainty Band: <b>{cur}{fc_rf['low_close']:,.2f} – {cur}{fc_rf['high_close']:,.2f}</b> · Bullish Consensus: <b>{fc_rf['bull_prob']:.0%}</b>
                    </div>
                </div>
                <div style='background:{trend_color}18;color:{trend_color};font-weight:800;font-size:1.05rem;padding:10px 18px;border-radius:12px'>
                    {fc_hyb['trend']}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Model Comparison Table
        comp_df = pd.DataFrame([
            {"Model": "Baseline (Naive 0%)", "MAE": res_naive["mae"], "RMSE": res_naive["rmse"], "Direction Accuracy": np.nan, "Next Forecast": fc_rf["last_close"]},
            {"Model": "Linear Regression", "MAE": res_lr["mae"], "RMSE": res_lr["rmse"], "Direction Accuracy": res_lr["dir_acc"], "Next Forecast": fc_lr["pred_close"]},
            {"Model": "Random Forest (Price)", "MAE": res_rf["mae"], "RMSE": res_rf["rmse"], "Direction Accuracy": res_rf["dir_acc"], "Next Forecast": fc_rf["pred_close"]},
            {"Model": "Hybrid (RF + Sentiment)", "MAE": res_hyb["mae"], "RMSE": res_hyb["rmse"], "Direction Accuracy": res_hyb["dir_acc"], "Next Forecast": fc_hyb["pred_close"]},
        ])
        st.dataframe(
            comp_df.style.format({"MAE": "{:.4%}", "RMSE": "{:.4%}", "Direction Accuracy": "{:.1%}", "Next Forecast": "{:,.2f}"}, na_rep="—"),
            use_container_width=True,
            hide_index=True,
        )

        c1, c2 = st.columns([1.4, 1])
        with c1:
            f = go.Figure()
            f.add_scatter(x=res_rf["close"].index, y=res_rf["close"] * (1 + res_rf["actual"]), name="Actual Next-Day", line=dict(color=MINT, width=2))
            f.add_scatter(x=res_rf["close"].index, y=res_rf["close"] * (1 + res_rf["pred"]), name="RF Predicted", line=dict(color="#F59E0B", width=2, dash="dot"))
            f.update_layout(title="Actual vs Predicted Price (Unseen Test Split)")
            st.plotly_chart(style(f, 340), use_container_width=True)
        with c2:
            bar_f = go.Figure(go.Bar(
                x=["Baseline", "Linear Reg", "Random Forest", "Hybrid"],
                y=[res_naive["rmse"] * 100, res_lr["rmse"] * 100, res_rf["rmse"] * 100, res_hyb["rmse"] * 100],
                marker_color=["#94A3B8", BLUE, MINT, GREEN],
                text=[f"{x:.3%}" for x in (res_naive["rmse"], res_lr["rmse"], res_rf["rmse"], res_hyb["rmse"])],
                textposition="auto",
            ))
            bar_f.update_layout(title="Model RMSE % (Lower is Better)")
            st.plotly_chart(style(bar_f, 340), use_container_width=True)

        if res_rf.get("importances"):
            imp_s = pd.Series(res_rf["importances"]).sort_values()
            fi = go.Figure(go.Bar(x=imp_s.values * 100, y=imp_s.index, orientation="h", marker_color=MINT))
            fi.update_layout(title="Feature Importance Drivers (%)")
            st.plotly_chart(style(fi, 290), use_container_width=True)

        st.caption(
            f"Train: {res_rf['train'][0].date()} → {res_rf['train'][1].date()} · "
            f"Test: {res_rf['test'][0].date()} → {res_rf['test'][1].date()} ({res_rf['n_test']} days). "
            "Model predictions are statistical estimates for educational use, not investment guarantees."
        )

    runs_list = db.runs(st.session_state.user["id"])
    if runs_list:
        with st.expander("📜 Recent Saved Model Evaluation Runs"):
            rt = pd.DataFrame(runs_list).drop(columns=["id", "user_id"])
            st.dataframe(rt, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------- 5. Financial News
def financial_news_page(ctx):
    card("Financial News", "Live Yahoo Finance / Finnhub headlines & backend historical news archive")
    use_fb = bool(ctx["settings"].get("use_finbert"))

    c1, c2 = st.columns([1.4, 1])
    scope = c1.radio("News Scope", [f"Active Stock ({ctx['symbol']})", "All Tracked Markets"], horizontal=True, key="fn_scope")
    sent_filter = c2.selectbox("Filter Sentiment", ["All", "positive", "neutral", "negative"], key="fn_filter")

    target_sym = ctx["symbol"] if scope.startswith("Active") else None
    n = _scored_news(target_sym, use_finbert=use_fb, count=35)
    if n.empty:
        st.info(f"No headlines found for {ctx['symbol']}. Try switching to 'All Tracked Markets'.")
        return

    status_lbl = str(n["data_status"].iloc[0]) if "data_status" in n.columns else "News Feed"
    st.caption(f"Source status: **{status_lbl}** · Sentiment Engine: **{n['model'].iloc[0]}** · {len(n)} headlines")

    if sent_filter != "All":
        n = n[n["label"] == sent_filter]

    disp_cols = [c for c in ["published", "ticker", "company", "source", "headline", "label", "score", "confidence", "url"] if c in n.columns]
    disp = n.sort_values("published", ascending=False)[disp_cols].copy()
    disp.columns = [c.title() for c in disp.columns]
    col_cfg = {"Url": st.column_config.LinkColumn("Article Link", display_text="Open ↗")} if "Url" in disp.columns else None
    st.dataframe(disp, use_container_width=True, hide_index=True, column_config=col_cfg)


# ---------------------------------------------------------------- 6. Sentiment Analysis
def sentiment_analysis_page(ctx):
    card("AI Financial Sentiment Analysis", "FinBERT / Financial Lexicon scoring across live & backend historical headlines")
    use_fb = st.checkbox(
        "Enable FinBERT NLP (ProsusAI/finbert)",
        value=bool(ctx["settings"].get("use_finbert")),
        key="sa_use_finbert",
    )

    n_live = _scored_news(None, use_finbert=use_fb, count=30)
    n_sym = _scored_news(ctx["symbol"], use_finbert=use_fb, count=30)
    n_hist = data.load_backend_news()
    if not n_hist.empty:
        n_hist = sentiment.classify(n_hist, use_finbert=use_fb)

    combined = pd.concat([n_sym, n_live, n_hist], ignore_index=True)
    if combined.empty:
        st.info("No headlines available to score.")
        return
    combined = combined.drop_duplicates(subset=["ticker", "headline"]).reset_index(drop=True)

    if use_fb and combined["model"].iloc[0] != "FinBERT (ProsusAI/finbert)":
        st.info("FinBERT (`transformers` + `torch`) is not installed in this environment; using the Financial Lexicon Fallback model.")

    summ = sentiment.sentiment_summary(combined)
    st.caption(f"Active Model: **{combined['model'].iloc[0]}** · Total Analyzed: **{summ['total']}** headlines")

    k = st.columns(4)
    k[0].metric("🟢 Positive News", f"{summ['positive_pct']:.1f}%", f"{summ['positive']} articles", delta_color="off")
    k[1].metric("⚪ Neutral News", f"{summ['neutral_pct']:.1f}%", f"{summ['neutral']} articles", delta_color="off")
    k[2].metric("🔴 Negative News", f"{summ['negative_pct']:.1f}%", f"{summ['negative']} articles", delta_color="off")
    k[3].metric("Overall Sentiment Score", f"{summ['overall_score']:+.3f}")

    c1, c2 = st.columns([1, 1.5])
    with c1:
        dist = go.Figure(go.Pie(
            labels=["Positive", "Neutral", "Negative"],
            values=[summ["positive"], summ["neutral"], summ["negative"]],
            hole=0.58,
            marker_colors=[GREEN, "#94A3B8", RED],
        ))
        dist.update_layout(title="Sentiment Distribution")
        st.plotly_chart(style(dist, 300), use_container_width=True)

    with c2:
        # Daily sentiment trend for active stock or combined market
        sub_sym = combined[combined["ticker"] == ctx["symbol"]]
        trend_src = sub_sym if len(sub_sym) >= 3 else combined
        ds = sentiment.daily_sentiment(trend_src, ctx["df"].index).tail(90)
        tf = go.Figure(go.Scatter(x=ds.index, y=ds.values, name="Daily Sentiment", line=dict(color=MINT, width=2), fill="tozeroy", fillcolor="rgba(24,119,242,0.1)"))
        tf.update_layout(title=f"Daily Sentiment Trend ({ctx['symbol'] if len(sub_sym) >= 3 else 'All Markets'})")
        st.plotly_chart(style(tf, 300), use_container_width=True)

    if not summ["company_table"].empty:
        card("Company-Wise Sentiment Breakdown")
        st.dataframe(summ["company_table"], use_container_width=True, hide_index=True)

    # Sentiment Impact on Active Stock Trend
    if not sub_sym.empty:
        sym_score = float(sub_sym["score"].mean())
        ret_5d = float(ctx["df"]["Close"].iloc[-1] / ctx["df"]["Close"].iloc[-6] - 1) if len(ctx["df"]) >= 6 else 0.0
        aligned = (sym_score > 0 and ret_5d > 0) or (sym_score < 0 and ret_5d < 0)
        st.info(
            f"**Sentiment Impact on {ctx['symbol']}**: Average headline score is **{sym_score:+.2f}** across {len(sub_sym)} articles, "
            f"while 5-day price return is **{ret_5d:+.2%}** ({'aligned' if aligned else 'divergent'} short-term momentum)."
        )


# ---------------------------------------------------------------- 7. Portfolio & Holdings
def _render_portfolio_board(uid):
    rows = db.holdings(uid)
    if not rows:
        st.info("Your portfolio is empty. Add your first holding using the form above.")
        return

    syms = sorted({x["symbol"] for x in rows})
    quotes = cached_live_quotes(tuple(syms))
    missing = [s for s in syms if s not in quotes]
    if missing:
        st.warning(f"Market prices unavailable for: {', '.join(missing)}")

    valid_rows = [x for x in rows if x["symbol"] in quotes]
    if not valid_rows:
        return

    v = portfolio.valuation(valid_rows, quotes)
    tot_inv = float(v["invested"].sum())
    tot_val = float(v["value"].sum())
    tot_pnl = float(v["pnl"].sum())
    tot_ret_pct = (tot_pnl / tot_inv * 100.0) if tot_inv > 0 else 0.0
    day_pnl = float(v["day_pnl"].sum())
    prev_val = tot_val - day_pnl
    day_pct = (day_pnl / prev_val * 100.0) if prev_val > 0 else 0.0

    best = v.loc[v["pnl_pct"].idxmax()]
    worst = v.loc[v["pnl_pct"].idxmin()]
    live_cnt = sum(1 for s in syms if "Live" in str(quotes[s].get("status", "")))
    st.caption(
        f"{'🟢 Live Provider Quotes' if live_cnt == len(syms) else '📂 Mixed / Historical CSV Fallback'} · "
        f"Updated: **{datetime.now().strftime('%H:%M:%S')}** · Total Holdings: **{len(v)}**"
    )

    k1 = st.columns(4)
    k1[0].metric("Total Investment", f"{tot_inv:,.2f}")
    k1[1].metric("Current Portfolio Value", f"{tot_val:,.2f}", f"{tot_ret_pct:+.2f}%")
    k1[2].metric("Total Profit / Loss", f"{tot_pnl:+,.2f}", f"{tot_ret_pct:+.2f}%")
    k1[3].metric("Daily Profit / Loss", f"{day_pnl:+,.2f}", f"{day_pct:+.2f}%")

    k2 = st.columns(3)
    k2[0].metric("Best Performing Stock", f"{best['symbol']}", f"{best['pnl_pct']:+.2f}%")
    k2[1].metric("Worst Performing Stock", f"{worst['symbol']}", f"{worst['pnl_pct']:+.2f}%")
    k2[2].metric("Total Holdings", f"{len(v)} positions")

    # Live Holdings Table (all 11 required columns)
    tbl = v[[
        "company_name", "symbol", "quantity", "buy_price", "price",
        "invested", "value", "day_pnl", "pnl", "pnl_pct", "weight",
    ]].copy()
    tbl.columns = [
        "Company", "Symbol", "Quantity", "Average buy price", "Current price",
        "Invested value", "Current value", "Day P&L", "Total P&L", "Return %", "Portfolio weight",
    ]
    st.dataframe(
        tbl.style.format({
            "Quantity": "{:,.2f}",
            "Average buy price": "{:,.2f}",
            "Current price": "{:,.2f}",
            "Invested value": "{:,.2f}",
            "Current value": "{:,.2f}",
            "Day P&L": "{:+,.2f}",
            "Total P&L": "{:+,.2f}",
            "Return %": "{:+.2f}%",
            "Portfolio weight": "{:.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # Visualizations (6 charts)
    c1, c2 = st.columns(2)
    with c1:
        pie = go.Figure(go.Pie(labels=v["symbol"], values=v["value"], hole=0.55, marker_colors=PALETTE))
        pie.update_layout(title="Portfolio Allocation")
        st.plotly_chart(style(pie, 320), use_container_width=True)
    with c2:
        ivc = go.Figure()
        ivc.add_bar(x=v["symbol"], y=v["invested"], name="Invested", marker_color="#94A3B8")
        ivc.add_bar(x=v["symbol"], y=v["value"], name="Current Value", marker_color=MINT)
        ivc.update_layout(title="Investment vs Current Value", barmode="group")
        st.plotly_chart(style(ivc, 320), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        pnl_cols = [GREEN if x >= 0 else RED for x in v["pnl"]]
        spnl = go.Figure(go.Bar(x=v["symbol"], y=v["pnl"], marker_color=pnl_cols, text=[f"{x:+,.0f}" for x in v["pnl"]], textposition="auto"))
        spnl.update_layout(title="Stock-Wise Total Profit / Loss")
        st.plotly_chart(style(spnl, 310), use_container_width=True)
    with c4:
        dpnl_cols = [GREEN if x >= 0 else RED for x in v["day_pnl"]]
        dp = go.Figure(go.Bar(x=v["symbol"], y=v["day_pnl"], marker_color=dpnl_cols, text=[f"{x:+,.0f}" for x in v["day_pnl"]], textposition="auto"))
        dp.update_layout(title="Today's Day P&L by Stock")
        st.plotly_chart(style(dp, 310), use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        tm = go.Figure(go.Treemap(
            labels=list(v["symbol"]),
            parents=[""] * len(v),
            values=list(v["value"]),
            marker_colors=PALETTE[:len(v)],
            textinfo="label+percent root",
        ))
        tm.update_layout(title="Portfolio Diversification Treemap")
        st.plotly_chart(style(tm, 310), use_container_width=True)
    with c6:
        b_opts = {"NIFTY 50 (^NSEI)": "^NSEI", "S&P 500 (^GSPC)": "^GSPC", "NASDAQ (^IXIC)": "^IXIC"}
        b_lbl = st.selectbox("Benchmark Index", list(b_opts.keys()), index=0, key="pf_bench_sel")
        b_sym = b_opts[b_lbl]
        hist = cached_batch_history(tuple(syms + [b_sym]), period="1y")
        pf_closes = {s: hist[s] for s in syms if s in hist}
        qty_map = {}
        for x in valid_rows:
            qty_map[x["symbol"]] = qty_map.get(x["symbol"], 0.0) + float(x["quantity"])
        if pf_closes:
            try:
                rp = portfolio.risk(pf_closes, qty_map)
                fb = go.Figure()
                fb.add_scatter(x=rp["curve"].index, y=(rp["curve"] - 1) * 100, name="Portfolio %", line=dict(color=MINT, width=2.2))
                if b_sym in hist:
                    bs = hist[b_sym].reindex(rp["curve"].index).ffill().dropna()
                    if not bs.empty:
                        fb.add_scatter(x=bs.index, y=(bs / bs.iloc[0] - 1) * 100, name=b_lbl, line=dict(color="#94A3B8", width=1.8, dash="dash"))
                fb.update_layout(title="Portfolio vs Benchmark (1Y %)")
                st.plotly_chart(style(fb, 270), use_container_width=True)
            except Exception:
                st.caption("Insufficient overlapping history for benchmark chart (need >= 30 days).")


def portfolio_page(ctx):
    card("Live Portfolio & Holdings", "Manage multiple Indian & international stocks with live P&L and benchmark tracking")
    uid = st.session_state.user["id"]

    # Add Holding Form — ALL number_inputs use explicit keyword arguments!
    with st.expander("➕ Add New Stock Holding", expanded=True):
        c_top = st.columns([2, 2])
        preset_opts = ["Custom Symbol..."] + list(utils.INDIAN_STOCKS.keys()) + list(utils.INTL_STOCKS.keys())
        sel_preset = c_top[0].selectbox("Select Stock (Indian / International)", preset_opts, index=1, key="pf_add_preset")
        default_sym = ctx["symbol"] if sel_preset == "Custom Symbol..." else sel_preset
        sym_in = c_top[1].text_input("Stock Symbol", value=default_sym, key="pf_add_sym").strip().upper()

        live_q = cached_live_quotes((sym_in,)) if sym_in else {}
        suggested_px = float(live_q[sym_in]["price"]) if sym_in in live_q else 100.0
        default_cname = utils.company_name_for(sym_in)

        with st.form("add_holding_form", clear_on_submit=True):
            fc = st.columns([2.0, 1.0, 1.2, 1.2])
            cname_in = fc[0].text_input("Company Name", value=default_cname, key="pf_form_cname")
            qty_in = fc[1].number_input("Quantity", min_value=0.01, value=1.0, step=1.0, key="pf_form_qty")
            buy_in = fc[2].number_input("Average Purchase Price", min_value=0.0, value=round(suggested_px, 2), step=1.0, key="pf_form_buy")
            date_in = fc[3].date_input("Purchase Date", key="pf_form_date")

            inv_amt = qty_in * buy_in
            b1, b2 = st.columns([2.5, 1])
            b1.caption(f"Calculated Investment Amount: **{utils.currency_for(sym_in)}{inv_amt:,.2f}** (Current Market Price: {utils.currency_for(sym_in)}{suggested_px:,.2f})")
            if b2.form_submit_button("➕ Add to Portfolio", use_container_width=True):
                try:
                    db.add_holding(uid, sym_in, qty_in, buy_in, str(date_in), company_name=cname_in)
                    st.success(f"Added {qty_in:g} shares of {sym_in} ({cname_in}).")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

    c_bar1, c_bar2 = st.columns([3.5, 1])
    if c_bar2.button("🔄 Refresh Live Prices", use_container_width=True, key="pf_refresh_btn"):
        cached_live_quotes.clear()
        cached_batch_history.clear()
        st.rerun()

    refresh_sec = int(ctx["settings"].get("refresh_seconds") or 0)
    if refresh_sec > 0:
        @st.fragment(run_every=refresh_sec)
        def _auto_pf():
            _render_portfolio_board(uid)
        _auto_pf()
    else:
        _render_portfolio_board(uid)

    rows = db.holdings(uid)
    if rows:
        with st.expander("✏️ Edit or Delete Saved Holdings"):
            for x in rows:
                ec = st.columns([2.2, 1.0, 1.1, 0.9, 0.9])
                ec[0].markdown(f"**{x['symbol']}** — {x['company_name']}<br><span style='color:#94A3B8;font-size:.78rem'>Bought: {x['buy_date'] or 'N/A'}</span>", unsafe_allow_html=True)
                nq = ec[1].number_input("Qty", min_value=0.01, value=float(x["quantity"]), step=1.0, key=f"edit_q_{x['id']}")
                np_ = ec[2].number_input("Buy Price", min_value=0.0, value=float(x["buy_price"]), step=1.0, key=f"edit_p_{x['id']}")
                if ec[3].button("Save", key=f"save_h_{x['id']}", use_container_width=True):
                    try:
                        db.update_holding(x["id"], uid, nq, np_)
                        st.success("Updated")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
                if ec[4].button("Delete", key=f"del_h_{x['id']}", use_container_width=True):
                    db.delete_holding(x["id"], uid)
                    st.rerun()


# ---------------------------------------------------------------- 8. Portfolio Risk Analysis
def risk_page(ctx):
    card("Portfolio Risk Analysis", "Historical VaR, Maximum Drawdown, Sharpe Ratio, Correlation & Concentration (Historical measures only)")
    rows = db.holdings(st.session_state.user["id"])
    if not rows:
        st.info("Add holdings on the **Portfolio & Holdings** page first.")
        return

    conf = st.selectbox("VaR Confidence Level", [0.90, 0.95, 0.99], index=1, format_func=lambda x: f"{x:.0%}", key="risk_conf")
    syms = sorted({x["symbol"] for x in rows})
    hist = cached_batch_history(tuple(syms), period="1y")

    closes, qty = {}, {}
    for x in rows:
        s = x["symbol"]
        if s in hist:
            closes[s] = hist[s]
            qty[s] = qty.get(s, 0.0) + float(x["quantity"])
        else:
            st.warning(f"Skipping {s}: historical data unavailable.")

    if not closes:
        return
    try:
        r = portfolio.risk(closes, qty, conf)
    except ValueError as e:
        st.error(str(e))
        return

    k = st.columns(5)
    k[0].metric("Annualized Volatility", f"{r['vol']:.1%}")
    k[1].metric("Sharpe Ratio", f"{r['sharpe']:.2f}")
    k[2].metric("Max Drawdown", f"{r['mdd']:.1%}")
    k[3].metric(f"Historical VaR ({conf:.0%})", f"{r['var']:.2%}")
    k[4].metric("Concentration (HHI)", f"{r['hhi']:.2f}")

    st.caption(
        f"Historical window: {r['start'].date()} → {r['end'].date()} ({r['days']} daily returns). "
        "VaR and Maximum Drawdown are historical risk measures, not guaranteed future-loss predictions."
    )

    c1, c2 = st.columns(2)
    with c1:
        w_df = pd.DataFrame({"Symbol": r["weights"].index, "Weight %": r["weights"].values * 100.0})
        fig_w = go.Figure(go.Bar(x=w_df["Symbol"], y=w_df["Weight %"], marker_color=MINT, text=[f"{x:.1f}%" for x in w_df["Weight %"]], textposition="auto"))
        fig_w.update_layout(title="Individual Holding Weights (%)")
        st.plotly_chart(style(fig_w, 320), use_container_width=True)
    with c2:
        g = go.Figure(go.Scatter(x=r["curve"].index, y=r["curve"].values, line=dict(color=MINT, width=2.2)))
        g.update_layout(title="Portfolio Growth of 1 Unit")
        st.plotly_chart(style(g, 320), use_container_width=True)

    if len(r["corr"]) > 1:
        h = go.Figure(go.Heatmap(z=r["corr"].values, x=r["corr"].columns, y=r["corr"].index, colorscale="RdYlGn", zmin=-1, zmax=1))
        h.update_layout(title="Holdings Return Correlation Matrix")
        st.plotly_chart(style(h, 320), use_container_width=True)


# ---------------------------------------------------------------- 9. Mutual Funds
def mutual_funds_page(ctx):
    card("Mutual Funds Analytics", "Indian AMFI schemes, historical NAVs, category comparison, SIP & Lump-Sum calculators")
    perf_df = mutual_funds.load_performance_summary()
    dir_df = mutual_funds.load_scheme_directory()

    tab_ov, tab_nav, tab_calc = st.tabs(["📊 Top Funds & Category Comparison", "📈 Historical NAV Explorer", "🧮 SIP & Lump-Sum Calculators"])

    with tab_ov:
        if perf_df.empty:
            st.info("No mutual fund performance dataset found.")
        else:
            src_lbl = str(perf_df["source"].iloc[0]) if "source" in perf_df.columns else "AMFI India"
            nav_dt = str(perf_df["nav_date"].max()) if "nav_date" in perf_df.columns else ""
            st.caption(f"Data Source: **{src_lbl}** · Latest NAV Date: **{nav_dt}**")

            c1, c2 = st.columns([1.2, 1.5])
            period_map = {"1 Month": "ret_1m", "3 Months": "ret_3m", "6 Months": "ret_6m", "1 Year (CAGR)": "ret_1y", "3 Years (CAGR)": "ret_3y", "5 Years (CAGR)": "ret_5y"}
            sel_p = c1.selectbox("Rank Top Funds by Period", list(period_map.keys()), index=4, key="mf_rank_period")
            p_col = period_map[sel_p]

            cats = ["All Categories"] + sorted(perf_df["category"].dropna().unique().tolist())
            sel_cat = c2.selectbox("Filter by Category", cats, index=0, key="mf_cat_filter")

            fdf = perf_df if sel_cat == "All Categories" else perf_df[perf_df["category"] == sel_cat]
            disp = fdf[[
                "scheme_code", "scheme_name", "amc", "category", "plan", "option",
                "latest_nav", "nav_date", "ret_1m", "ret_3m", "ret_6m", "ret_1y", "ret_3y", "ret_5y",
                "volatility_pct", "risk_category", "benchmark", "expense_ratio",
            ]].sort_values(p_col, ascending=False)
            disp.columns = [
                "Code", "Scheme Name", "AMC", "Category", "Plan", "Option",
                "Latest NAV", "NAV Date", "1M %", "3M %", "6M %", "1Y %", "3Y %", "5Y %",
                "Volatility %", "Risk", "Benchmark", "Expense Ratio",
            ]
            st.dataframe(
                disp.style.format({
                    "Latest NAV": "{:,.4f}", "1M %": "{:+.2f}%", "3M %": "{:+.2f}%",
                    "6M %": "{:+.2f}%", "1Y %": "{:+.2f}%", "3Y %": "{:+.2f}%", "5Y %": "{:+.2f}%",
                    "Volatility %": "{:.2f}%",
                }, na_rep="—"),
                use_container_width=True,
                hide_index=True,
            )

            g1, g2 = st.columns(2)
            with g1:
                top_f = fdf.dropna(subset=[p_col]).sort_values(p_col, ascending=False).head(8)
                fig_t = go.Figure(go.Bar(
                    x=top_f[p_col],
                    y=top_f["scheme_name"].str.slice(0, 32),
                    orientation="h",
                    marker_color=MINT,
                    text=[f"{v:+.1f}%" for v in top_f[p_col]],
                    textposition="auto",
                ))
                fig_t.update_layout(title=f"Top Performing Funds ({sel_p})")
                fig_t.update_yaxes(autorange="reversed")
                st.plotly_chart(style(fig_t, 340), use_container_width=True)
            with g2:
                rv = fdf.dropna(subset=["volatility_pct", "ret_3y"])
                if not rv.empty:
                    fig_rv = go.Figure(go.Scatter(
                        x=rv["volatility_pct"],
                        y=rv["ret_3y"],
                        mode="markers+text",
                        text=rv["scheme_name"].str.split().str[:2].str.join(" "),
                        textposition="top center",
                        marker=dict(size=12, color=MINT, opacity=0.85),
                    ))
                    fig_rv.update_layout(title="Risk (Volatility %) vs 3Y CAGR Return (%)", xaxis_title="Annualized Volatility %", yaxis_title="3Y Return %")
                    st.plotly_chart(style(fig_rv, 340), use_container_width=True)

            # Category comparison
            cat_grp = perf_df.groupby("category")[["ret_1y", "ret_3y", "ret_5y"]].mean().round(2).reset_index()
            if not cat_grp.empty:
                fig_c = go.Figure()
                fig_c.add_bar(x=cat_grp["category"], y=cat_grp["ret_1y"], name="1Y Avg %", marker_color=BLUE)
                fig_c.add_bar(x=cat_grp["category"], y=cat_grp["ret_3y"], name="3Y Avg %", marker_color=MINT)
                fig_c.add_bar(x=cat_grp["category"], y=cat_grp["ret_5y"], name="5Y Avg %", marker_color=GREEN)
                fig_c.update_layout(title="Category-Wise Average Returns (%)", barmode="group")
                st.plotly_chart(style(fig_c, 320), use_container_width=True)

    with tab_nav:
        scheme_map = {}
        if not perf_df.empty:
            for _, r in perf_df.iterrows():
                scheme_map[f"{r['scheme_name']} ({r['scheme_code']})"] = str(r["scheme_code"])
        if not dir_df.empty:
            for _, r in dir_df.head(200).iterrows():
                lbl = f"{r['scheme_name']} ({r['scheme_code']})"
                if lbl not in scheme_map:
                    scheme_map[lbl] = str(r["scheme_code"])

        sel_schemes = st.multiselect(
            "Select Mutual Funds to Compare NAV History",
            options=list(scheme_map.keys()),
            default=list(scheme_map.keys())[:2],
            key="mf_nav_compare",
        )
        if sel_schemes:
            fig_nav = go.Figure()
            norm = st.checkbox("Normalize to 100 for fair comparison", value=(len(sel_schemes) > 1), key="mf_norm_nav")
            for idx_i, lbl in enumerate(sel_schemes[:5]):
                code = scheme_map[lbl]
                pkg = cached_mf_history(code)
                hdf = pkg["history"]
                if hdf.empty:
                    continue
                y_vals = (hdf["nav"] / hdf["nav"].iloc[0] * 100.0) if norm else hdf["nav"]
                fig_nav.add_scatter(x=hdf["date"], y=y_vals, name=lbl.split("(")[0][:34], line=dict(color=PALETTE[idx_i % len(PALETTE)], width=2))
                st.caption(f"**{lbl}** · Latest NAV: **₹{hdf['nav'].iloc[-1]:,.4f}** ({hdf['date'].iloc[-1].date()}) · Source: *{pkg['source']}*")
            fig_nav.update_layout(title="Mutual Fund NAV Performance History")
            st.plotly_chart(style(fig_nav, 380), use_container_width=True)

    with tab_calc:
        cc1, cc2 = st.columns(2)
        with cc1:
            card("SIP Calculator", "Systematic monthly investment projection")
            sip_amt = st.number_input("Monthly SIP Amount (₹)", min_value=500.0, value=10000.0, step=500.0, key="mf_sip_amt")
            sip_ret = st.number_input("Expected Annual Return (%)", min_value=1.0, max_value=35.0, value=12.0, step=0.5, key="mf_sip_ret")
            sip_yrs = st.number_input("Investment Duration (Years)", min_value=1, max_value=40, value=10, step=1, key="mf_sip_yrs")
            sip_res = mutual_funds.calculate_sip(sip_amt, sip_ret, sip_yrs)
            m1, m2, m3 = st.columns(3)
            m1.metric("Invested", f"₹{sip_res['invested']:,.0f}")
            m2.metric("Est. Returns", f"₹{sip_res['wealth_gain']:,.0f}")
            m3.metric("Total Value", f"₹{sip_res['maturity_value']:,.0f}")
            fig_sip = go.Figure()
            sch = sip_res["schedule"]
            fig_sip.add_scatter(x=sch["Year"], y=sch["Invested (₹)"], name="Invested", line=dict(color="#94A3B8", dash="dash"))
            fig_sip.add_scatter(x=sch["Year"], y=sch["Projected Value (₹)"], name="Projected Value", line=dict(color=GREEN, width=2.4), fill="tonexty", fillcolor="rgba(22,163,74,0.1)")
            fig_sip.update_layout(title="SIP Wealth Growth", xaxis_title="Years")
            st.plotly_chart(style(fig_sip, 290), use_container_width=True)

        with cc2:
            card("Lump-Sum Calculator", "One-time investment compound growth")
            ls_amt = st.number_input("Lump-Sum Investment (₹)", min_value=1000.0, value=100000.0, step=5000.0, key="mf_ls_amt")
            ls_ret = st.number_input("Expected Annual Return (%)", min_value=1.0, max_value=35.0, value=12.0, step=0.5, key="mf_ls_ret")
            ls_yrs = st.number_input("Duration (Years)", min_value=1, max_value=40, value=10, step=1, key="mf_ls_yrs")
            ls_res = mutual_funds.calculate_lumpsum(ls_amt, ls_ret, ls_yrs)
            m1, m2, m3 = st.columns(3)
            m1.metric("Invested", f"₹{ls_res['invested']:,.0f}")
            m2.metric("Est. Returns", f"₹{ls_res['wealth_gain']:,.0f}")
            m3.metric("Total Value", f"₹{ls_res['maturity_value']:,.0f}")
            fig_ls = go.Figure()
            lsch = ls_res["schedule"]
            fig_ls.add_scatter(x=lsch["Year"], y=lsch["Invested (₹)"], name="Principal", line=dict(color="#94A3B8", dash="dash"))
            fig_ls.add_scatter(x=lsch["Year"], y=lsch["Projected Value (₹)"], name="Projected Value", line=dict(color=MINT, width=2.4), fill="tonexty", fillcolor="rgba(24,119,242,0.1)")
            fig_ls.update_layout(title="Lump-Sum Wealth Growth", xaxis_title="Years")
            st.plotly_chart(style(fig_ls, 290), use_container_width=True)


# ---------------------------------------------------------------- 10. IPO Tracker
def ipo_tracker_page(ctx):
    card("Indian IPO Tracker & Analytics", "Live & verified NSE India IPO schedule, subscription status, price band & listing performance")
    pkg = cached_ipos()
    df = pkg["df"]
    if df.empty:
        st.info("No IPO records currently available.")
        return

    status_badge = "🟢 Live NSE Feed" if pkg["is_live"] else "📂 Verified NSE Archive"
    st.caption(f"{status_badge} · Source: **{pkg['source']}** · Last Verified: **{pkg['updated_at']}**")

    cnt = df["status"].value_counts()
    k = st.columns(4)
    k[0].metric("Open IPOs", int(cnt.get("Open", 0)))
    k[1].metric("Upcoming IPOs", int(cnt.get("Upcoming", 0)))
    k[2].metric("Closed IPOs", int(cnt.get("Closed", 0)))
    k[3].metric("Listed IPOs", int(cnt.get("Listed", 0)))

    status_opts = ["All"] + sorted(df["status"].unique().tolist())
    sel_st = st.radio("Filter IPO Status", status_opts, horizontal=True, key="ipo_status_filter")
    view_df = df if sel_st == "All" else df[df["status"] == sel_st]

    disp = view_df[[
        "company_name", "symbol", "status", "open_date", "close_date",
        "price_band", "lot_size", "issue_size", "subscription_x",
        "listing_date", "listing_price_num", "listing_gain_pct",
    ]].copy()
    disp.columns = [
        "Company Name", "Symbol", "Status", "Open Date", "Close Date",
        "Price Band", "Lot Size", "Issue Size (Shares)", "Subscription (x)",
        "Listing Date", "Listing Price", "Listing Gain %",
    ]
    st.dataframe(
        disp.style.format({
            "Subscription (x)": "{:.2f}x",
            "Listing Price": "{:,.2f}",
            "Listing Gain %": "{:+.2f}%",
        }, na_rep="—"),
        use_container_width=True,
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        sub_df = df.dropna(subset=["subscription_x"]).sort_values("subscription_x", ascending=False).head(10)
        if not sub_df.empty:
            fig_s = go.Figure(go.Bar(
                x=sub_df["subscription_x"],
                y=sub_df["company_name"].str.slice(0, 28),
                orientation="h",
                marker_color=MINT,
                text=[f"{v:.2f}x" for v in sub_df["subscription_x"]],
                textposition="auto",
            ))
            fig_s.update_layout(title="IPO Subscription Demand (Times Subscribed)")
            fig_s.update_yaxes(autorange="reversed")
            st.plotly_chart(style(fig_s, 330), use_container_width=True)
        else:
            st.info("No active subscription multiples reported in the current feed.")

    with c2:
        lst_df = df.dropna(subset=["listing_price_num"]).head(15)
        if not lst_df.empty:
            fig_l = go.Figure(go.Bar(
                x=lst_df["symbol"],
                y=lst_df["listing_price_num"],
                marker_color=GREEN,
                text=[f"₹{v:,.0f}" for v in lst_df["listing_price_num"]],
                textposition="auto",
            ))
            fig_l.update_layout(title="Recently Listed IPO Issue / Listing Prices (₹)")
            st.plotly_chart(style(fig_l, 330), use_container_width=True)


# ---------------------------------------------------------------- 11. Watchlist
def watchlist_page(ctx):
    card("Watchlist", "Track your favorite Indian & international stocks in real time")
    uid = st.session_state.user["id"]

    with st.form("wl_add_form", clear_on_submit=True):
        c1, c2 = st.columns([3, 1])
        all_opts = list(utils.INDIAN_STOCKS.keys()) + list(utils.INTL_STOCKS.keys()) + list(utils.MARKET_INDICES.keys())
        sym_pick = c1.selectbox("Choose Stock to Pin", all_opts, key="wl_page_pick")
        if c2.form_submit_button("⭐ Pin to Watchlist", use_container_width=True):
            db.add_watchlist(uid, sym_pick)
            st.success(f"Added {sym_pick} to Watchlist.")
            st.rerun()

    syms = db.watchlist(uid)
    if not syms:
        st.info("Your watchlist is empty. Select a stock above to pin it.")
        return

    quotes = cached_live_quotes(tuple(syms))
    for sym in syms:
        q = quotes.get(sym)
        c1, c2, c3, c4, c5 = st.columns([2.2, 1.4, 1.4, 1.2, 0.8])
        c1.markdown(f"**{sym}** — {utils.company_name_for(sym)}")
        if q:
            cur = utils.currency_for(sym)
            clr = GREEN if q["change_pct"] >= 0 else RED
            c2.markdown(f"**{cur}{q['price']:,.2f}** <span style='color:{clr};font-weight:700'>({q['change_pct']:+.2%})</span>", unsafe_allow_html=True)
            c3.caption(f"H: {q['high']:,.2f} · L: {q['low']:,.2f}")
        else:
            c2.caption("Unavailable")
        if c4.button("📈 Analyze", key=f"wl_an_{sym}", use_container_width=True):
            st.session_state["active_symbol"] = sym
            _go("Stock Analysis")
            st.rerun()
        if c5.button("🗑️", key=f"wl_rm_{sym}", use_container_width=True):
            db.delete_watchlist(uid, sym)
            st.rerun()


# ---------------------------------------------------------------- 12. Settings
def settings_page(ctx):
    card("Application Settings", "Configure auto-refresh interval, sentiment engine & inspect backend data sources")
    uid = st.session_state.user["id"]
    cur_set = db.get_settings(uid)

    refresh_opts = {0: "Manual only (Off)", 30: "Every 30 seconds", 60: "Every 60 seconds", 120: "Every 2 minutes", 300: "Every 5 minutes"}
    cur_ref = int(cur_set.get("refresh_seconds", 120))
    if cur_ref not in refresh_opts:
        cur_ref = 120

    with st.form("settings_form"):
        r_sec = st.selectbox(
            "Live Market & Portfolio Auto-Refresh",
            list(refresh_opts.keys()),
            index=list(refresh_opts.keys()).index(cur_ref),
            format_func=lambda x: refresh_opts[x],
            key="set_refresh",
        )
        d_mkt = st.selectbox(
            "Default Market Focus",
            ["All", "India (NSE)", "US / Global"],
            index=["All", "India (NSE)", "US / Global"].index(cur_set.get("default_market", "All")) if cur_set.get("default_market") in ("All", "India (NSE)", "US / Global") else 0,
            key="set_market",
        )
        u_fb = st.checkbox("Use FinBERT NLP by default (falls back to Financial Lexicon if PyTorch/Transformers not installed)", value=bool(cur_set.get("use_finbert")), key="set_fb")
        if st.form_submit_button("💾 Save Settings", type="primary"):
            db.save_settings(uid, r_sec, d_mkt, u_fb)
            st.success("Settings saved to SQLite.")
            st.rerun()

    card("Backend Dataset Inventory & Attribution", "Managed internally under data/ for offline resilience & historical backtesting")
    attr = data.load_market_attribution()
    if not attr.empty:
        st.dataframe(attr, use_container_width=True, hide_index=True)
    finnhub_status = "Configured via .env" if utils.get_env("FINNHUB_API_KEY") else "Not configured (Yahoo Finance live news active)"
    st.caption(f"Finnhub News API: **{finnhub_status}** · Market CSVs: **{len(data.discover_market_csvs())} files**")
