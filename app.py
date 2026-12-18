"""StockFusion AI — Hybrid Stock Trend Prediction, News Sentiment & Portfolio Risk Intelligence.
Run with: streamlit run app.py"""
import streamlit as st
from core import db, utils
import views

st.set_page_config(page_title="StockFusion AI", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

LOGO = (
    "<svg width='{s}' height='{s}' viewBox='0 0 34 34'>"
    "<rect width='34' height='34' rx='9' fill='#1877F2'/>"
    "<path d='M7 23l7-7 5 5 8-10' stroke='#fff' stroke-width='2.6' fill='none' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)

BASE_CSS = """<style>
#MainMenu,footer{visibility:hidden}
[data-testid=stHeader]{background:transparent}
.block-container{padding-top:1.0rem;max-width:1300px}
.stButton>button,.stFormSubmitButton>button{background:#1877F2;color:#fff;border:0;border-radius:10px;font-weight:600;padding:.45rem 1.05rem;transition:all .2s ease}
.stButton>button:hover,.stFormSubmitButton>button:hover{background:#1664D9;color:#fff;box-shadow:0 4px 12px rgba(24,119,242,.25)}
.logo{display:flex;align-items:center;gap:12px;font-size:1.45rem;font-weight:800;color:#0F172A}
.sec{font-size:1.25rem;font-weight:700;margin:.35rem 0 0;color:#0F172A}
.sub{color:#64748B;font-size:.88rem;margin-bottom:.55rem}
</style>"""

APP_CSS = """<style>
.stApp{background:#F8FAFC}
[data-testid=stMetric]{background:#fff;border:1px solid #E2E8F0;border-radius:14px;padding:14px 16px;box-shadow:0 2px 6px rgba(15,23,42,.04);transition:transform .15s ease}
[data-testid=stMetric]:hover{transform:translateY(-1px);box-shadow:0 4px 12px rgba(15,23,42,.07)}
[data-testid=stMetricLabel] p{color:#64748B;font-size:.83rem;font-weight:600}
[data-testid=stExpander]{background:#fff;border:1px solid #E2E8F0;border-radius:14px;box-shadow:0 1px 4px rgba(15,23,42,.03)}

/* Scrolling Live Market Ticker Strip */
.ticker-shell{display:flex;align-items:center;gap:10px;background:#FFFFFF;border:1px solid #E2E8F0;border-radius:14px;padding:7px 12px;margin-bottom:12px;box-shadow:0 1px 4px rgba(15,23,42,.04);overflow:hidden}
.ticker-badge{display:inline-flex;align-items:center;gap:6px;font-size:.76rem;font-weight:800;color:#16A34A;background:#DCFCE7;padding:4px 10px;border-radius:999px;white-space:nowrap;flex-shrink:0}
.ticker-badge.csv{color:#B45309;background:#FEF3C7}
.live-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#16A34A;box-shadow:0 0 0 3px rgba(22,163,74,.2)}
.ticker-viewport{overflow:hidden;flex:1;position:relative}
.ticker-track{display:inline-flex;gap:12px;white-space:nowrap;animation:sf-marquee 38s linear infinite}
.ticker-track:hover{animation-play-state:paused}
@keyframes sf-marquee{0%{transform:translateX(0)}100%{transform:translateX(-50%)}}
.tick-item{display:inline-flex;align-items:center;gap:7px;padding:3px 10px;border-radius:9px;background:#F8FAFC;border:1px solid #E2E8F0;font-size:.82rem}
.tick-sym{font-weight:700;color:#0F172A}
.tick-px{font-weight:600;color:#334155}
.tick-up{color:#16A34A;font-weight:700;background:#DCFCE7;padding:1px 6px;border-radius:6px;font-size:.75rem}
.tick-dn{color:#DC2626;font-weight:700;background:#FEE2E2;padding:1px 6px;border-radius:6px;font-size:.75rem}

/* Modern Sidebar matching Screenshot */
section[data-testid=stSidebar]{background:#FFFFFF !important;border-right:1px solid #E2E8F0 !important;width:275px !important;min-width:275px !important;transition:margin-left .3s ease,box-shadow .3s ease}
[data-testid=stSidebarCollapseButton]{display:none}
[data-testid=stExpandSidebarButton],[data-testid=stSidebarCollapsedControl],[data-testid=collapsedControl]{display:flex !important;visibility:visible !important}
section[data-testid=stSidebar] [data-testid=stVerticalBlock]{min-height:calc(100vh - 4rem);display:flex;flex-direction:column}
section[data-testid=stSidebar] .st-key-logout{margin-top:auto !important;padding-top:12px}

.user-chip{background:#F1F5F9;border:1px solid #E2E8F0;border-radius:12px;padding:7px 12px;font-size:.83rem;color:#475569;margin:6px 0 12px 0;display:flex;align-items:center;gap:6px}
.user-chip b{color:#1877F2}

/* Hide radio circles and style pill nav */
section[data-testid="stSidebar"] div[data-testid="stRadio"] div[data-testid="stRadioIndicator"],
section[data-testid="stSidebar"] div[data-testid="stRadio"] [data-baseweb="radio"] > div:first-child{display:none !important}
section[data-testid="stSidebar"] div[data-testid="stRadio"] [data-baseweb="radio"]{
    display:flex !important;align-items:center !important;padding:8px 14px !important;margin:2px 0 !important;
    border-radius:9999px !important;width:100% !important;cursor:pointer !important;
    transition:all .18s ease !important;border:1px solid transparent !important;background:transparent !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] [data-baseweb="radio"]:hover{background:#F1F5F9 !important}
section[data-testid="stSidebar"] div[data-testid="stRadio"] [data-baseweb="radio"] p{
    color:#334155 !important;font-size:.9rem !important;font-weight:500 !important;margin:0 !important;width:100% !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] [data-baseweb="radio"]:has(input:checked){
    background:#1877F2 !important;color:#FFFFFF !important;border-radius:9999px !important;box-shadow:0 4px 14px rgba(24,119,242,.35) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] [data-baseweb="radio"]:has(input:checked) p,
section[data-testid="stSidebar"] div[data-testid="stRadio"] [data-baseweb="radio"]:has(input:checked) span,
section[data-testid="stSidebar"] div[data-testid="stRadio"] [data-baseweb="radio"]:has(input:checked) div{
    color:#FFFFFF !important;font-weight:600 !important;
}

.st-key-logout button{
    display:flex !important;align-items:center !important;justify-content:center !important;gap:8px !important;
    background:#FFFFFF !important;color:#1E293B !important;border:1.5px solid #E2E8F0 !important;border-radius:14px !important;
    padding:9px 14px !important;font-weight:600 !important;font-size:.9rem !important;width:100% !important;
    box-shadow:0 1px 3px rgba(0,0,0,.04) !important;transition:all .2s ease !important;
}
.st-key-logout button:hover{
    background:#EFF6FF !important;border-color:#1877F2 !important;color:#1877F2 !important;box-shadow:0 4px 12px rgba(24,119,242,.15) !important;
}

.st-key-menu_btn button,.st-key-back_btn button{background:#fff;color:#1877F2;border:1px solid #C7D2FE;border-radius:999px;padding:.3rem .9rem;font-weight:600;white-space:nowrap}
.st-key-menu_btn button:hover,.st-key-back_btn button:hover{background:#EEF2FF;color:#1664D9}

.hero{background:linear-gradient(125deg,#0F172A 0%,#1E3A8A 55%,#1877F2 100%);border-radius:18px;padding:22px 26px;color:#fff;margin-bottom:14px;box-shadow:0 8px 24px rgba(15,23,42,.15)}
.hero .hi{font-size:1.5rem;font-weight:800}.hero .hs{opacity:.92;margin-top:4px;font-size:.93rem}
.card-box{background:#FFFFFF;border:1px solid #E2E8F0;border-radius:14px;padding:14px 16px;box-shadow:0 1px 4px rgba(15,23,42,.04);margin-bottom:10px}
</style>"""

AUTH_CSS = """<style>
.stApp{background:#fff}
[data-testid=stForm]{border:1px solid #E2E8F0;border-radius:18px;padding:24px;box-shadow:0 10px 25px -5px rgba(15,23,42,.07)}
.pts{color:#475569;line-height:2.05;font-size:1.0rem;margin-top:18px}.pts b{color:#1877F2}
.big{font-size:2.2rem;font-weight:800;line-height:1.2;color:#0F172A;margin-top:24px}.big span{color:#1877F2}
</style>"""

LOGOUT_CSS = """<style>
.stApp{background:#F8FAFC}
.logout-wrap{max-width:540px;margin:5vh auto;background:#FFFFFF;border:1px solid #E2E8F0;border-radius:22px;padding:36px 32px;box-shadow:0 12px 30px -8px rgba(15,23,42,.08);text-align:center}
.logout-icon{width:76px;height:76px;border-radius:50%;background:#EFF6FF;border:2px solid #DBEAFE;color:#1877F2;font-size:2.2rem;display:inline-flex;align-items:center;justify-content:center;margin-bottom:18px}
.logout-title{font-size:1.7rem;font-weight:800;color:#0F172A;margin-bottom:8px}
.logout-desc{color:#64748B;font-size:.95rem;line-height:1.55;margin-bottom:22px}
.sec-card{background:#F8FAFC;border:1px solid #E2E8F0;border-radius:14px;padding:14px 16px;text-align:left;margin-bottom:24px}
.sec-card div{font-size:.88rem;color:#475569;margin:6px 0;display:flex;align-items:center;gap:8px}
</style>"""

db.init()

TICKER_SYMBOLS = [
    ("^NSEI", "NIFTY 50"),
    ("^BSESN", "SENSEX"),
    ("^NSEBANK", "BANK NIFTY"),
    ("^CNXIT", "NIFTY IT"),
    ("^GSPC", "S&P 500"),
    ("^IXIC", "NASDAQ"),
    ("^DJI", "DOW JONES"),
    ("^RUT", "RUSSELL 2000"),
    ("RELIANCE.NS", "RELIANCE"),
    ("TCS.NS", "TCS"),
    ("INFY.NS", "INFY"),
    ("AAPL", "AAPL"),
    ("NVDA", "NVDA"),
    ("MSFT", "MSFT"),
]


def logout_page():
    st.markdown(BASE_CSS, unsafe_allow_html=True)
    st.markdown(LOGOUT_CSS, unsafe_allow_html=True)
    st.markdown(f"""
    <div class='logout-wrap'>
        <div style='display:flex;justify-content:center;margin-bottom:14px'>{LOGO.format(s=40)}</div>
        <div class='logout-icon'>🔒</div>
        <div class='logout-title'>Logged Out Successfully</div>
        <div class='logout-desc'>
            You have safely signed out of <b>StockFusion AI</b>. Your portfolio holdings, watchlist, settings, and model history remain safely saved in SQLite.
        </div>
        <div class='sec-card'>
            <div><b>🛡️ Session Ended:</b> Authentication keys and session cache cleared</div>
            <div><b>💾 Data Preserved:</b> Holdings, watchlist &amp; model history stored locally</div>
            <div><b>⚡ Ready:</b> Sign back in anytime for live market intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    _, c2, _ = st.columns([1, 1.2, 1])
    with c2:
        if st.button("🔑 Sign In Again", type="primary", use_container_width=True):
            st.session_state.pop("logged_out", None)
            st.rerun()


def auth_page():
    st.markdown(BASE_CSS, unsafe_allow_html=True)
    st.markdown(AUTH_CSS, unsafe_allow_html=True)
    st.markdown("<div style='height:4vh'></div>", unsafe_allow_html=True)
    left, _, right = st.columns([1.15, 0.1, 1])
    with left:
        st.markdown(
            f"<div class='logo'>{LOGO.format(s=38)} StockFusion AI</div>"
            "<div class='big'>Live market intelligence in <span>one place</span></div>"
            "<div class='pts'><b>✓</b> Live Indian &amp; global stocks, indices &amp; intraday trends<br>"
            "<b>✓</b> FinBERT news sentiment &amp; hybrid AI trend prediction<br>"
            "<b>✓</b> Live portfolio holdings, Day P&amp;L, Mutual Funds &amp; IPOs</div>"
            "<p style='color:#94A3B8;margin-top:20px;font-size:.85rem'>Educational &amp; analytical platform. Not financial advice; no real trades.</p>",
            unsafe_allow_html=True,
        )
    with right:
        t1, t2 = st.tabs(["Login", "Register"])
        with t1, st.form("login"):
            st.markdown("**Welcome back**")
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Login", use_container_width=True):
                user = db.login(u, p)
                if user:
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error("Invalid username or password")
        with t2, st.form("register"):
            st.markdown("**Create your account**")
            u = st.text_input("Choose a username")
            e = st.text_input("Email (optional)")
            p = st.text_input("Password (min 6 characters)", type="password")
            p2 = st.text_input("Confirm password", type="password")
            if st.form_submit_button("Create account", use_container_width=True):
                try:
                    if p != p2:
                        raise ValueError("Passwords do not match")
                    db.register(u, p, e)
                    st.success("Account created. Please open the Login tab.")
                except ValueError as ex:
                    st.error(str(ex))


def _render_ticker_strip():
    """Scrolling live market ticker strip across major Indian & International indices and stocks."""
    quotes = views.cached_live_quotes(tuple(s for s, _ in TICKER_SYMBOLS))
    if not quotes:
        return
    any_live = any("Live" in str(q.get("status", "")) for q in quotes.values())
    badge_cls = "ticker-badge" if any_live else "ticker-badge csv"
    badge_txt = "<span class='live-dot'></span>LIVE MARKETS" if any_live else "📂 HISTORICAL SNAPSHOT"

    items_html = []
    for sym, label in TICKER_SYMBOLS:
        q = quotes.get(sym)
        if not q:
            continue
        pct = q["change_pct"] * 100.0
        cls = "tick-up" if pct >= 0 else "tick-dn"
        arrow = "▲" if pct >= 0 else "▼"
        cur = utils.currency_for(sym)
        items_html.append(
            f"<div class='tick-item'><span class='tick-sym'>{label}</span>"
            f"<span class='tick-px'>{cur}{q['price']:,.2f}</span>"
            f"<span class='{cls}'>{arrow} {abs(pct):.2f}%</span></div>"
        )
    joined = "".join(items_html)
    # Duplicate items inside track for seamless infinite horizontal scroll
    st.markdown(
        f"<div class='ticker-shell'><span class='{badge_cls}'>{badge_txt}</span>"
        f"<div class='ticker-viewport'><div class='ticker-track'>{joined}{joined}</div></div></div>",
        unsafe_allow_html=True,
    )


def _load_active_context():
    """Load the active symbol's live market data (with automatic backend CSV fallback)."""
    if "active_symbol" not in st.session_state:
        st.session_state["active_symbol"] = "AAPL"
    sym = st.session_state["active_symbol"]

    try:
        pkg = views.cached_market_with_fallback(sym)
        meta = views.cached_symbol_meta(sym)
    except Exception as e:
        st.error(f"Could not load market data for **{sym}**: {e}")
        if sym != "AAPL" and st.button("Reset to AAPL"):
            st.session_state["active_symbol"] = "AAPL"
            st.rerun()
        st.stop()

    return {
        "df": pkg["df"],
        "symbol": sym,
        "is_live": pkg["is_live"],
        "provider": pkg["provider"],
        "status": pkg["status"],
        "updated_at": pkg["updated_at"],
        "meta": meta,
    }


def _flip_menu():
    st.session_state.menu_open = not st.session_state.get("menu_open", True)


@st.fragment
def menu_toggle():
    st.button("☰ Menu", key="menu_btn", on_click=_flip_menu, help="Show / hide the sidebar")
    if not st.session_state.get("menu_open", True):
        st.markdown("<style>section[data-testid=stSidebar]{margin-left:-275px !important;box-shadow:none !important}</style>",
                    unsafe_allow_html=True)


def _track(page):
    hist, cur = st.session_state.setdefault("hist", []), st.session_state.get("cur")
    if cur != page:
        if cur is not None and not st.session_state.pop("going_back", False):
            hist.append(cur)
        st.session_state.cur = page
        del hist[:-20]


def _go_back():
    hist = st.session_state.get("hist", [])
    st.session_state.nav = hist.pop() if hist else "Dashboard"
    st.session_state.going_back = True


def main():
    if st.session_state.get("logged_out"):
        return logout_page()
    if "user" not in st.session_state:
        return auth_page()

    st.markdown(BASE_CSS, unsafe_allow_html=True)
    st.markdown(APP_CSS, unsafe_allow_html=True)

    uid = st.session_state.user["id"]
    settings = db.get_settings(uid)

    NAV_ITEMS = {
        "Dashboard": "🎛️  Dashboard",
        "Live Markets": "🌐  Live Markets",
        "Stock Analysis": "📈  Stock Analysis",
        "AI Predictions": "🎯  AI Predictions",
        "Financial News": "📰  Financial News",
        "Sentiment Analysis": "💬  Sentiment Analysis",
        "Portfolio & Holdings": "💼  Portfolio & Holdings",
        "Portfolio Risk Analysis": "🛡️  Portfolio Risk Analysis",
        "Mutual Funds": "🏦  Mutual Funds",
        "IPO Tracker": "🚀  IPO Tracker",
        "Watchlist": "⭐  Watchlist",
        "Settings": "⚙️  Settings",
    }

    pages = {
        "Dashboard": views.dashboard,
        "Live Markets": views.live_markets_page,
        "Stock Analysis": views.stock_analysis_page,
        "AI Predictions": views.ai_predictions_page,
        "Financial News": views.financial_news_page,
        "Sentiment Analysis": views.sentiment_analysis_page,
        "Portfolio & Holdings": views.portfolio_page,
        "Portfolio Risk Analysis": views.risk_page,
        "Mutual Funds": views.mutual_funds_page,
        "IPO Tracker": views.ipo_tracker_page,
        "Watchlist": views.watchlist_page,
        "Settings": views.settings_page,
    }

    target = st.session_state.pop("_nav_target", None)
    if target in pages:
        st.session_state["nav"] = target

    with st.sidebar:
        st.markdown(f"<div class='logo'>{LOGO.format(s=32)} StockFusion</div>", unsafe_allow_html=True)
        uname = st.session_state.user["username"]
        st.markdown(f"<div class='user-chip'>👤 Signed in as <b>{uname}</b></div>", unsafe_allow_html=True)

        page = st.radio(
            "Navigate",
            list(pages),
            key="nav",
            label_visibility="collapsed",
            format_func=lambda x: NAV_ITEMS.get(x, x),
        )

        if st.button("🚪 Logout", key="logout"):
            for k in ("user", "nav", "hist", "cur", "going_back", "menu_open", "active_symbol"):
                st.session_state.pop(k, None)
            st.session_state["logged_out"] = True
            st.rerun()

    _track(page)

    # Top bar: Menu + Back + Active Symbol Selector + Refresh Live
    bar = st.columns([0.95, 0.95, 2.5, 1.5, 1.3])
    with bar[0]:
        menu_toggle()
    if page != "Dashboard":
        bar[1].button("← Back", key="back_btn", on_click=_go_back, help="Go to the previous page")

    all_choices = list(utils.SYMBOL_NAMES.keys())
    cur_sym = st.session_state.get("active_symbol", "AAPL")
    if cur_sym not in all_choices:
        all_choices = [cur_sym] + all_choices
    sel = bar[2].selectbox(
        "Active Asset",
        options=all_choices,
        index=all_choices.index(cur_sym),
        format_func=lambda s: f"{s} — {utils.company_name_for(s)}",
        label_visibility="collapsed",
        key="top_asset_select",
    )
    if sel != cur_sym:
        st.session_state["active_symbol"] = sel
        st.rerun()

    custom_sym = bar[3].text_input(
        "Custom Ticker",
        value="",
        placeholder="Search ticker (e.g. TCS.NS)",
        label_visibility="collapsed",
        key="top_custom_ticker",
    ).strip().upper()
    if custom_sym and custom_sym != cur_sym:
        st.session_state["active_symbol"] = custom_sym
        st.rerun()

    if bar[4].button("🔄 Refresh Live", use_container_width=True, key="top_refresh_live"):
        st.cache_data.clear()
        st.rerun()

    # Auto-refresh ticker strip based on configured refresh interval
    refresh_sec = int(settings.get("refresh_seconds") or 0)
    if refresh_sec > 0:
        @st.fragment(run_every=refresh_sec)
        def _auto_ticker():
            _render_ticker_strip()
        _auto_ticker()
    else:
        _render_ticker_strip()

    ctx = _load_active_context()
    ctx["settings"] = settings
    pages[page](ctx)


main()
