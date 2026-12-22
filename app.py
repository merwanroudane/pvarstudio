"""PanelVAR Studio: panel VAR and panel quantile VAR in the browser.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Run with:  streamlit run app.py
"""
import streamlit as st
from ui import plots
from ui.colors import SCALES, STYLES, resolve_colorscale
from ui.report import DEV, GIT, MAIL, TABCSS
from views import coint, gmm, hpvar, lp, mlvar, psvar, qvar, start


@st.cache_resource(show_spinner=False)
def _threads():
    """One thread for linear algebra: the matrices are small, and several threads make the samplers slower."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1)
    except ImportError:
        return None


st.set_page_config("PanelVAR Studio | Dr Merwan Roudane", ":sun_with_face:", "wide")
_threads()
st.html("<style>" + TABCSS + """
.block-container{padding-top:3.2rem;max-width:1320px}
.pv-head{background:linear-gradient(100deg,#FFE08A 0%,#FFD06A 45%,#FFB85C 100%);border-radius:16px;padding:20px 26px;margin-bottom:6px;color:#4A2C00}
.pv-head h1{font-size:1.75rem;margin:0;padding:0;color:#4A2C00;line-height:1.25}.pv-head p{margin:.35rem 0 .3rem;max-width:80ch;line-height:1.5}.pv-ref{font-size:.86rem}.pv-ref a,.pv-hero a{color:#7A3300;text-decoration:underline}.pv-ref code{background:#fff6;color:#4A2C00;padding:1px 6px;border-radius:5px}
.pv-hero{background:radial-gradient(circle at 92% 12%,#FFF6CF 0 11%,#FFE28A 11.5% 19%,transparent 19.5%),linear-gradient(105deg,#FFD35C 0%,#FFB94F 55%,#FF9D4A 100%);border-radius:20px;padding:40px 38px;color:#432600}
.pv-hero h1{font-size:2.6rem;margin:0;padding:0;color:#432600;line-height:1.15}.pv-hero p{font-size:1.12rem;max-width:58ch;margin:.7rem 0 1.1rem;line-height:1.55}.pv-by{display:inline-block;background:#fffc;border-radius:99px;padding:6px 18px}
.pv-steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:6px 0 4px}.pv-steps div{background:#fff;border:1px solid #F0DCA6;border-radius:12px;padding:14px 16px}.pv-steps b{display:block;color:#A84A00;margin-bottom:4px}.pv-steps span{font-size:.93rem;line-height:1.45;display:block}
.pv-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:4px 0 8px}.pv-card{background:#fff;border:1px solid #F0DCA6;border-radius:12px;padding:10px 14px}.pv-card span{display:block;font-size:.82rem;color:#6f624c}.pv-card b{font-size:1.12rem;color:#3A2E1C;overflow-wrap:anywhere}
.pv-dev{display:flex;gap:18px;align-items:center;background:#fff;border:1px solid #F0DCA6;border-radius:16px;padding:18px 22px}.pv-dev h3{margin:0;padding:0;font-size:1.25rem}.pv-dev p{margin:.25rem 0}.pv-ini{flex:none;width:62px;height:62px;border-radius:50%;background:linear-gradient(135deg,#FFD35C,#FF9D4A);display:grid;place-items:center;font-weight:700;font-size:1.3rem;color:#4A2C00}
.pv-side{background:#fff;border:1px solid #F0DCA6;border-radius:12px;padding:10px 14px;font-size:.88rem;line-height:1.5}.pv-side b{font-size:.98rem}.pv-side a{color:#A84A00}
.pv-scale{height:12px;border-radius:6px;margin:-4px 0 8px}
[data-testid="stPageLink"] p,[data-testid="stPageLink"] span{white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
[data-testid="stSidebarNav"]::before{content:"PanelVAR Studio\\A Dr Merwan Roudane";white-space:pre;display:block;margin:0 1rem 12px;padding:12px 16px;border-radius:12px;background:linear-gradient(105deg,#FFD35C,#FFAE4D);color:#432600;font-weight:650;line-height:1.5}
[data-testid="stToggle"] p,[data-testid="stCheckbox"] p,[data-testid="stWidgetLabel"] p{white-space:normal!important;overflow:visible!important}
[class*="st-key-opt_"],[class*="st-key-card_"],[class*="_export"]{background:#fff}
</style>""")

A = lambda f, t, i, k, **o: st.Page(f, title=t, icon=f":material/{i}:", url_path=k, **o)
pages = {
    "home": A(start.page_home, "Home", "wb_sunny", "home", default=True), "data": A(start.page_data, "Data", "upload_file", "data"), "about": A(start.page_about, "Methods and references", "menu_book", "about"),
    "gmm": A(gmm.page_gmm, "GMM and fixed effects", "groups", "gmm"), "gmmsel": A(gmm.page_gmmsel, "GMM: lags, instruments", "rule", "gmmlags"),
    "pspec": A(coint.page_pspec, "Lags, breaks, factors", "straighten", "speclags"), "rank": A(coint.page_rank, "Cointegration rank", "link", "rank"), "pvec": A(coint.page_pvec, "Panel VAR, VECM, SVAR", "device_hub", "pvec"),
    "lp": A(lp.page_lp, "Local projections", "moving", "projections"),
    "mlvar": A(mlvar.page_mlvar, "Multilevel VAR", "diversity_3", "multilevel"), "ripvar": A(mlvar.page_ripvar, "Random-intercept VAR", "groups_3", "randomintercept"),
    "csd": A(psvar.page_csd, "Cross-sectional dependence", "hub", "dependence"), "lagsel": A(psvar.page_lagsel, "Lag length", "straighten", "lags"), "factors": A(psvar.page_factors, "Common factors", "scatter_plot", "factors"),
    "fmvar": A(psvar.page_fmvar, "Fully modified VAR", "account_tree", "fmvar"), "pool": A(psvar.page_pool, "Mean group and FE", "compare_arrows", "pool"), "svar": A(psvar.page_svar, "Common and own shocks", "call_split", "svar"),
    "proxy": A(psvar.page_proxy, "Proxy and recursive SVAR", "gps_fixed", "proxy"), "causality": A(psvar.page_causality, "Granger causality", "conversion_path", "causality"),
    "hpvar": A(hpvar.page_hpvar, "Forecasting panel VAR", "online_prediction", "forecasting"), "hbayes": A(psvar.page_hbayes, "Hierarchical VAR", "stacks", "hierarchical"), "s4": A(psvar.page_s4, "Restriction search", "manage_search", "restrictions"), "index": A(psvar.page_index, "Multicountry index VAR", "stacked_line_chart", "index"),
    "tvp": A(psvar.page_tvp, "Time-varying VAR", "timeline", "timevarying"), "qlag": A(qvar.page_qlag, "Quantile VAR: lags", "straighten", "qlags"), "qvar": A(qvar.page_qvar, "Quantile VAR", "ssid_chart", "qvar"),
}
st.session_state["pages"] = pages
nav = st.navigation({"": [pages["home"], pages["data"]], "Before the model": [pages[k] for k in ("csd", "lagsel", "factors")], "Classical panel VAR": [pages[k] for k in ("gmmsel", "gmm", "lp")], "Cointegration and SVAR": [pages[k] for k in ("pspec", "rank", "pvec")],
                     "Common shocks": [pages[k] for k in ("fmvar", "pool", "svar", "proxy", "causality")],
                     "Bayesian panel VAR": [pages[k] for k in ("hpvar", "hbayes", "s4", "index", "tvp")], "Multilevel panel VAR": [pages[k] for k in ("mlvar", "ripvar")], "Panel quantile VAR": [pages[k] for k in ("qlag", "qvar")], "Help": [pages["about"]]}, expanded=True)
with st.sidebar:
    with st.expander("Figure style", icon=":material/palette:"):
        plots.S["style"] = st.selectbox("Lines and bands", list(STYLES), key="fs1")
        plots.S["scale"] = st.selectbox("Colour map", list(SCALES), key="fs2", help="Used by the heat maps.")
        st.html("<div class='pv-scale' style='background:linear-gradient(90deg,%s)'></div>" % ",".join(c for _, c in resolve_colorscale(plots.S["scale"], 12)))
        plots.S["size"] = st.slider("Text size on screen", 10, 20, 13, key="fs3")
    p = st.session_state.get("panel")
    st.caption(f"Data in use: {st.session_state['file']}, {p.df._id.nunique()} units" if p is not None else "No data loaded yet")
    st.html(f"<div class='pv-side'>Developed by<br><b>{DEV}</b><br><a href='mailto:{MAIL}'>{MAIL}</a><br><a href='{GIT}' target='_blank'>github.com/merwanroudane</a></div>")
nav.run()
