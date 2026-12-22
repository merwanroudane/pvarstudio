"""Home, data and about pages."""
import os
import numpy as np
import pandas as pd
import streamlit as st
from ui import data as dt, plots as pl
from ui.kit import P, header
from ui.report import DEV, GIT, MAIL, Report

DEMO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_data", "demo_panel.csv")
MODELS = [
    ("Before the model", [("csd", "Cross-sectional dependence", "CD and bias-adjusted LM tests, residual correlations"), ("lagsel", "Lag length", "AIC, BIC, HQ and general-to-specific, unit by unit"), ("factors", "Number of common factors", "Six Bai and Ng criteria, factors and loadings")]),
    ("Classical panel VAR", [("gmmsel", "GMM: lags and instruments", "Model and moment selection criteria on a common sample"), ("gmm", "GMM and fixed effects", "Difference, orthogonal-deviation and system GMM, LSDV; tests, impulse responses, bootstrap bands"),
                             ("lp", "Local projections", "Fixed effects, split-panel jackknife, instruments, GMM; states, signs and interactions")]),
    ("Cointegration and structural panel VAR", [("pspec", "Lags, breaks and factors", "One lag order and common break dates for the whole panel"), ("rank", "Cointegration rank", "Johansen, Saikkonen-Lütkepohl, Breitung, CAIN and PANIC tests"),
                                                ("pvec", "Panel VAR, VECM and SVAR", "Six ways to identify the shocks, panel block bootstrap")]),
    ("Panel VAR with common shocks", [("fmvar", "Fully modified VAR with factors", "Huang (2008)"), ("pool", "Mean group and fixed effects", "Rebucci (2010)"), ("svar", "Common and idiosyncratic shocks", "Pedroni (2013)"),
                   ("proxy", "Proxy and recursive SVAR", "Empting, Öztürk, Maxand and Wagner (2026)"), ("causality", "Granger causality with factors", "Nazlioglu and Karul (2024)")]),
    ("Bayesian panel VAR", [("hpvar", "Forecasting panel VAR", "Hierarchical and grouped priors, conditional and bounded forecasts, out-of-sample evaluation"), ("hbayes", "Hierarchical VAR with factors", "Gilhooly, Weale and Wieladek (2012)"), ("s4", "Restriction search (S4)", "Koop and Korobilis (2016)"), ("index", "Multicountry index VAR", "Canova and Ciccarelli (2009)"),
                            ("tvp", "Time-varying VAR for forecasting", "Canova and Ciccarelli (2004)")]),
    ("Multilevel panel VAR", [("mlvar", "Multilevel VAR", "Random coefficients; networks over time, within the period and between units"), ("ripvar", "Random-intercept VAR", "Exact maximum likelihood for short panels")]),
    ("Panel quantile VAR", [("qlag", "Lag length", "BIC over quantiles"), ("qvar", "Quantile VAR", "Six estimators, three fits, five identifications, stress tests, Granger tests")]),
]


def page_home():
    pg = st.session_state["pages"]
    st.html(f"""<div class='pv-hero'><div><h1>PanelVAR Studio</h1><p>Every branch of the panel VAR family: GMM, local projections, cointegration, common shocks, Bayesian, multilevel and quantile models. Upload your data, choose the variables and the options, and take home the tables and the figures.</p>
    <div class='pv-by'>Developed by <b>{DEV}</b></div></div></div>""")
    c = st.columns([1, 1, 2])
    c[0].page_link(pg["data"], label="Start with your data", icon=":material/upload_file:")
    c[1].page_link(pg["about"], label="Methods and references", icon=":material/menu_book:")
    st.html("""<div class='pv-steps'><div><b>1. Load</b><span>Excel (xlsx, xls), CSV, Stata, SPSS, R, Parquet. Pick the unit and the time variable.</span></div>
    <div><b>2. Choose</b><span>Any model below, its variables and all of its options. Sensible defaults are already set.</span></div>
    <div><b>3. Run</b><span>Tables, tests and interactive figures appear on the same page.</span></div>
    <div><b>4. Export</b><span>Excel, Word, LaTeX, and figures at print size: PNG, TIFF, PDF, SVG.</span></div></div>""")
    for g, ms in MODELS:
        st.markdown(f"#### {g}")
        cs = st.columns(3)
        for i, (k, t, d) in enumerate(ms):
            with cs[i % 3].container(border=True, key=f"card_{k}"):
                st.page_link(pg[k], label=f"**{t}**")
                st.caption(d)


@st.cache_data(show_spinner="Reading the file", max_entries=4)
def _read(name, raw, sheet, sep, dec):
    return dt.read(name, raw, sheet, sep, dec)


def _new(raw, name):
    s = st.session_state
    s["raw"], s["file"], s["ver"], s["derived"] = raw, name, s.get("ver", 0) + 1, []
    for k in [k for k in s if k.startswith("res_") or k in ("panel", "sample_sig")]:
        del s[k]


UNITS = ["id", "country", "unit", "firm", "code", "iso3", "state", "region", "panel", "bank", "company", "pays", "name"]
TIMES = ["year", "date", "time", "quarter", "month", "period", "t", "annee", "année", "temps"]


def _guess(cols, words, skip=None):
    for w in words:
        for i, c in enumerate(cols):
            if c != skip and (c.lower() == w or (len(w) > 3 and w in c.lower())):
                return i


@st.cache_data(show_spinner=False, max_entries=4)
def _structure(raw):
    """Positions of the unit and the time column: by name when the pair identifies the rows, otherwise by content."""
    cols, n = list(raw.columns), len(raw)
    ok = lambda i, j: i != j and not raw.iloc[:, [i, j]].dropna().duplicated().any()
    i = _guess(cols, UNITS)
    j = _guess(cols, TIMES, cols[i] if i is not None else None)
    if i is not None and j is not None and ok(i, j):
        return i, j
    T, U = [], []
    for k, c in enumerate(cols):
        v = raw[c].dropna()
        m = v.nunique()
        if not 1 < m < n:
            continue
        num = pd.api.types.is_numeric_dtype(v)
        whole = num and bool((v == v.round()).all())
        if pd.api.types.is_datetime64_any_dtype(v):
            T.append((5, k))
        elif not num:
            w = pd.Series(v.unique()[:300]).astype(str)
            T += [(4, k)] if w.str.match(r"^\s*(\d{4}\s*[-:/ ]?\s*[qQtTmM-]\s*\d{1,2}|[qQtT]\s*[1-4]\D+\d{4}|\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4})").mean() > .95 else []
            U.append((4 if not T or T[-1][1] != k else 0, k))
        elif whole:
            T.append((3 if v.between(1700, 2200).all() else 1, k))
            U.append((2, k))
    best = [(a + b + (k == i) * 3 + (l == j) * 3, -k, -l) for a, k in U for b, l in T if ok(k, l)]
    if best:
        _, k, l = max(best)
        return -k, -l
    i = i or 0
    return i, j if j is not None else next(k for k in range(len(cols)) if k != i)


def page_data():
    s = st.session_state
    header("Data", "upload_file", "Load a panel in long form: one row for each unit and period, with one column for the unit, one for the time, and one for each variable.")
    with st.container(border=True, key="opt_load"):
        c = st.columns([2.4, 1], vertical_alignment="center")
        up = c[0].file_uploader("Your file", dt.TYPES, key="up", help="Excel, CSV or text, Stata, SPSS, R, Parquet, JSON, OpenDocument.")
        c[1].markdown("**No data at hand?**")
        if c[1].button("Load the example", icon=":material/science:", width="stretch"):
            _new(_read("demo_panel.csv", open(DEMO, "rb").read(), 0, None, None), "Simulated example")
            s["seen"] = up.file_id if up else None
            st.toast("The simulated example is loaded.")
        c[1].caption("12 fictitious countries, 100 quarters. The numbers are simulated.")
        if up is not None:
            ext = up.name.rsplit(".", 1)[-1].lower()
            sheet, sep, dec = 0, None, None
            try:
                if ext in ("xlsx", "xls", "xlsm", "xlsb", "ods"):
                    sh = dt.sheets(up.getvalue())
                    sheet = st.selectbox("Sheet", sh, key="sheet") if len(sh) > 1 else sh[0]
                elif ext in ("csv", "txt", "tsv"):
                    a = st.columns(3)
                    sep = a[0].selectbox("Separator", [None, ",", ";", "\t", "|"], format_func=lambda v: {None: "Automatic", "\t": "Tab"}.get(v, v), key="sep")
                    dec = a[1].selectbox("Decimal mark", [None, ".", ","], format_func=lambda v: v or "Automatic", key="dec")
                tag = (up.file_id, sheet, sep, dec)
                if s.get("seen") not in (tag, up.file_id) or (s.get("seen") != tag and s.get("file") != "Simulated example"):
                    _new(_read(up.name, up.getvalue(), sheet, sep, dec), up.name)
                    s["seen"] = tag
            except dt.DataError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"The file could not be opened. {type(e).__name__}: {e}")
    raw = s.get("raw")
    if raw is None:
        return
    cols, ver = list(raw.columns), s["ver"]
    if len(cols) < 3:
        st.error("The file needs at least three columns: unit, time and one variable. If everything is in one column, change the separator.")
        st.dataframe(raw.head(20), width="stretch")
        return
    with st.container(border=True, key="opt_struct"):
        st.markdown(f"**{s['file']}**: {len(raw):,} rows, {len(cols)} columns")
        c = st.columns(2)
        gi, gt = _structure(raw)
        idv = c[0].selectbox("Unit (country, firm, region)", cols, gi, key=f"id{ver}", persist_state=P)
        tv = c[1].selectbox("Time", cols, gt, key=f"tv{ver}", persist_state=P)
        try:
            p = dt.Panel(raw, idv, tv)
        except dt.DataError as e:
            st.error(str(e))
            st.dataframe(raw.head(20), width="stretch", hide_index=True)
            s.pop("panel", None)
            return
        except Exception as e:
            st.error(f"These two columns do not describe a panel. {type(e).__name__}: {e}")
            s.pop("panel", None)
            return
        if not p.vars:
            st.error("There is no numeric variable besides the unit and the time.")
            return
        with st.expander("Create variables: logs, differences, growth rates, lags", icon=":material/function:"):
            c = st.columns([2.2, 2, .8, 1], vertical_alignment="bottom")
            base = p.vars + [d[3] for d in s["derived"]]
            w = c[0].multiselect("Variables", base, key=f"dv{ver}")
            op = c[1].selectbox("Transformation", list(dt.OPS), format_func=dt.OPS.get, key=f"do{ver}")
            l = c[2].number_input("l", 1, 24, 4 if op == "yoy" else 1, key=f"dl{ver}{op}", disabled=op not in ("lag", "yoy"))
            if c[3].button("Create", key="mk", width="stretch", disabled=not w):
                for a in w:
                    s["derived"].append([a, op, l, None])
            keep = []
            for d in s["derived"]:
                try:
                    d[3] = p.derive(d[0], d[1], d[2])
                    keep.append(d)
                except (dt.DataError, KeyError) as e:
                    st.error(str(e))
            s["derived"] = [d for i, d in enumerate(keep) if d not in keep[:i]]
            if s["derived"]:
                st.caption("Created: " + ", ".join(d[3] for d in s["derived"]))
                if st.button("Remove the created variables", key="rmv"):
                    s["derived"] = []
                    st.rerun()
        with st.expander("Choose units and periods", icon=":material/filter_alt:"):
            u = st.multiselect("Units (empty: all)", range(1, len(p.ids) + 1), format_func=p.unit, key=f"us{ver}{idv}", persist_state=P)
            a, b = p.sample
            if b > a:
                a, b = st.select_slider("Periods", list(range(a, b + 1)), (a, b), format_func=p.tlab, key=f"tr{ver}{tv}", persist_state=P)
        p.restrict(u or list(range(1, len(p.ids) + 1)), a, b)
        if p.df.empty:
            st.error("No observation is left. Widen the sample.")
            return
    s["panel"] = p
    s["sample_sig"] = (ver, idv, tv, tuple(u), a, b)
    R = Report("data", "Data summary", {"File": s["file"], "Unit": idv, "Time": tv})
    n = p.df.groupby("_id").size()
    T = p.df._t.max() - p.df._t.min() + 1
    gaps = int(((p.df.groupby("_id")._t.max() - p.df.groupby("_id")._t.min() + 1) - n).sum())
    miss = p.df[p.vars].isna().sum()
    R.cards({"Units": len(n), "Periods": int(T), "Observations": len(p.df), "First period": p.tlab(p.df._t.min()), "Last period": p.tlab(p.df._t.max()), "Panel": "balanced" if (n == T).all() else "unbalanced"})
    if gaps:
        R.note(f"{gaps} periods are missing inside the units. Models that need a balanced panel will say so.", "warning")
    if len(n) == 1:
        R.note("There is only one unit. The quantile VAR accepts a single series; the panel models need two units or more.", "warning")
    t = st.tabs(["Descriptive statistics", "Series over time", "Correlations", "Data"], key=f"tabs{ver}")
    with t[0]:
        d = p.df[p.vars]
        B = p.df.groupby("_id")[p.vars].mean()
        W = d - B.reindex(p.df._id).to_numpy()
        R.table(pd.DataFrame({"Variable": p.vars, "Obs.": d.count().to_numpy(), "Missing": miss.to_numpy(), "Mean": d.mean().to_numpy(), "S.D.": d.std().to_numpy(), "S.D. between": B.std().to_numpy(), "S.D. within": W.std().to_numpy(), "Minimum": d.min().to_numpy(), "Median": d.median().to_numpy(),
                              "Maximum": d.max().to_numpy(), "Skewness": d.skew().to_numpy(), "Kurtosis": (d.kurt() + 3).to_numpy()}), "Descriptive statistics", "Between: standard deviation of the unit means. Within: deviations from the unit means.", 3)
    with t[1]:
        v = st.selectbox("Variable", p.vars, key=f"pv{ver}", persist_state=P)
        un = sorted(set(p.df._id))
        w = st.multiselect("Units in the figure (empty: all)", un, format_func=p.unit, key=f"pu{ver}{idv}", persist_state=P)
        R.fig(pl.series(p, v, [i for i in w if i in un] or un, p.time), f"{v} over time")
    with t[2]:
        if len(p.vars) > 1:
            R.fig(pl.heat(p.df[p.vars].corr().to_numpy(), p.vars, p.vars, "Correlation", -1, 1), "Pooled correlations")
    with t[3]:
        q = p.df.copy()
        q.insert(0, p.tv, [p.tlab(i) for i in q._t])
        q.insert(0, p.idv, [p.unit(i) for i in q._id])
        st.dataframe(q.drop(columns=["_id", "_t"]), hide_index=True, width="stretch", height=420)
    R.export()
    st.page_link(s["pages"]["csd"], label="Next: test for cross-sectional dependence", icon=":material/arrow_forward:")


REFLIST = [
    ("Classical panel VAR and local projections", [
        ("Holtz-Eakin, D., W. Newey, and H. S. Rosen. 1988. Estimating vector autoregressions with panel data. Econometrica 56(6): 1371-1395.", "10.2307/1913103"),
        ("Arellano, M., and O. Bover. 1995. Another look at the instrumental variable estimation of error-components models. Journal of Econometrics 68(1): 29-51.", "10.1016/0304-4076(94)01642-D"),
        ("Blundell, R., and S. Bond. 1998. Initial conditions and moment restrictions in dynamic panel data models. Journal of Econometrics 87(1): 115-143.", "10.1016/S0304-4076(98)00009-8"),
        ("Andrews, D. W. K., and B. Lu. 2001. Consistent model and moment selection procedures for GMM estimation with application to dynamic panel data models. Journal of Econometrics 101(1): 123-164.", "10.1016/S0304-4076(00)00077-4"),
        ("Abrigo, M. R. M., and I. Love. 2016. Estimation of panel vector autoregression in Stata. Stata Journal 16(3): 778-804.", "10.1177/1536867X1601600314"),
        ("Sigmund, M., and R. Ferstl. 2021. Panel vector autoregression in R with the package panelvar. Quarterly Review of Economics and Finance 80: 693-720.", "10.1016/j.qref.2019.01.001"),
        ("Jordà, Ò. 2005. Estimation and inference of impulse responses by local projections. American Economic Review 95(1): 161-182.", "10.1257/0002828053828518"),
        ("Mei, Z., L. Sheng, and Z. Shi. 2026. Nickell bias in panel local projection: Financial crises are worse than you think. Journal of International Economics: 104210.", "10.1016/j.jinteco.2025.104210"),
        ("Driscoll, J. C., and A. C. Kraay. 1998. Consistent covariance matrix estimation with spatially dependent panel data. Review of Economics and Statistics 80(4): 549-560.", "10.1162/003465398557825")]),
    ("Cointegration and structural panel VAR", [
        ("Johansen, S. 1991. Estimation and hypothesis testing of cointegration vectors in Gaussian vector autoregressive models. Econometrica 59(6): 1551-1580.", "10.2307/2938278"),
        ("Larsson, R., J. Lyhagen, and M. Löthgren. 2001. Likelihood-based cointegration tests in heterogeneous panels. Econometrics Journal 4(1): 109-142.", "10.1111/1368-423X.00059"),
        ("Breitung, J. 2005. A parametric approach to the estimation of cointegration vectors in panel data. Econometric Reviews 24(2): 151-173.", "10.1081/ETC-200067895"),
        ("Karaman Örsal, D. D., and A. Arsova. 2017. Meta-analytic cointegrating rank tests for dependent panels. Econometrics and Statistics 2: 61-72.", "10.1016/j.ecosta.2016.10.001"),
        ("Arsova, A., and D. D. Karaman Örsal. 2021. A panel cointegrating rank test with structural breaks and cross-sectional dependence. Econometrics and Statistics 17: 107-129.", "10.1016/j.ecosta.2020.05.002"),
        ("Bai, J., and S. Ng. 2004. A PANIC attack on unit roots and cointegration. Econometrica 72(4): 1127-1177.", "10.1111/j.1468-0262.2004.00528.x"),
        ("Bai, J. 2004. Estimating cross-section common stochastic trends in nonstationary panel data. Journal of Econometrics 122(1): 137-183.", "10.1016/j.jeconom.2003.10.022"),
        ("Onatski, A. 2010. Determining the number of factors from empirical distribution of eigenvalues. Review of Economics and Statistics 92(4): 1004-1016.", "10.1162/REST_a_00043"),
        ("Ahn, S. C., and A. R. Horenstein. 2013. Eigenvalue ratio test for the number of factors. Econometrica 81(3): 1203-1227.", "10.3982/ECTA8968"),
        ("Herwartz, H., and S. Wang. 2024. Statistical identification in panel structural vector autoregressive models based on independence criteria. Journal of Applied Econometrics 39(4): 620-639.", "10.1002/jae.3044"),
        ("Jentsch, C., and K. G. Lunsford. 2022. Asymptotically valid bootstrap inference for proxy SVARs. Journal of Business & Economic Statistics 40(4): 1876-1891.", "10.1080/07350015.2021.1990770"),
        ("Empting, L. pvars: VAR modeling for heterogeneous panels. R package.", "https://CRAN.R-project.org/package=pvars")]),
    ("Bayesian forecasting and multilevel models", [
        ("Woźniak, T. bpvars: Forecasting with Bayesian panel vector autoregressions. R package.", "https://CRAN.R-project.org/package=bpvars"),
        ("Jarociński, M. 2010. Responses to monetary policy shocks in the east and the west of Europe: a comparison. Journal of Applied Econometrics 25(5): 833-868.", "10.1002/jae.1082"),
        ("Epskamp, S., L. J. Waldorp, R. Mõttus, and D. Borsboom. 2018. The Gaussian graphical model in cross-sectional and time-series data. Multivariate Behavioral Research 53(4): 453-480.", "10.1080/00273171.2018.1454823"),
        ("Epskamp, S. 2020. Psychometric network models from time-series and panel data. Psychometrika 85(1): 206-231.", "10.1007/s11336-020-09697-3"),
        ("Hamaker, E. L., R. M. Kuiper, and R. P. P. P. Grasman. 2015. A critique of the cross-lagged panel model. Psychological Methods 20(1): 102-116.", "10.1037/a0038889")]),
    ("Panel VAR with cross-sectional dependence", [
        ("Huang, X. 2008. Panel vector autoregression under cross-sectional dependence. Econometrics Journal 11(2): 219-243.", "10.1111/j.1368-423X.2008.00240.x"),
        ("Pedroni, P. 2013. Structural panel VARs. Econometrics 1(2): 180-206.", "10.3390/econometrics1020180"),
        ("Empting, L., S. Öztürk, S. Maxand, and K. Wagner. 2026. Inference in panel SVARs with two-way dependence. arXiv:2610.11898.", "https://arxiv.org/abs/2610.11898"),
        ("Nazlioglu, S., and C. Karul. 2024. Testing for Granger causality in heterogeneous panels with cross-sectional dependence. Empirical Economics 67(4): 1541-1579.", "10.1007/s00181-024-02589-w"),
        ("Rebucci, A. 2010. Estimating VARs with long stationary heterogeneous panels. Economic Modelling 27(5): 1183-1198.", "10.1016/j.econmod.2010.03.001"),
        ("Gilhooly, R., M. Weale, and T. Wieladek. 2012. Estimation of short dynamic panels in the presence of cross-sectional dependence and dynamic heterogeneity. External MPC Unit Discussion Paper 38, Bank of England.", ""),
        ("Koop, G., and D. Korobilis. 2016. Model uncertainty in panel vector autoregressive models. European Economic Review 81: 115-131.", "10.1016/j.euroecorev.2015.09.006"),
        ("Canova, F., and M. Ciccarelli. 2004. Forecasting and turning point predictions in a Bayesian panel VAR model. Journal of Econometrics 120(2): 327-359.", "10.1016/S0304-4076(03)00216-1"),
        ("Canova, F., and M. Ciccarelli. 2009. Estimating multicountry VAR models. International Economic Review 50(3): 929-959.", "10.1111/j.1468-2354.2009.00554.x"),
        ("Bai, J., and S. Ng. 2002. Determining the number of factors in approximate factor models. Econometrica 70(1): 191-221.", "10.1111/1468-0262.00273"),
        ("Phillips, P. C. B. 1995. Fully modified least squares and vector autoregression. Econometrica 63(5): 1023-1078.", "10.2307/2171721")]),
    ("Panel quantile VAR", [
        ("Chavleishvili, S., and S. Manganelli. 2024. Forecasting and stress testing with quantile vector autoregression. Journal of Applied Econometrics 39(1): 66-85.", "10.1002/jae.3009"),
        ("Schüler, Y. S. 2020. Deutsche Bundesbank Discussion Paper 14/2020 (co-exceedance identification).", ""),
        ("Beutel, J., L. Emter, N. Metiu, E. Prieto, and Y. Schüler. 2025. Journal of International Money and Finance 156: 103342.", "10.1016/j.jimonfin.2025.103342"),
        ("Montes-Rojas, G. 2019. Journal of Time Series Analysis 40: 739-752.", "10.1111/jtsa.12452"),
        ("White, H., T.-H. Kim, and S. Manganelli. 2015. VAR for VaR. Journal of Econometrics 187: 169-188.", "10.1016/j.jeconom.2015.02.004"),
        ("Pesaran, M. H., and R. Smith. 1995. Journal of Econometrics 68: 79-113.", "10.1016/0304-4076(94)01644-F"),
        ("Koenker, R. 2004. Journal of Multivariate Analysis 91: 74-89.", "10.1016/j.jmva.2004.05.006"),
        ("Kato, K., A. Galvao, and G. Montes-Rojas. 2012. Journal of Econometrics 170: 76-91.", "10.1016/j.jeconom.2012.02.007"),
        ("Dhaene, G., and K. Jochmans. 2015. Review of Economic Studies 82: 991-1030.", "10.1093/restud/rdv007"),
        ("Harding, M., C. Lamarche, and M. H. Pesaran. 2020. Journal of Applied Econometrics 35: 294-314.", "10.1002/jae.2753"),
        ("Chiang, H., A. Galvao, C.-M. Wei, and Wu. 2026. arXiv:2611.35144 (two-way fixed effects).", "https://arxiv.org/abs/2611.35144"),
        ("Chiang, H., A. Galvao, and C.-M. Wei. 2026. arXiv:2602.19201 (common-shock inference).", "https://arxiv.org/abs/2602.19201"),
        ("Chavleishvili, S., et al. 2026. Journal of Econometrics 256: 106230 (Bayesian structural quantile VAR).", "10.1016/j.jeconom.2026.106230"),
        ("Kozumi, H., and G. Kobayashi. 2011. Journal of Statistical Computation and Simulation 81: 1565-1578.", "10.1080/00949655.2010.496117"),
        ("Ando, T., T. Hoshino, and R. Tsay. 2026. arXiv:2601.04663 (quantile VAR without crossing).", "https://arxiv.org/abs/2601.04663"),
        ("Chen, Shin, and Zheng. 2023. University of Reading Discussion Paper 2023-06 (interactive effects).", ""),
        ("Galvao, A., T. Parker, and Z. Xiao. 2024. Journal of Business & Economic Statistics 42: 628-639.", "10.1080/07350015.2023.2210189"),
        ("Jordà, Ò. 2005. American Economic Review 95: 161-182.", "10.1257/0002828053828518")]),
]


def page_about():
    header("Methods and references", "menu_book", "What each part of the app computes, and what to cite.")
    st.html(f"""<div class='pv-dev'><div class='pv-ini'>MR</div><div><h3>{DEV}</h3><p>Developer of the app and of the Stata packages <code>xtpsvarcsd</code> and <code>xtpqvar</code>, from which the app started.</p>
    <p><a href='mailto:{MAIL}'>{MAIL}</a> · <a href='{GIT}' target='_blank'>github.com/merwanroudane</a></p></div></div>""")
    st.markdown("""
**Which model?**

| Your question | Model |
|---|---|
| Many units, few periods, stationary variables | GMM and fixed effects; Random-intercept VAR |
| Only one response matters, or it depends on a state | Local projections |
| Is there a long-run relation? | Cointegration rank, then the panel VECM |
| Structural shocks when every unit has its own dynamics | Panel VAR, VECM and SVAR |
| Best forecasts, scenarios, variables with bounds | Forecasting panel VAR |
| Persons or firms followed often, each with its own dynamics | Multilevel VAR |
| Are my units dependent on each other? | Cross-sectional dependence, then the number of common factors |
| Variables in levels, possibly integrated, with common shocks | Fully modified VAR with factors |
| Are the slopes the same in all units? | Mean group and fixed effects |
| Is a shock global or local? | Common and idiosyncratic shocks |
| I have an external instrument for a shock | Proxy and recursive SVAR |
| Does one variable cause another? | Granger causality with factors |
| Few periods and many units | Hierarchical Bayesian VAR |
| Do shocks travel between units? | Restriction search, multicountry index VAR |
| Forecasts and turning points | Multicountry index VAR, time-varying VAR |
| Downside and upside risk, stress tests | Panel quantile VAR |

Every model here is for panels: several units observed over several periods. Models for a single time series are left out, and so is the global VAR, which links separate country models.

**Choices worth knowing**

- *Hierarchical Bayesian VAR with factors.* The app uses a weakly informative prior for the residual covariance of each unit. A diffuse prior is also available. With factors it can make the covariance of a unit singular; the app then stops with a message.
- *Forecasting panel VAR.* The estimation follows the model of the R package bpvars. The degrees of freedom of one prior are at least the number of regressors, so that the posterior is proper.
- *Local projections in short panels.* Fixed effects are biased when there are few periods. The split-panel jackknife corrects the bias, and the page can show both.
- *Joint Wald tests of the quantile VAR.* When a test has more restrictions than the units can support, its covariance is singular. The app reports the test as not available.
""")
    for g, L in REFLIST:
        st.markdown(f"**{g}**")
        st.markdown("\n".join(f"- {t}" + (f" [{d}]({d if d.startswith('http') else 'https://doi.org/' + d})" if d else "") for t, d in L))
