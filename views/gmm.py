"""Pages of the panel VAR for many units: GMM and fixed effects (Stata xtvar, pvar, xtvar2; R panelvar)."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import pvar as eg
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, P, advanced, header, irf_view, panel, report, run
from ui.report import coef_table

D = lambda t, d: f"<a href='https://doi.org/{d}' target='_blank'>{t}</a>"
REFS = ", ".join([D("Holtz-Eakin, Newey and Rosen (1988)", "10.2307/1913103"), D("Arellano and Bover (1995)", "10.1016/0304-4076(94)01642-D"), D("Blundell and Bond (1998)", "10.1016/S0304-4076(98)00009-8"),
                  D("Abrigo and Love (2016)", "10.1177/1536867X1601600314"), D("Sigmund and Ferstl (2021)", "10.1016/j.qref.2019.01.001")])
EST = {"gmm": "GMM on the transformed equations", "sys": "System GMM (adds the equations in levels)", "fe": "Fixed effects (least squares)", "hk": "Fixed effects, Hahn-Kuersteiner correction"}
CONV = {"xtvar": "xtvar (Stata, official)", "pvar": "pvar (Stata, Abrigo and Love)", "panelvar": "panelvar (R, Sigmund and Ferstl)"}
VCE = {"wc": "Windmeijer corrected", "robust": "Robust, clustered by unit", "boot": "Bootstrap over units", "jack": "Jackknife over units"}
SHK = {"oirf": "Orthogonal shocks (Cholesky)", "girf": "Generalized", "irf": "Unit shocks", "dm": "Dynamic multipliers of the exogenous variables"}


def _inputs(o, x, select=False):
    """Variables and estimator options; returns (fit function, choices)."""
    c = st.columns([2.6, 1.6, .8] if not select else [2.6, 2.4])
    v = o.multi(c[0], "vars", "Endogenous variables", x.vars, x.vars[:2], help="The order matters for orthogonal shocks: a variable reacts within the period only to the variables placed before it.")
    rest = [a for a in x.vars if a not in v]
    ex = o.multi(c[1], "exog", "Exogenous variables", rest)
    p = o.int(c[2], "lags", "Lags", 1, 1, 12) if not select else 1
    c = st.columns([2, 1.6, 1.4])
    e = o.sel(c[0], "est", "Estimator", {k: EST[k] for k in (EST if not select else ("gmm", "sys"))})
    T, N = x.df._t.nunique(), x.df._id.nunique()
    if e in ("fe", "hk"):
        ce = o.sel(c[1], "fvce", "Standard errors", {"ols": "Classical", "cluster": "Robust, clustered by unit", "boot": "Bootstrap over units"})
        td = o.tog(c[2], "td", "Remove period means", help="Takes out shocks common to all units in a period.")
        rp, sd = 200, 1
        if ce == "boot":
            c = st.columns(3)
            rp, sd = o.int(c[0], "vreps", "Bootstrap replications", 200, 20, 10000, step=50), o.int(c[1], "vseed", "Random seed", 1, 0)
        if e == "hk" and p > 1:
            st.caption("The Hahn-Kuersteiner correction is derived for one lag. One lag is used.")
        return v, lambda p, cb=None: eg.FE(x.df, "_id", "_t", v, p, ex, "hk" if e == "hk" else "ols", ce, td, reps=rp, seed=sd, cb=cb), p, e
    tr = o.sel(c[1], "trans", "Removal of the unit effects", {"fod": "Forward orthogonal deviations", "fd": "First differences"})
    cv = o.sel(c[2], "conv", "Conventions of", CONV if e == "gmm" else {"panelvar": CONV["panelvar"]},
               help="The three programs differ in instruments, first weight, moment covariance and residual covariance. The result matches the program that you choose.")
    k = dict(trans=tr, system=e == "sys", preset=cv)
    many = T > 12 or N < 60
    with advanced("Instruments, weights and standard errors"):
        if cv == "pvar":
            c = st.columns(4)
            f = (1 if tr == "fod" else p + 1)
            a = o.int(c[0], "il0", "First lag used as instrument", f, 1, T, help="Lags in the time of the transformed equation, as in instlags() of pvar.")
            b = o.int(c[1], "il1", "Last lag used as instrument", max(f + p + 1, a), a, max(T, a + 1))
            k["ivlags"] = list(range(int(a), int(b) + 1))
            k["missing"] = "zero" if o.tog(c[2], "gs", "Keep rows with missing instruments", help="gmmstyle: missing instruments are replaced by zero.") else None
            k["td"] = o.tog(c[3], "td", "Remove period means")
            c = st.columns(4)
            k["vce"] = o.sel(c[0], "vce", "Standard errors", {"unadjusted": "Unadjusted", "robust": "Robust", "cluster": "Robust, clustered by unit", "boot": VCE["boot"], "jack": VCE["jack"]})
            k["steps"] = o.sel(c[1], "steps", "GMM steps", {"two": "Two steps", "one": "One step", "iter": "Iterated"})
            k["winit"] = o.sel(c[2], "winit", "First weight", {"identity": "Identity", "xt": "Dynamic panel"})
        else:
            c = st.columns(4)
            k["iv"] = "collapse" if o.tog(c[0], "coll", "Collapse the instruments", many, help="One instrument for each lag instead of one for each lag and period. Recommended with many periods or few units.") else "period"
            lim = o.tog(c[0], "lim", "Limit the lags", many)
            k["minlag"] = o.int(c[1], "minl", "First lag of the instruments", 1, 1, 20, help="1 is the earliest valid lag: lag 2 of the endogenous variables and lag 1 of the predetermined variables.")
            mx = o.int(c[2], "maxl", "Number of lags", 4, 1, 60, off=not lim)
            k["maxlag"] = int(mx) if lim else None
            k["steps"] = o.sel(c[3], "steps", "GMM steps", {"two": "Two steps", "one": "One step", "iter": "Iterated"})
            c = st.columns(4)
            left = [a for a in rest if a not in ex]
            k["endog"] = o.multi(c[0], "endo", "Extra endogenous regressors", left) if cv == "xtvar" else []
            k["predet"] = o.multi(c[1], "pred", "Predetermined regressors", [a for a in left if a not in k["endog"]], help="Correlated with past shocks, not with present or future ones.")
            k["vce"] = o.sel(c[2], "vce", "Standard errors", {a: VCE[a] for a in (VCE if k["steps"] != "one" else ("robust", "boot", "jack"))})
            k["winit"] = o.sel(c[3], "winit", "First weight", {"xt": "Dynamic panel", "identity": "Identity"})
            c = st.columns(4)
            k["td"] = o.tog(c[0], "td", "Remove period means", help="Takes out shocks common to all units in a period.")
            if o.tog(c[1], "pca", "Principal components of the instruments", help="Replaces the lag instruments by their main principal components (Mehrhoff 2009)."):
                k["pca"] = o.num(c[2], "cut", "Keep components with variance above", 1., .01, 100., step=.5)
            if e == "sys":
                k["const"] = o.tog(c[3], "const", "Constant in the level equation", True)
        if k["vce"] in ("boot", "jack"):
            c = st.columns(4)
            k["reps"], k["seed"] = o.int(c[0], "vreps", "Bootstrap replications", 200, 20, 10000, step=50, off=k["vce"] == "jack"), o.int(c[1], "vseed", "Random seed", 1, 0)
    return v, lambda p, cb=None, df=x.df, **q: eg.GMM(df, "_id", "_t", v, p, ex, cb=cb, **(k | q)), p, e


def _two(v):
    if len(v) < 2:
        st.warning("Choose at least two variables.")
        st.stop()


def page_gmm():
    x = panel()
    o = Opt("gmm", x)
    header("GMM and fixed-effects panel VAR", "groups", "The classical panel VAR: common coefficients, unit effects, and instruments from the past of the variables. Best with many units and few periods.", REFS, "xtvar, pvar, xtvar2")
    with st.container(border=True, key="opt_gmm"):
        v, fit, p, e = _inputs(o, x)
    _two(v)
    r = run(o, lambda cb: fit(p, cb))
    if not r:
        return
    m = r["out"]
    x, V, K = r["ctx"], m.yvars, m.K
    g = isinstance(m, eg.GMM)
    R = report(o, r, "Panel VAR by " + ("GMM" if g else "fixed effects"))
    R.cards({"Units": m.N, "Observations": m.n, "Periods per unit": f"{m.Ti.min()} to {m.Ti.max()}"} | ({"Instruments per equation": m.nz, "Hansen test, p": m.pJ if m.full and m.df > 0 else "not available"} if g else {}) | {"Largest root": float(abs(m.roots()[0]))})
    for w in m.warn:
        R.note(w, "warning")
    if g and m.full and m.nz > m.N:
        R.note(f"There are more instruments ({m.nz}) than units ({m.N}). The Hansen test loses power. Collapse the instruments or limit their lags.", "warning")
    if not g and m.n / m.N < 15 and m.method != "hk":
        R.note("With few periods, fixed effects estimates of a dynamic model are biased (Nickell 1981). Compare them with GMM or with the Hahn-Kuersteiner correction.", "warning")
    un = [x.unit(i) for i in m.ids]
    t = st.tabs(["Coefficients", "Impulse responses", "Variance decomposition", "Granger causality", "Stability", "Unit effects and residuals", "Forecast"], key=o.k("tabs"))
    with t[0]:
        a, n = coef_table(m.B, m.se(), V, m.lab)
        R.table(a, "Panel VAR coefficients", "Equations in columns, standard errors in parentheses. " + (_vnote(m) if g else {"ols": "Classical", "cluster": "Clustered by unit", "boot": "Bootstrap over units"}[m.vce] + " standard errors.") + " * p<0.10, ** p<0.05, *** p<0.01.", numbers=n)
        if g:
            R.table(pd.DataFrame([["Hansen J", m.J if m.full else np.nan], ["Degrees of freedom", m.df], ["p-value", m.pJ], ["Instruments per equation", m.nz], ["Moment conditions", m.nz * K], ["Rank of the weight matrix", m.rank]], columns=["Test of overidentifying restrictions", "Value"]),
                    "Instruments and overidentification", "H0: the instruments are valid. A p-value very close to 1 is a sign of too many instruments (Roodman 2009).")
        S, s = m.Sigma, np.sqrt(np.diag(m.Sigma))
        R.table(pd.DataFrame(np.column_stack([S]), columns=V).assign(Variable=V)[["Variable"] + V], "Residual covariance matrix")
        R.fig(pl.heat(S / np.outer(s, s), V, V, "Correlation", -1, 1, mid=0), "Residual correlations", data=pd.DataFrame(S / np.outer(s, s), index=V, columns=V).reset_index(names="Variable"))
    with t[1]:
        _irf(x, R, m, V)
    with t[2]:
        _fevd(x, R, m, V)
    with t[3]:
        w = m.granger()
        R.table(pd.DataFrame([[V[int(a)], "all others" if b < 0 else V[int(b)], c, int(d), pv] for a, b, c, d, pv in w], columns=["Equation", "Excluded variable", "chi2", "df", "p-value"]), "Granger causality",
                "Wald tests. H0: the lags of the excluded variable have no effect in the equation.")
        P2 = np.full((K, K), np.nan)
        for a, b, _, _, pv in w:
            if b >= 0:
                P2[int(b), int(a)] = pv
        R.fig(pl.heat(P2, V, V, "p-value", 0, 1, xtitle="Equation (effect)", ytitle="Excluded variable (cause)"), "Granger causality: p-values", data=pd.DataFrame(P2, columns=V, index=V).reset_index(names="Cause"))
        l = m.lagexclusion()
        R.table(pd.DataFrame([[int(a), "all equations" if b < 0 else V[int(b)], c, int(d), pv] for a, b, c, d, pv in l], columns=["Lag", "Equation", "chi2", "df", "p-value"]), "Lag exclusion", "Wald tests. H0: all coefficients at that lag are zero.")
    with t[4]:
        z = m.roots()
        R.table(pd.DataFrame({"Real part": z.real, "Imaginary part": z.imag, "Modulus": abs(z)}), "Roots of the companion matrix", "The panel VAR is stable when every modulus is below one." + (" This one is stable." if abs(z[0]) < 1 else " This one is not stable: use responses and decompositions with care."))
        R.fig(pl.unitcircle(z), "Roots and the unit circle")
    with t[5]:
        R.table(pd.DataFrame(m.fe, columns=V).assign(Unit=un)[["Unit"] + V], "Unit effects")
        R.fig(pl.hists(m.fe.T, V), "Distribution of the unit effects")
        e_ = m.resid
        i, s = np.nonzero(np.isfinite(e_).all(2))
        t0 = int(x.df._t.min())
        q = pd.DataFrame(e_[i, s], columns=[f"Residual {a}" for a in V])
        q.insert(0, "Period", [x.tlab(t0 + b) for b in s])
        q.insert(0, "Unit", [un[a] for a in i])
        R.table(q, "Residuals", "Residuals in levels, after the unit effects.")
        R.fig(pl.hists([e_[i, s, j] for j in range(K)], V), "Distribution of the residuals")
    with t[6]:
        c = st.columns([2, 1, 1])
        u = c[0].selectbox("Unit", range(m.N), format_func=lambda i: un[i], key=o.k("fu"), persist_state=P)
        H = c[1].number_input("Horizon", 1, 60, 8, key=o.k("fh"), persist_state=P)
        lv = c[2].selectbox("Band level, %", [68, 80, 90, 95], 2, key=o.k("fl"), persist_state=P)
        try:
            f = m.forecast(u, int(H), lv)
        except eg.ModelError as ex:
            st.info(str(ex))
        else:
            t0 = int(x.df._t.min())
            hx = [x.tlab(t0 + a) for a in range(f["origin"] + 1)]
            fx = [x.tlab(t0 + f["origin"] + a + 1) for a in range(int(H))]
            tab = []
            for j, a in enumerate(V):
                lo, hi = f["f"][:, j] - f["z"] * f["se"][:, j], f["f"][:, j] + f["z"] * f["se"][:, j]
                tab.append(pd.DataFrame({"Variable": a, "Period": fx, "Forecast": f["f"][:, j], "Lower": lo, "Upper": hi}))
                R.fig(pl.fan(hx, f["hist"][:f["origin"] + 1, j], fx, [(lo, hi, f"{lv}% band")], f["f"][:, j], name=a, ytitle=a, centername="Forecast"), f"Forecast of {a}: {un[u]}")
            R.table(pd.concat(tab), f"Dynamic forecasts: {un[u]}", "Bands show the uncertainty from future shocks. Other regressors stay at their last value.")
    R.export()


def _vnote(m):
    k = m.o
    return {"wc": "Two-step standard errors with the Windmeijer (2005) correction.", "robust": "Robust standard errors.", "cluster": "Robust standard errors, clustered by unit.", "unadjusted": "Unadjusted GMM standard errors.",
            "boot": "Bootstrap standard errors over units.", "jack": "Jackknife standard errors over units."}[k["vce"]]


def _irf(x, R, m, V):
    o = Opt("gmm_irf", x)
    with st.container(border=True, key="opt_girf"):
        c = st.columns([2, 1, 1, 1.6])
        kd = o.sel(c[0], "kind", "Responses to", {k: a for k, a in SHK.items() if k != "dm" or m.m})
        H = o.int(c[1], "H", "Horizon", 10, 1, 100)
        lv = o.band(c[2])
        bd = o.sel(c[3], "bands", "Bands", {"mc": "Monte Carlo", "boot": "Bootstrap over units", "delta": "Asymptotic (delta method)", "none": "None"})
        c = st.columns([2, 1, 1, 1.6])
        od = c[0].multiselect("Order of the variables", V, V, key=o.k("order"), persist_state=P, disabled=kd != "oirf")
        rp = o.int(c[1], "reps", "Replications", 200, 50, 20000, step=50, off=bd not in ("mc", "boot"))
        sd = o.int(c[2], "seed", "Random seed", 1, 0)
        with c[3]:
            cu = o.tog(st, "cum", "Cumulative responses")
            pc = o.tog(st, "pct", "Percentile bands", bd == "boot", help="Percentiles of the replications instead of the estimate plus or minus their standard deviation.", off=bd not in ("mc", "boot"))
    if len(od) != len(V):
        st.warning("Put every variable in the order.")
        return
    tok = id(m)
    r = run(o, lambda cb: (tok, m.irf(kd, H, cu, [V.index(a) for a in od], None if bd == "none" else bd, rp, lv, pc, sd, cb)), "Compute the responses", extra=(tok, tuple(od)))
    if not r or r["out"][0] != tok:
        return
    z = r["out"][1]
    sn = dict(enumerate(m.exog if z["kind"] == "dm" else V))
    if z["fail"]:
        R.note(f"{z['fail']} replications failed and are left out.", "warning")
    d = pd.DataFrame([[s, k, h, z["irf"][k, s, h], z["lo"][k, s, h], z["hi"][k, s, h]] for s in sn for k in range(m.K) for h in range(z["H"] + 1)], columns=["shock", "response", "step", "est", "lo", "hi"])
    irf_view(o, R, d, sn, dict(enumerate(V)), ("Cumulative responses: " if r["val"]["cum"] else "Impulse responses: ") + SHK[z["kind"]].lower(), f"{r['val']['level']}% band")


def _fevd(x, R, m, V):
    o = Opt("gmm_fevd", x)
    c = st.columns([1, 3])
    H = o.int(c[0], "H", "Horizon", 10, 1, 100)
    od = c[1].multiselect("Order of the variables", V, V, key=o.k("order"), persist_state=P)
    if len(od) != len(V):
        st.warning("Put every variable in the order.")
        return
    F = m.fevd(H, [V.index(a) for a in od])
    K = m.K
    d = pd.DataFrame([[V[k], h] + [100 * F[k, s, h] for s in range(K)] for k in range(K) for h in range(1, H + 1)], columns=["Variable", "Horizon"] + V)
    R.fig(pl.shares(None, list(range(K)), [(f"Shock {V[s]}", CAT[s % 8], "", lambda k, s=s: (np.arange(1, H + 1), F[k, s, 1:])) for s in range(K)], dict(enumerate(V))), "Forecast error variance decomposition", "Shares of the shocks, orthogonalized in the chosen order.", data=d)
    hs = sorted({h for h in (1, 2, 4, 5, 8, 10, 12, 16, 20, 24, 40, H) if h <= H})
    R.table(d[d.Horizon.isin(hs)], "Variance decomposition at selected horizons, %", digits=1)


def page_gmmsel():
    x = panel()
    o = Opt("gmmsel", x)
    header("GMM panel VAR: lags and instruments", "rule", "Model and moment selection criteria for the lag order and for the number of instrument lags, on a common sample.",
           D("Andrews and Lu (2001)", "10.1016/S0304-4076(00)00077-4") + ", " + D("Abrigo and Love (2016)", "10.1177/1536867X1601600314"), "xtvarsoc, pvarsoc")
    with st.container(border=True, key="opt_gmmsel"):
        c = st.columns([1.2, 1.4, 2.4])
        pm = o.int(c[0], "pmax", "Longest lag", 3, 1, 8)
        im = o.int(c[1], "imax", "Most instrument lags to compare", 5, 1, 12)
        v, fit, _, e = _inputs(o, x, True)
    _two(v)

    def go(cb):
        a = fit(pm)
        smp = a.sample if hasattr(a, "sample") else None
        L, I = [], []
        for p in range(pm, 0, -1):
            try:
                q = fit(p, smp=smp)
                L.append([p, q.cd(), q.J, q.df, q.pJ, *q.mmsc()[[1, 0, 2]]])
            except eg.ModelError:
                L.append([p] + [np.nan] * 7)
            cb((pm - p + 1) / (pm + im))
        good = [r for r in L if np.isfinite(r[5])]
        best = int(min(good, key=lambda r: r[6])[0]) if good else 1
        for j in range(1, im + 1):
            try:
                q = fit(best, **({"ivlags": list(range(1 if a.trans == "fod" else best + 1, (1 if a.trans == "fod" else best + 1) + j))} if a.preset == "pvar" else {"maxlag": j}))
                I.append([j, q.nz, q.J, q.df, q.pJ, *q.mmsc()[[1, 0, 2]]])
            except eg.ModelError:
                I.append([j] + [np.nan] * 7)
            cb((pm + j) / (pm + im))
        return dict(L=np.array(L[::-1], float), I=np.array(I, float), best=best, n=a.n, N=a.N)
    r = run(o, go, "Compare the models")
    if not r:
        return
    z = r["out"]
    R = report(o, r, "Lag and moment selection of the GMM panel VAR")
    n = ["AIC", "BIC", "HQIC"]
    pick = lambda A: {a: (int(A[np.nanargmin(A[:, 5 + j]), 0]) if np.isfinite(A[:, 5 + j]).any() else "none") for j, a in enumerate(n)}
    a, b = pick(z["L"]), pick(z["I"])
    R.cards({f"Lags by {k}": s for k, s in a.items()} | {"Units": z["N"], "Observations": z["n"]})
    if "none" in a.values():
        R.note("The criteria need more moment conditions than coefficients and a weight matrix of full rank. Change the number of instruments.", "warning")
    d = pd.DataFrame(z["L"], columns=["Lags", "CD", "Hansen J", "df", "p-value", "MMSC-AIC", "MMSC-BIC", "MMSC-HQIC"]).astype({"Lags": int})
    R.table(d, "Selection of the lag order", "Same sample for every lag order. The smallest value of a criterion is preferred. CD: overall coefficient of determination.")
    R.fig(pl.lines(z["L"][:, 0], z["L"][:, 5:].T, ["MMSC-" + k for k in n], "Criterion", "Lags", markers=True, height=340), "Selection criteria by lag order", data=d)
    d = pd.DataFrame(z["I"], columns=["Instrument lags", "Instruments per equation", "Hansen J", "df", "p-value", "MMSC-AIC", "MMSC-BIC", "MMSC-HQIC"]).astype({"Instrument lags": int})
    R.table(d, f"Selection of the instrument lags, model with {z['best']} lag{'s' if z['best'] > 1 else ''}", "The lag order is the one preferred by MMSC-BIC. Chosen instrument lags: " + ", ".join(f"{k} {s}" for k, s in b.items()) + ".")
    R.fig(pl.lines(z["I"][:, 0], z["I"][:, 5:].T, ["MMSC-" + k for k in n], "Criterion", "Instrument lags", markers=True, height=340), "Selection criteria by number of instrument lags", data=d)
    R.export()
