"""Pages of the panel VARs under cross-sectional dependence (package xtpsvarcsd)."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import core as ec, bayes as eb, tvp as et
from engine.core import ModelError, IC_NAMES, CRIT
from ui import plots as pl
from ui.colors import CAT, resolve_colorscale
from ui.kit import (Opt, P, advanced, bic, cdtab, coef_table, diagtab, frame, header, irf_view, panel, report, run, unit_irf)

DOI = lambda t, d: f"<a href='https://doi.org/{d}' target='_blank'>{t}</a>"
HUANG = DOI("Huang (2008)", "10.1111/j.1368-423X.2008.00240.x")
IRFC = ["shock", "response", "step"]


def W(x, v):
    """Wide data of the engine: Y, unit codes, time codes, number of variables."""
    return ec.wide(x.df, "_id", "_t", v)


def nm(v):
    return dict(enumerate(v))


def lagnames(v, p, pre="L"):
    return [f"{pre}{l}.{a}" for l in range(1, p + 1) for a in v]


def se_of(V, K):
    return np.sqrt(np.maximum(np.diag(V), 0)).reshape(K, -1)


def fctor(o, c, n="factors", label="Common factors", default="ICp2", kmax=5):
    v = o.sel(c, n, label, IC_NAMES + ["Fixed number"], index=IC_NAMES.index(default), help="Chosen by a Bai and Ng (2002) criterion, or fixed by you.")
    return o.int(c, n + "k", "Number of factors", 1, 0, 20) if v == "Fixed number" else v


# ================================================================ diagnostics
def page_csd():
    x, o = panel(), None
    o = Opt("csd", x)
    header("Cross-sectional dependence", "hub", "Are the variables and the VAR residuals correlated across units? Start here: rejection means that the standard mean-group and fixed-effects VARs are not enough.",
           "Pesaran CD, bias-adjusted LM of Pesaran, Ullah and Yamagata, and " + DOI("Bai and Ng (2002)", "10.1111/1468-0262.00273"), "xtpsvarcsd csd")
    with st.container(border=True, key="opt_csd"):
        v, p, d = o.model(order=False, n=3)
        km = o.int(st.columns(4)[0], "kmax", "Largest number of factors", 5, 1, 20)
    r = run(o, lambda cb: (lambda Y, i, t, K: dict(ec.csd(Y, i, K, p, d, km), ids=i))(*W(x, v)), "Run the tests")
    if not r:
        return
    z, V = r["out"], r["val"]["vars"]
    R = report(o, r, "Cross-sectional dependence")
    C = z["cd"]
    R.table(pd.DataFrame({"Variable": V, "Variable: CD": C[:, 0], "Variable: p-value": C[:, 1], "Variable: mean |corr.|": C[:, 3], "Residuals: CD": C[:, 4], "Residuals: p-value": C[:, 5],
                          "Residuals: mean |corr.|": C[:, 7], "Residuals: LMadj": C[:, 8], "LMadj p-value": C[:, 9]}), "Tests of cross-sectional dependence",
            "H0: no cross-sectional dependence. The LM test needs a balanced panel.")
    n = int((C[:, 5] < .05).sum())
    R.note(f"Independence of the VAR residuals is rejected at 5% in {n} of {len(V)} equations. " + ("Use a model that allows for common shocks." if n else "Models that assume independent units are acceptable here."),
           "warning" if n else "success")
    ids = [x.unit(i) for i in z["ids"]]
    e = st.selectbox("Residual correlations of the equation", V, key=o.k("heq"), persist_state=P)
    U = pd.DataFrame(z["resid"][:, V.index(e)::len(V)])
    M = U.corr(min_periods=4).to_numpy(copy=True)
    np.fill_diagonal(M, np.nan)
    R.fig(pl.heat(M, ids, ids, "Correlation", -1, 1, text=len(ids) <= 14), f"Correlation of the residuals across units: {e}", data=pd.DataFrame(M, columns=ids).assign(Unit=ids)[["Unit"] + ids])
    if "ic" in z:
        bic(R, z["ic"], z["khat"], IC_NAMES, "Common factors in the residuals")
    else:
        R.note("The factor criteria need a balanced panel without gaps.")
    R.export()


def page_lagsel():
    x = panel()
    o = Opt("lagsel", x)
    header("Lag length", "straighten", "Information criteria and the general-to-specific test, unit by unit.", "Criteria on a common sample for each unit", "xtpsvarcsd lagsel")
    with st.container(border=True, key="opt_lag"):
        c = st.columns([3, 1, 1.3])
        v = o.multi(c[0], "vars", "Endogenous variables", x.vars, x.vars[:3])
        pm = o.int(c[1], "pmax", "Longest lag", 4, 1, 24)
        d = o.sel(c[2], "det", "Deterministic terms", {1: "Constant", 2: "Constant and trend", 0: "None"})
    if not v:
        return
    r = run(o, lambda cb: (lambda Y, i, t, K: dict(ec.lagsel(Y, i, K, pm, d), ids=i))(*W(x, v)), "Select the lags")
    if not r:
        return
    z, nc = r["out"], ["AIC", "BIC", "HQ", "General to specific"]
    R = report(o, r, "Lag length by unit")
    n = np.arange(1, len(z["counts"]) + 1)
    R.table(pd.concat([pd.DataFrame({"Lags": n}), frame(z["counts"].astype(int), nc)], axis=1), "Number of units that choose each lag length", "Mean over units: " + ", ".join(f"{a} {m:.2f}" for a, m in zip(nc, z["mean"])) + ".")
    R.fig(pl.bars([str(i) for i in n], list(z["counts"].T), "Units", "Lags", nc), "Chosen lag lengths")
    R.table(pd.concat([pd.DataFrame({"Unit": [x.unit(i) for i in z["ids"]]}), frame(z["units"].astype(int), ["Periods"] + nc)], axis=1), "Lag length of each unit")
    R.export()


def _factorfigs(o, R, z, ids, v, x):
    if z["k"]:
        k = z["k"]
        R.fig(pl.panels(x.time(z["ftime"]), [z["factors"][:, j] for j in range(k)], [f"Factor {j + 1}" for j in range(k)], h=220), "Estimated common factors",
              data=pd.DataFrame(z["factors"], columns=[f"Factor {j + 1}" for j in range(k)]).assign(Period=[x.tlab(t) for t in z["ftime"]]))
        L = z["loadings"]
        lab = [f"{x.unit(i)}: {a}" for i in ids for a in v]
        D = pd.DataFrame(L, columns=[f"Factor {j + 1}" for j in range(k)])
        D.insert(0, "Series", lab)
        m = np.nanmax(np.abs(L))
        R.fig(pl.heat(L.T, lab, D.columns[1:], "Loading", -m, m, text=L.size <= 60, height=150 + 50 * k), "Loadings on the common factors", data=D)
    s = z["evshare"]
    R.fig(pl.bars([str(i + 1) for i in range(len(s))], [100 * s], "Share of the variance, %", "Principal component", height=300), "Variance share of the principal components of the residuals")


def page_factors():
    x = panel()
    o = Opt("factors", x)
    header("Number of common factors", "scatter_plot", "How many common shocks drive the VAR residuals? Bai and Ng criteria on the residuals of the unit VARs, with the factors and their loadings.",
           DOI("Bai and Ng (2002)", "10.1111/1468-0262.00273") + ", " + HUANG, "xtpsvarcsd factors")
    with st.container(border=True, key="opt_factors"):
        v, p, d = o.model(order=False, n=3)
        c = st.columns(4)
        km = o.int(c[0], "kmax", "Largest number of factors", 5, 1, 20)
        f = fctor(o, c[1], label="Factors to show")

    def go(cb):
        Y, i, t, K = W(x, v)
        return dict(ec.fmvar(Y, i, t, K, p, d, "ols", f, km, H=1), ids=i)
    r = run(o, go, "Estimate the factors")
    if not r:
        return
    z = r["out"]
    R = report(o, r, "Common factors")
    R.cards({"Factors shown": int(z["k"])} | {n: int(k) for n, k in zip(IC_NAMES, z["khat"])})
    bic(R, z["ic"], z["khat"], IC_NAMES)
    _factorfigs(o, R, z, z["ids"], r["val"]["vars"], x)
    R.export()


# ============================================================== classical models
def _units_tab(R, x, ids, B, SE, eqs, regs, title, o, mean=None, meanse=None):
    """Unit estimates: figure for one coefficient, table of all."""
    lab = [f"{e}: {r}" for e in eqs for r in regs]
    j = st.selectbox("Coefficient (equation: regressor)", range(len(lab)), format_func=lambda i: lab[i], key=o.k("ucoef"), persist_state=P)
    un = [x.unit(i) for i in ids]
    mb = None if mean is None else (mean[j] - 1.96 * meanse[j], mean[j] + 1.96 * meanse[j])
    R.fig(pl.caterpillar(B[:, j], None if SE is None else SE[:, j], un, lab[j], None if mean is None else mean[j], mb), f"{lab[j]}, unit by unit", "Points: units with 95% intervals. Line and band: average over units.")
    R.table(pd.concat([pd.DataFrame({"Unit": un}), pd.DataFrame(B, columns=lab)], axis=1), title)


def page_fmvar():
    x = panel()
    o = Opt("fmvar", x)
    header("Fully modified VAR with common factors", "account_tree", "Heterogeneous panel VAR whose errors share common factors. Works with stationary, integrated and cointegrated variables in levels.",
           HUANG + "; " + DOI("Phillips (1995)", "10.2307/2171721"), "xtpsvarcsd fmvar")
    with st.container(border=True, key="opt_fmvar"):
        v, p, d = o.model()
        c = st.columns(4)
        m = o.sel(c[0], "method", "Estimator", {"fm": "Fully modified (FM)", "ufm": "Iterated FM", "aug": "FM augmented with factors", "ols": "Least squares"})
        f = fctor(o, c[1])
        H = o.int(c[2], "H", "Horizon", 10, 1, 100)
        lv = o.band(c[3])
        with advanced():
            c = st.columns(4)
            km = o.int(c[0], "kmax", "Largest number of factors", 5, 1, 20)
            kn = o.sel(c[1], "kern", "Kernel", {"parzen": "Parzen", "bartlett": "Bartlett", "qs": "Quadratic spectral"})
            bw = o.num(c[2], "bw", "Bandwidth", 5, .5, 100., step=1.)

    def go(cb):
        Y, i, t, K = W(x, v)
        return dict(ec.fmvar(Y, i, t, K, p, d, m, f, km, kn, bw, H, lv), ids=i)
    r = run(o, go)
    if not r:
        return
    z, q = r["out"], r["val"]
    V, K, pp = q["vars"], len(q["vars"]), q["lags"]
    regs = [("LD" if l == 1 else f"L{l}D") + "." + a for l in range(1, pp) for a in V] + ["L." + a for a in V]
    R = report(o, r, "Fully modified panel VAR")
    R.cards({"Units": len(z["ids"]), "Periods used": int(z["Teff"]), "Common factors": int(z["k"]), "Largest root, median": float(np.median(z["roots"])),
             "Residual CD, mean |corr.|": f"{z['cd'][:, 3].mean():.3f}", "After factors": f"{z['cd'][:, 7].mean():.3f}"})
    t = st.tabs(["Coefficients", "Impulse responses", "Common factors", "Diagnostics", "Units"], key=o.k("tabs"))
    with t[0]:
        a, n = coef_table(z["b"].reshape(K, -1), se_of(z["V"], K), V, regs)
        R.table(a, "VAR coefficients, mean over units", "Equations in columns, mean-group standard errors in parentheses. LD. rows: short-run coefficients; L. rows: coefficients of the levels. * p<0.10, ** p<0.05, *** p<0.01.", numbers=n)
    with t[1]:
        lv = q["level"]
        what = st.segmented_control("Centre and band", ["m", "q"], default="m", key=o.k("cb"), required=True,
                                    format_func={"m": f"Mean and {lv}% band", "q": "Median and quartiles of the units"}.get, persist_state=P)
        un = st.toggle("Show every unit", key=o.k("sp"), persist_state=P)
        D = frame(z["irf"], IRFC + ["est", "lo", "hi", "se", "median", "q25", "q75"])
        if what == "q":
            D = D.assign(est=D["median"], lo=D.q25, hi=D.q75)
        irf_view(o, R, D, nm(V), nm(V), "Impulse responses to orthogonal shocks", f"{lv}% band" if what == "m" else "Quartiles", unit_irf(z["irf_units"], K, q["H"]) if un else None, est="Mean" if what == "m" else "Median")
    with t[2]:
        _factorfigs(o, R, z, z["ids"], V, x)
        bic(R, z["ic"], z["khat"], IC_NAMES)
    with t[3]:
        R.table(cdtab(z["cd"], V, ("Residuals", "After factors")), "Cross-sectional dependence of the residuals", "Pesaran CD. H0: no dependence. The factors should bring the correlations close to zero.")
        R.table(pd.DataFrame({"Unit": [x.unit(i) for i in z["ids"]], "Largest root": z["roots"], "Iterations": z["iterations"].astype(int)}), "Roots and iterations by unit")
    with t[4]:
        _units_tab(R, x, z["ids"], z["b_units"], z["se_units"], V, regs, "Coefficients of each unit", o, z["b"], np.sqrt(np.diag(z["V"])))
    R.export()


def page_pool():
    x = panel()
    o = Opt("pool", x)
    header("Mean group and fixed effects", "compare_arrows", "Compares the pooled fixed-effects, mean-group and instrumental-variable panel VARs, and tests whether the slopes are the same in all units.",
           DOI("Rebucci (2010)", "10.1016/j.econmod.2010.03.001"), "xtpsvarcsd pool")
    with st.container(border=True, key="opt_pool"):
        v, p, _ = o.model(det=False)
        c = st.columns(4)
        H = o.int(c[0], "H", "Horizon", 10, 1, 100)
        lv = o.band(c[1])
        rb = o.tog(c[2], "robust", "Cluster-robust FE errors")
        cu = o.multi(c[3], "cum", "Accumulate the responses of", v, help="For variables that enter in first differences.")

    def go(cb):
        Y, i, t, K = W(x, v)
        return dict(ec.pool(Y, i, K, p, rb, H, [a in cu for a in v], lv), ids=i)
    r = run(o, go)
    if not r:
        return
    z, q = r["out"], r["val"]
    V, K, regs = q["vars"], len(q["vars"]), lagnames(q["vars"], q["lags"])
    R = report(o, r, "Mean-group and fixed-effects panel VAR")
    R.cards({"Units": int(z["n"]), "Observations": int(z["nobs"]), "Root, MG": z["root_mg"], "Root, FE": z["root_fe"], "Hausman p-value": z["hausman_p"], "Slope homogeneity p-value": z["delta_p"]})
    t = st.tabs(["Coefficients", "Slope tests", "Impulse responses", "Units"], key=o.k("tabs"))
    with t[0]:
        for e, l, s in (("mg", "Mean group", "standard errors from the dispersion of the units"), ("fe", "Fixed effects", "cluster-robust standard errors" if q["robust"] else "conventional standard errors"),
                        ("iv", "Instrumental variables (Anderson and Hsiao)", "conventional standard errors")):
            a, n = coef_table(z["b_" + e].reshape(K, -1), se_of(z["V_" + e], K), V, regs)
            R.table(a, l, f"Equations in columns, {s} in parentheses. * p<0.10, ** p<0.05, *** p<0.01.", numbers=n)
    with t[1]:
        R.table(pd.DataFrame([["Swamy statistic", z["swamy"], int(z["swamy_df"]), z["swamy_p"]], ["Standardised dispersion (Delta)", z["delta"], np.nan, z["delta_p"]],
                              ["Hausman, MG against FE", z["hausman"], int(z["hausman_df"]), z["hausman_p"]]], columns=["Test", "Statistic", "df", "p-value"]), "Are the slopes the same in all units?",
                "H0: equal slopes." + ("" if z["hausman_pd"] else " V(MG) - V(FE) is not positive definite; the Hausman statistic uses its positive part."))
        R.note("Use FE when the two sets of estimates agree. When they differ, use MG only with about 40 to 60 periods or more; with fewer periods use the hierarchical Bayesian model (Rebucci 2010).")
        R.table(cdtab(z["cd"], V), "Cross-sectional dependence of the residuals")
        n = int((z["cd"][:, 1] < .05).sum())
        if n:
            R.note(f"These estimators assume independent units, which is rejected in {n} of {K} equations. Use the fully modified, hierarchical Bayesian or proxy model instead.", "warning")
    with t[2]:
        D = frame(z["irf"], IRFC + ["est", "lo", "hi", "se", "median", "fe"])
        fe = st.toggle("Add the fixed-effects responses", True, key=o.k("fe"), persist_state=P)
        un = st.toggle("Show every unit", key=o.k("sp"), persist_state=P)
        irf_view(o, R, D, nm(V), nm(V), "Impulse responses to orthogonal shocks", f"{q['level']}% band", unit_irf(z["irf_units"][np.isfinite(z["irf_units"]).all(1)], K, q["H"]) if un else None,
                 ("fe", "Fixed effects") if fe else None, est="Mean group")
    with t[3]:
        ok = np.isfinite(z["b_units"]).all(1)
        _units_tab(R, x, z["ids"][ok], z["b_units"][ok], None, V, regs, "Coefficients of each unit", o, z["b_mg"], np.sqrt(np.diag(z["V_mg"])))
    R.export()


def page_svar():
    x = panel()
    o = Opt("svar", x)
    header("Structural VAR: common and idiosyncratic shocks", "call_split", "Every unit has its own structural VAR. Its shocks are split into a part common to all units and a part of its own. Unbalanced panels are accepted.",
           DOI("Pedroni (2013)", "10.3390/econometrics1020180"), "xtpsvarcsd svar")
    uc = [a for a in x.vars if x.unit_const(a)]
    with st.container(border=True, key="opt_svar"):
        c = st.columns([3, 1.4, 1])
        v = o.multi(c[0], "vars", "Endogenous variables (stationary)", x.vars, x.vars[:2], help="The order matters for the identification. Difference the variables that have a unit root on the data page.")
        ty = o.sel(c[1], "ident", "Identification", {"long": "Long-run (Blanchard and Quah)", "short": "Short-run (Cholesky)"})
        H = o.int(c[2], "H", "Horizon", 20, 1, 100)
        c = st.columns(4)
        p = o.int(c[0], "lags", "Lags (0: chosen by unit)", 0, 0, 24)
        pm = o.int(c[1], "pmax", "Longest lag", 4, 1, 24, off=p > 0)
        cr = o.sel(c[2], "crit", "Lag criterion", {"GTOS": "General to specific", "AIC": "AIC", "BIC": "BIC", "HQ": "HQ"}, off=p > 0)
        cu = o.multi(c[3], "cum", "Accumulate the responses of", v, help="Shows the response of the level when a variable enters in first differences.")
        with advanced():
            c = st.columns(4)
            ql = o.num(c[0], "qlo", "Lower quantile of the units", 25, 1., 49., step=5.)
            qh = o.num(c[1], "qhi", "Upper quantile of the units", 75, 51., 99., step=5.)
            mt = o.int(c[2], "mint", "Fewest periods per unit (0: automatic)", 0, 0, 1000)
            cv = o.multi(c[3], "cov", "Unit characteristics that explain the responses", uc, help="Variables that are constant within a unit. The responses are fitted at the 25th and 75th percentile of the first one.")
            sn = o.text(st, "names", "Shock names, separated by commas (optional)", "")
    if len(v) < 2:
        st.warning("Choose at least two variables.")
        return

    def go(cb):
        Y, i, t, K = W(x, v)
        X = At = None
        if cv:
            X = x.df.groupby("_id")[cv].mean().reindex(i).to_numpy()
            m = np.nanmean(X, 0)
            At = np.array([np.r_[np.nanpercentile(X[:, 0], a), m[1:]] for a in (25, 75)])
        return dict(ec.svar(Y, i, t, K, p, pm, cr, ty, H, [a in cu for a in v], ql / 100, qh / 100, mt, X, At), ids=i, tt=t, At=At)
    r = run(o, go)
    if not r:
        return
    z, q = r["out"], r["val"]
    V, K = q["vars"], len(q["vars"])
    s = [a.strip() for a in q["names"].split(",") if a.strip()]
    SN = s if len(s) == K else [f"Shock {j + 1}" for j in range(K)] if q["ident"] == "long" else V
    L = z["lam"]
    ok = np.isfinite(L).all(1)
    R = report(o, r, "Structural panel VAR")
    R.cards({"Units used": int(z["n"]), "Lags, common VAR": int(z["pbar"]), "Lags by unit, median": float(np.nanmedian(np.where(z["lags"] > 0, z["lags"], np.nan)))} | {f"Common share, {a}": f"{100 * z['lamsum'][j, 6]:.0f}%" for j, a in enumerate(SN)})
    t = st.tabs(["Impulse responses", "Variance decomposition", "Common and own shocks", "Unit characteristics", "Units"], key=o.k("tabs"))
    B = f"Quantiles {q['qlo']:g} and {q['qhi']:g}"
    CO = IRFC + ["est", "lo", "hi", "mean", "se"]
    with t[0]:
        kinds = {"irf": "Composite shocks", "irf_common": "Common shocks", "irf_idio": "Idiosyncratic shocks"}
        kd = st.segmented_control("Responses to", list(kinds), default="irf", format_func=kinds.get, key=o.k("kind"), required=True, persist_state=P)
        c = st.columns(2)
        un = c[0].toggle("Show every unit", key=o.k("sp"), persist_state=P, disabled=kd != "irf")
        mg = c[1].toggle("Add the mean over units", key=o.k("mn"), persist_state=P)
        irf_view(o, R, frame(z[kd], CO), nm(SN), nm(V), f"Responses to {kinds[kd].lower()}", B, unit_irf(z["irf_units"][ok], K, q["H"]) if un and kd == "irf" else None, ("mean", "Mean over units") if mg else None, est="Median over units", key="irf")
    with t[1]:
        F = frame(z["fevd"], IRFC + ["total", "common", "idio"])
        sp = st.toggle("Split into common and idiosyncratic parts", True, key=o.k("split"), persist_state=P)
        g = lambda a, col: lambda rr: (lambda d: (d.step, d[col]))(F[(F.shock == a) & (F.response == rr)])
        segs = [(SN[a] + lab, CAT[a % 8], pat, g(a, col)) for a in range(K) for lab, pat, col in ((("  (common)", "", "common"), ("  (own)", "/", "idio")) if sp else (("", "", "total"),))]
        FF = F.assign(shock=F.shock.astype(int).map(nm(SN)), response=F.response.astype(int).map(nm(V)))
        R.fig(pl.shares(F, range(K), segs, nm(V)), "Forecast error variance decomposition, mean over units", data=FF)
        hs = [h for h in (0, 1, 4, 8, 12, 20) if h <= q["H"]]
        R.table(pd.DataFrame([[V[b], h] + [cc for a in range(K) for cc in (lambda w: [100 * w.common.iloc[0], 100 * w.idio.iloc[0]])(F[(F.shock == a) & (F.response == b) & (F.step == h)])] for b in range(K) for h in hs],
                             columns=["Response", "Horizon"] + [f"{a} ({k})" for a in SN for k in ("common", "own")]), "Variance decomposition, percent", digits=1)
    with t[2]:
        S = z["lamsum"]
        R.table(pd.DataFrame(np.column_stack([S[:, :6], 100 * S[:, 6]]), columns=["Mean", "Median", "q25", "q75", "Minimum", "Maximum", "Common share, %"]).assign(Shock=SN)[["Shock", "Mean", "Median", "q25", "q75", "Minimum", "Maximum", "Common share, %"]],
                "Loadings: correlation of the composite with the common shock", "Common share: average squared loading.", 3)
        j = st.selectbox("Shock", range(K), format_func=lambda a: SN[a], key=o.k("lams"), persist_state=P)
        R.fig(pl.caterpillar(L[ok, j], None, [x.unit(i) for i in z["ids"][ok]], "Loading", S[j, 0], xtitle="Loading on the common shock"), f"Loadings on the common shock by unit: {SN[j]}", "Line: mean over units.")
        E = z["commonshocks"]
        R.fig(pl.panels(x.time(z["tt"]), [E[:, a] for a in range(K)], SN, nc=1, h=170), "Estimated common shocks", data=pd.DataFrame(E, columns=SN).assign(Period=[x.tlab(a) for a in z["tt"]]))
    with t[3]:
        if "fitted" in z:
            G = frame(z["fitted"], ["at"] + IRFC + ["est", "common", "idio"])
            a, b = G[G["at"] == 0], G[G["at"] == 1]
            D = a.assign(high=b.est.to_numpy(), lo=np.nan, hi=np.nan)
            n = q["cov"][0]
            irf_view(o, R, D, nm(SN), nm(V), f"Fitted responses for low and high {n}", "", extra=("high", f"{n} at its 75th percentile ({z['At'][1, 0]:.3g})"), est=f"{n} at its 25th percentile ({z['At'][0, 0]:.3g})", key="fit")
        else:
            st.info("Under More options, choose characteristics that are constant within units. The responses are then regressed on them and shown for units with a low and a high value.")
    with t[4]:
        R.table(pd.DataFrame({"Unit": [x.unit(i) for i in z["ids"]], "Lags": z["lags"].astype(int)} | {f"Loading, {a}": L[:, j] for j, a in enumerate(SN)}), "Lags and loadings by unit", "Units without values have too few periods.", 3)
    R.export()


def page_proxy():
    x = panel()
    o = Opt("proxy", x)
    header("Proxy and recursive SVAR with two-way dependence", "gps_fixed", "Mean-group structural VAR identified by external instruments (proxies) or recursively, with a panel block bootstrap that stays valid when shocks are common to the units and serially dependent.",
           "<a href='https://arxiv.org/abs/2610.11898' target='_blank'>Empting, Öztürk, Maxand and Wagner (2026)</a>", "xtpsvarcsd proxy")
    with st.container(border=True, key="opt_proxy"):
        v, p, d = o.model()
        c = st.columns([1.3, 2.2, 1, 1])
        how = o.sel(c[0], "how", "Identification", {"chol": "Recursive (Cholesky)", "proxy": "External instruments (proxies)"})
        pr = o.multi(c[1], "proxies", "Proxies", [a for a in x.vars if a not in v], help="Series correlated with the shock of interest and not with the other shocks.") if how == "proxy" else []
        H = o.int(c[2], "H", "Horizon", 20, 1, 100)
        lv = o.band(c[3])
        k1, rot, pool = None, "nq", True
        if len(pr) > 1:
            c = st.columns(3)
            k1 = o.int(c[0], "shocks", "Identified shocks", min(len(pr), len(v)), 1, min(len(pr), len(v)))
            rot = o.sel(c[1], "rot", "Rotation", {"nq": "Closest to the proxies (authors)", "mr": "Mertens and Ravn", "jl": "Jentsch and Lunsford", "lt": "Lower triangular"})
        with advanced("Bootstrap and more options"):
            c = st.columns(4)
            reps = o.int(c[0], "reps", "Bootstrap replications", 500, 0, 20000, step=100, help="0 gives mean-group normal bands only.")
            tb = o.int(c[1], "tb", "Time block (-1: T/10)", -1, -1, 500, help="1: independent draws, 0: no resampling over time.")
            ib = o.int(c[2], "ib", "Unit block (-1: N/10)", -1, -1, 500, help="1: independent draws, 0: no resampling of units.")
            seed = o.int(c[3], "seed", "Random seed", 1, 0)
            c = st.columns(4)
            bias = o.sel(c[0], "bias", "Bias correction", {"none": "None", "kilian": "Kilian", "full": "Full"})
            br = o.int(c[1], "breps", "Replications for the bias", 200, 50, 20000, step=50, off=bias == "none")
            hall = o.tog(c[2], "hall", "Hall intervals")
            mle = o.tog(c[3], "mle", "Divide covariances by T")
            c = st.columns(4)
            if how == "proxy":
                pool = not o.tog(c[0], "nopool", "Identify each unit by itself")
            cu = o.multi(c[1], "cum", "Accumulate the responses of", v)
    if how == "proxy" and not pr:
        st.warning("Choose at least one proxy.")
        return

    def go(cb):
        A, i, t, K0 = ec.wide(x.df, "_id", "_t", v + pr)
        K, G = len(v), A.reshape(len(A), len(i), K0)
        Y = G[:, :, :K].reshape(len(A), -1)
        PR = G[:, :, K:].reshape(len(A), -1) if pr else None
        tot = (reps + (br if bias != "none" else 0)) or 1

        class Prog(list):
            def __setitem__(s, j, a):
                list.__setitem__(s, j, a)
                cb(a / tot)
        return dict(ec.proxy(Y, i, K, PR, p, d, 0 if mle else 1, k1, rot, pool, H, [a in cu for a in v], reps, None if tb < 0 else tb, None if ib < 0 else ib, bias, br, hall, lv, seed, Prog([0])), ids=i)
    r = run(o, go)
    if not r:
        return
    z, q = r["out"], r["val"]
    V, K, K1 = q["vars"], len(q["vars"]), z["K1"]
    SN = V if q["how"] == "chol" else [q["proxies"][0]] if K1 == 1 else [f"Shock {j + 1}" for j in range(K1)]
    R = report(o, r, "Structural panel VAR with proxies" if q["how"] == "proxy" else "Recursive structural panel VAR")
    R.cards({"Units": len(z["ids"]), "Periods used": int(z["T"]), "Replications": int(z["reps"]), "Time block": int(z["tblock"]), "Unit block": int(z["iblock"]), "Largest root, median": float(np.median(z["roots"]))})
    t = st.tabs(["Impulse responses", "Variance decomposition", "Coefficients", "Impact and strength", "Units"], key=o.k("tabs"))
    with t[0]:
        D = frame(z["irf"], IRFC + ["est", "b0", "b1", "bse", "m0", "m1", "p0", "p1"])
        lv = q["level"]
        ops = ({"b": f"{lv}% bootstrap band"} if z["reps"] else {}) | {"m": f"{lv}% mean-group normal band", "p": f"{lv}% range of the units"}
        w = st.segmented_control("Band", list(ops), default=list(ops)[0], format_func=ops.get, key=o.k(f"band{len(ops)}"), required=True, persist_state=P)
        un = st.toggle("Show every unit", key=o.k("sp"), persist_state=P)
        irf_view(o, R, D.assign(lo=D[w + "0"], hi=D[w + "1"]), nm(SN), nm(V), "Structural impulse responses", ops[w].capitalize(), unit_irf(z["irf_units"], K, q["H"]) if un else None, est="Mean group")
    with t[1]:
        if "fevd" in z:
            F = frame(z["fevd"], IRFC + ["share"])
            g = lambda a: lambda rr: (lambda d: (d.step, d.share))(F[(F.shock == a) & (F.response == rr)])
            R.fig(pl.shares(F, range(K), [(SN[a], CAT[a % 8], "", g(a)) for a in range(K)], nm(V)), "Forecast error variance decomposition, mean over units",
                  data=F.assign(shock=F.shock.astype(int).map(nm(SN)), response=F.response.astype(int).map(nm(V))))
        else:
            st.info("The variance decomposition needs all the shocks: use as many shocks as variables.")
    regs = lagnames(V, q["lags"])
    kd = {0: 0, 1: 1, 2: 2}[q["det"]]
    dn = ["Constant", "Trend"][:kd]
    with t[2]:
        a, n = coef_table(z["b"].reshape(K, -1), se_of(z["V"], K), V, dn + regs)
        R.table(a, "VAR coefficients, mean over units", "Equations in columns, mean-group standard errors in parentheses. * p<0.10, ** p<0.05, *** p<0.01.", numbers=n)
        R.table(cdtab(z["cd"], V), "Cross-sectional dependence of the residuals", "Pesaran CD. The bootstrap allows for this dependence.")
    with t[3]:
        a, n = coef_table(z["B"].T, z["B_se"].T, SN, V)
        R.table(a.rename(columns={"Regressor": "Response"}), "Mean-group impact matrix", "Response of the row variable to the column shock, standard errors over units in parentheses.", numbers=n)
        s = np.atleast_1d(z["strength"]) if z["strength"] is not None else np.array([])
        if q["how"] == "proxy" and s.size:
            R.table(pd.DataFrame({"Singular value": np.arange(1, s.size + 1), "Covariance of shocks and proxies": s.ravel()}), "Strength of the proxies", "Values near zero mean weak proxies.")
    with t[4]:
        _units_tab(R, x, z["ids"], z["b_units"], None, V, dn + regs, "Coefficients of each unit", o, z["b"], np.sqrt(np.diag(z["V"])))
    R.export()


def page_causality():
    x = panel()
    o = Opt("causality", x)
    header("Granger causality with common factors", "conversion_path", "Tests of Granger non-causality in heterogeneous panels. Common factors are removed first; the lag-augmented VAR in levels needs no unit-root or cointegration pre-test.",
           DOI("Nazlioglu and Karul (2024)", "10.1007/s00181-024-02589-w"), "xtpsvarcsd causality")
    uc = [a for a in x.vars if x.unit_const(a)]
    with st.container(border=True, key="opt_caus"):
        c = st.columns([3, 1.5, 1.3])
        v = o.multi(c[0], "vars", "Variables (in levels)", x.vars, x.vars[:2])
        m = o.sel(c[1], "method", "Removal of common factors", {"panic": "PANIC (principal components)", "panicca": "PANICCA (cross-section averages)", "none": "None"})
        d = o.sel(c[2], "det", "Deterministic terms", {1: "Constant", 2: "Constant and trend"})
        c = st.columns(4)
        p = o.int(c[0], "lags", "Lags (0: chosen by unit)", 0, 0, 24)
        pm = o.int(c[1], "pmax", "Longest lag", 4, 1, 24, off=p > 0)
        cr = o.sel(c[2], "crit", "Lag criterion", CRIT, index=1, off=p > 0)
        dm = o.int(c[3], "dmax", "Highest order of integration", 1, 0, 3, help="Extra lags added to the VAR in levels.")
        with advanced():
            c = st.columns(4)
            f = fctor(o, c[0]) if m == "panic" else "ICp2"
            km = o.int(c[1], "kmax", "Largest number of factors", 5, 1, 20)
            dv = o.sel(c[2], "dvar", "Order of integration by unit", ["Same for all"] + uc, help="A variable, constant within units, that holds the order for each unit.")
            ml = o.tog(c[3], "mle", "Divide covariances by T")
    if len(v) < 2:
        st.warning("Choose at least two variables.")
        return

    def go(cb):
        Y, i, t, K = W(x, v)
        D = dm if dv == "Same for all" else x.df.groupby("_id")[dv].first().reindex(i).to_numpy()
        return dict(ec.causality(Y, i, K, m, d, f, km, p, pm, cr, D, ml), ids=i)
    r = run(o, go, "Run the tests")
    if not r:
        return
    z, q = r["out"], r["val"]
    V, T = q["vars"], z["table"]
    H0 = [f"{V[int(a)]} does not cause {V[int(b)]}" for a, b in T[:, :2]]
    R = report(o, r, "Panel Granger causality")
    R.cards({"Units": len(z["ids"]), "Common factors removed": int(z["k"]), "Rejections at 5%": f"{int((T[:, 3] < .05).sum())} of {len(T)}"})
    R.table(pd.DataFrame({"Null hypothesis": H0, "P": T[:, 2], "p-value": T[:, 3], "Pm": T[:, 4], "p-value of Pm": T[:, 5], "Units": T[:, 6].astype(int), "Units rejecting at 5%, %": 100 * T[:, 7]}), "Panel tests of Granger non-causality",
            "P: Fisher statistic, chi-squared with 2N degrees of freedom. Pm: its standardised version, for large N. Wald tests from a lag-augmented VAR in levels, unit by unit.")
    un = [x.unit(i) for i in z["ids"]]
    U = z["units"]
    pv = U[:, 3::2]
    R.fig(pl.heat(pv.T, un, H0, "p-value", 0, 1, text=pv.size <= 150), "p-values unit by unit", data=pd.DataFrame(pv, columns=H0).assign(Unit=un)[["Unit"] + H0])
    R.table(pd.DataFrame({"Unit": un, "Lags": U[:, 0].astype(int), "Extra lags": U[:, 1].astype(int)} | {f"{h}: {w}": U[:, 2 + 2 * j + k] for j, h in enumerate(H0) for k, w in enumerate(("W", "p"))}), "Wald statistic of each unit")
    R.table(cdtab(z["cd"], V, ("Changes",)), "Cross-sectional dependence of the changes of the variables", "When independence is rejected, remove the common factors.")
    if q["method"] == "none" and (z["cd"][:, 1] < .05).any():
        R.note("Independence is rejected: remove the common factors with PANIC or PANICCA.", "warning")
    if "ic" in z:
        bic(R, z["ic"], z["khat"], IC_NAMES)
    R.export()


# ================================================================ Bayesian models
def fc_view(o, R, x, z, ids, V, level, Y):
    """Forecast, turning points and accuracy of the Bayesian models."""
    if "forecast" not in z:
        st.info("Set a forecast horizon, or periods to hold out, and run the model again.")
        return
    F = frame(z["forecast"], ["unit", "var", "step", "mean", "sd", "median", "lo", "hi", "actual"])
    c = st.columns(2)
    u = c[0].selectbox("Unit", list(ids), format_func=x.unit, key=o.k("fu"), persist_state=P)
    g = c[1].selectbox("Variable", range(len(V)), format_func=lambda i: V[i], key=o.k("fv"), persist_state=P)
    a = F[(F.unit == u) & (F["var"] == g)]
    d = x.df[(x.df._id == u) & (x.df._t <= z["origin"])].tail(24)
    R.fig(pl.fan(x.time(d._t), d[V[g]].to_numpy(), x.time(z["origin"] + a.step), [(a.lo.to_numpy(), a.hi.to_numpy(), f"{level}% band")], a["median"].to_numpy(), a.actual.to_numpy(), ytitle=V[g], centername="Posterior median"), f"Forecast of {V[g]}: {x.unit(u)}")
    T = F.assign(unit=[x.unit(i) for i in F.unit], var=[V[int(i)] for i in F["var"]], step=F.step.astype(int), Period=[x.tlab(z["origin"] + s) for s in F.step])
    T = T.rename(columns=dict(unit="Unit", var="Variable", step="Step", mean="Mean", sd="S.D.", median="Median", lo="Lower", hi="Upper", actual="Actual"))[["Unit", "Variable", "Period", "Step", "Median", "Lower", "Upper", "Mean", "S.D.", "Actual"]]
    R.table(T, "Forecasts of all units", f"Posterior distribution, {level}% bands.")
    tp = frame(z["turning"], ["unit", "var", "step", "down", "up"])
    h = st.slider("Turning point at step", 1, int(z["horizon"]), 1, key=o.k("ts"), persist_state=P) if z["horizon"] > 1 else 1
    b = tp[(tp["var"] == g) & (tp.step == h)]
    R.fig(pl.turning([x.unit(i) for i in b.unit], b.down.to_numpy(), b.up.to_numpy()), f"Probability of a turning point in {V[g]}, step {h}",
          "Downturn: two rises before a peak and a fall after it. Upturn: the reverse.", data=b.assign(unit=[x.unit(i) for i in b.unit], var=V[g]))
    if "accuracy" in z:
        A = frame(z["accuracy"], ["Variable", "Step", "RMSE", "MAD", "Theil U"])
        R.table(A.assign(Variable=[V[int(i)] for i in A.Variable], Step=A.Step.astype(int)), "Forecast accuracy in the periods held out", "Theil U below one: better than a random walk.", 3)


def big_irf(o, R, z, x, ids, V, level, shk):
    """Responses when the shocks and the responses belong to every variable of every unit."""
    G = len(V)
    name = {i * G + g: f"{x.unit(u)}: {V[g]}" for i, u in enumerate(ids) for g in range(G)}
    D = frame(z["irf"], IRFC + ["est", "lo", "hi", "mean", "sd"])
    s = sorted(D.shock.unique().astype(int))
    st.caption("Shocks and responses belong to a variable of a unit, so a shock in one unit can reach the others.")
    irf_view(o, R, D, {i: name[i] for i in s}, name, "Impulse responses across units", f"{level}% credible band", est="Posterior median", maxs=1, maxr=min(9, 3 * G))


def shockunit(o, c, x):
    n = {0: "All units"} | {i + 1: x.unit(u) for i, u in enumerate(sorted(set(x.df._id)))}
    return o.sel(c, "shk", "Shocks that start in", n, index=1)


def page_hbayes():
    x = panel()
    o = Opt("hbayes", x)
    header("Hierarchical Bayesian VAR with factors", "stacks", "Unit VARs shrunk towards common coefficients; the data choose how much. Common factors capture cross-sectional dependence. Suited to short panels.",
           "Gilhooly, Weale and Wieladek (2012), Bank of England", "xtpsvarcsd hbayes")
    with st.container(border=True, key="opt_hb"):
        v, p, d = o.model()
        c = st.columns(4)
        same = o.sel(c[0], "fmode", "Factors", {"same": "Same number in every equation", "own": "Number for each equation"})
        nf = o.int(c[1], "nf", "Factors per equation", 1, 0, 10) if same == "same" else [int(a) for a in o.nums(c[1], "nfs", "Factors, one number per variable", " ".join("1" for _ in v), len(v), -1)]
        idn = o.sel(c[2], "ident", "Identification", {"short": "Short-run (Cholesky)", "long": "Long-run", "mixed": "Mixed (first half long-run)"})
        H = o.int(c[3], "H", "Horizon", 20, 1, 100)
        mc = o.chain(5000, 2500, 5)
        with advanced():
            c = st.columns(4)
            lv = o.band(c[0], 68)
            sp = o.sel(c[1], "sigprior", "Prior of the residual covariance", {"auto": "Automatic", "weak": "Weakly informative", "diffuse": "Diffuse (original paper)"},
                       help="Automatic uses the weakly informative prior when there are factors. With factors, the diffuse prior lets a unit's covariance collapse to a singular matrix.")
            pl_ = o.tog(c[2], "pooled", "Same coefficients in all units")
            cu = o.multi(c[3], "cum", "Accumulate the responses of", v)
            c = st.columns(4)
            s0 = o.num(c[0], "s0", "Prior of λ: scale", 0, 0., None, step=.01)
            v0 = o.num(c[1], "v0", "Prior of λ: degrees of freedom", -1, -1., None, step=1.)
            hd = o.tog(c[2], "hd", "Historical decomposition", True)
            ts = sorted(set(x.df._t))
            hs = o.sel(c[3], "hds", "Decomposition starts after", {None: "The first period"} | {t: x.tlab(t) for t in ts}, off=not hd)

    def go(cb):
        Y, i, t, K = W(x, v)
        return dict(eb.hbayes(Y, i, t, K, p, d, nf, prior=(s0, v0), pooled=pl_, ident=idn, H=H, cum=[a in cu for a in v], level=lv, hd=hd, hdstart=hs, sigprior=sp, cb=cb, **mc), ids=i)
    r = run(o, go)
    if not r:
        return
    z, q = r["out"], r["val"]
    V, K, regs, lv = q["vars"], len(q["vars"]), lagnames(q["vars"], q["lags"]), q["level"]
    SN = V if q["ident"] == "short" else [f"Shock {j + 1}" for j in range(K)]
    R = report(o, r, "Hierarchical Bayesian panel VAR")
    R.cards({"Units": len(z["ids"]), "Periods per unit": f"{z['Tbar']:.1f}", "Factors": int(z["nF"]), "Draws kept": int(z["kept"]), "Heterogeneity λ, median": z["lam"][2], "Largest root, median": float(np.nanmedian(z["roots"]))})
    t = st.tabs(["Impulse responses", "Coefficients", "Common factors", "Historical decomposition", "Units", "Diagnostics"], key=o.k("tabs"))
    with t[0]:
        un = st.toggle("Show every unit", key=o.k("sp"), persist_state=P)
        irf_view(o, R, frame(z["irf"], IRFC + ["est", "lo", "hi", "mean", "sd"]), nm(SN), nm(V), "Average response over units", f"{lv}% credible band", unit_irf(z["irf_units"], K, q["H"]) if un else None, est="Posterior median")
    with t[1]:
        a, n = coef_table(z["b"][:, 0].reshape(K, -1), z["b"][:, 1].reshape(K, -1), V, regs)
        R.table(a, "Common coefficients", "Posterior means, posterior standard deviations in parentheses. Stars compare the mean with its standard deviation (normal approximation).", numbers=n)
        l = z["lam"]
        R.table(pd.DataFrame([["λ"] + list(l)], columns=["Parameter", "Mean", "S.D.", "Median", "Lower", "Upper"]), "Heterogeneity across units", f"λ near zero: units almost alike. {lv}% credible band.")
    with t[2]:
        if z["nF"]:
            nn = [f"Factor {j + 1} ({V[z['factoreq'][j]]})" for j in range(z["nF"])]
            R.fig(pl.panels(x.time(z["ftime"]), [z["factors"][:, j] for j in range(z["nF"])], nn, h=220), "Common factors, posterior means", data=pd.DataFrame(z["factors"], columns=nn).assign(Period=[x.tlab(a) for a in z["ftime"]]))
            L = z["loadings"]
            m = np.nanmax(np.abs(L))
            un = [x.unit(i) for i in z["ids"]]
            R.fig(pl.heat(L.T, un, nn, "Loading", -m, m, height=150 + 50 * len(nn)), "Factor loadings, posterior means", data=pd.DataFrame(L, columns=nn).assign(Unit=un)[["Unit"] + nn])
        else:
            st.info("The model was estimated without factors.")
    with t[3]:
        if "hd" in z:
            c = st.columns(2)
            u = c[0].selectbox("Unit", list(z["ids"]), format_func=x.unit, key=o.k("hu"), persist_state=P)
            e = c[1].selectbox("Variable", range(K), format_func=lambda i: V[i], key=o.k("hv"), persist_state=P)
            A = z["hd"][(z["hd"][:, 0] == u) & (z["hd"][:, 2] == e)]
            cn = (["Common factors"] if z["nF"] else []) + [f"Shock: {s}" for s in SN]
            C = A[:, 5:] if z["nF"] else A[:, 6:]
            R.fig(pl.histdec(x.time(A[:, 1]), [C[:, j] for j in range(C.shape[1])], cn, A[:, 3] - A[:, 4]), f"Historical decomposition of {V[e]}: {x.unit(u)}",
                  data=pd.DataFrame(C, columns=cn).assign(Period=[x.tlab(a) for a in A[:, 1]], Series=A[:, 3], Baseline=A[:, 4]))
            S = 100 * (z["hdshare"] if z["nF"] else z["hdshare"][:, 1:])
            R.table(pd.concat([pd.DataFrame({"Variable": V}), pd.DataFrame(S, columns=cn)], axis=1), "Share of the squared contributions, percent", digits=1)
        else:
            st.info("Turn on the historical decomposition under More options.")
    with t[4]:
        _units_tab(R, x, z["ids"], z["b_units"], z["sd_units"], V, regs, "Posterior means by unit", o, z["b"][:, 0], z["b"][:, 1])
    with t[5]:
        R.table(diagtab(z["diag"], ["λ"]), "Convergence of the chain", "Geweke z beyond ±2 or a high autocorrelation: use more draws.")
        R.fig(pl.chain(z["chain"], ["λ"]), "Chain of the heterogeneity parameter λ")
        if "cd" in z:
            R.table(cdtab(z["cd"], V, ("Residuals", "After factors")), "Cross-sectional dependence of the residuals")
    R.export()


def page_s4():
    x = panel()
    o = Opt("s4", x)
    header("Restriction search (S4)", "manage_search", "One large VAR of all units, in which stochastic search finds the restrictions: no dynamic links, no links between the errors, and equal coefficients between units.",
           DOI("Koop and Korobilis (2016)", "10.1016/j.euroecorev.2015.09.006"), "xtpsvarcsd s4")
    mode = {"search": "Search", "off": "Do not impose", "on": "Impose"}
    with st.container(border=True, key="opt_s4"):
        v, p, d = o.model()
        c = st.columns(4)
        di = o.sel(c[0], "di", "No dynamic interdependency", mode)
        si = o.sel(c[1], "si", "No static interdependency", mode)
        cs = o.sel(c[2], "csh", "Cross-section homogeneity", mode)
        H = o.int(c[3], "H", "Horizon", 10, 1, 60)
        mc = o.chain(5000, 2500, 5)
        with advanced():
            c = st.columns(4)
            hy = o.sel(c[0], "hyper", "Prior values", {"empirical": "Empirical application", "montecarlo": "Monte Carlo study"})
            sa = o.sel(c[1], "sampler", "Sampler", {"exact": "Exact", "paper": "As in the paper"})
            sk = shockunit(o, c[2], x)
            lv = o.band(c[3], 68)
            sd = o.tog(c[0], "std", "Standardise the data", True)

    def go(cb):
        Y, i, t, K = W(x, v)
        return dict(eb.s4(Y, i, K, p, d, di, si, cs, eb.S4_HYPER[hy], H=H, shk=sk, standardize=sd, sampler=sa, level=lv, cb=cb, **mc), ids=i)
    r = run(o, go, note="The model has one equation for each variable of each unit. With many units, choose fewer variables or a subset of units on the data page.")
    if not r:
        return
    z, q = r["out"], r["val"]
    V, G, un = q["vars"], len(q["vars"]), [x.unit(i) for i in z["ids"]]
    R = report(o, r, "Panel VAR with restriction search")
    R.cards({"Units": len(un), "Equations": len(un) * G, "Periods used": int(z["T"]), "DIC": f"{z['dic']:.1f}", "Effective parameters": f"{z['pd']:.1f}", "Largest root": z["maxroot"]})
    t = st.tabs(["Restrictions", "Impulse responses", "Coefficients", "Diagnostics"], key=o.k("tabs"))
    with t[0]:
        for k, l, n in (("p_di", "No dynamic link", "Probability that lags of the column unit do not enter the row unit."), ("p_csh", "Same own dynamics", "Probability that two units have the same own-lag coefficients."),
                        ("p_si", "No error link", "Probability that the errors of two units are not correlated.")):
            m = q[k[2:]]
            if m == "search":
                R.fig(pl.heat(z[k], un, un, "Probability", 0, 1, xtitle="Unit", ytitle="Unit"), l, n + " Values above 0.50 favour the restriction.", data=pd.DataFrame(z[k], columns=un).assign(Unit=un)[["Unit"] + un])
            else:
                R.note(f"{l}: " + ("imposed for all pairs." if m == "on" else "not imposed."))
    with t[1]:
        big_irf(o, R, z, x, z["ids"], V, q["level"], q["shk"])
    with t[2]:
        lab = [f"{u}: {a}" for u in un for a in V]
        L = 1 if q["lags"] == 1 else st.number_input("Lag", 1, q["lags"], 1, key=o.k("lagc"))
        M = len(lab)
        A = z["A"][:, (L - 1) * M:L * M]
        m = np.nanmax(np.abs(A))
        R.fig(pl.heat(A, lab, lab, "Coefficient", -m, m, text=M <= 12, xtitle="Regressor", ytitle="Equation"), f"Coefficients of lag {L}, posterior means", data=pd.DataFrame(A, columns=lab).assign(Equation=lab)[["Equation"] + lab])
        S = z["Sigma"] / np.sqrt(np.outer(np.diag(z["Sigma"]), np.diag(z["Sigma"])))
        R.fig(pl.heat(S, lab, lab, "Correlation", -1, 1, text=M <= 12), "Correlation of the errors, posterior mean")
    with t[3]:
        cn = ["Deviance", "Dynamic restrictions", "Homogeneity restrictions", "Static restrictions"]
        R.table(diagtab(z["diag"], cn), "Convergence of the chain", "Geweke z beyond ±2 or a high autocorrelation: use more draws.")
        R.fig(pl.chain(z["chain"], cn), "Chains")
    R.export()


def page_index():
    x = panel()
    o = Opt("index", x)
    header("Multicountry index VAR", "stacked_line_chart", "The coefficients of a large VAR of all units are driven by a few indexes (common, unit, variable) that may move over time. Gives forecasts, conditional forecasts and turning points.",
           DOI("Canova and Ciccarelli (2009)", "10.1111/j.1468-2354.2009.00554.x"), "xtpsvarcsd index")
    uc = [a for a in x.vars if x.unit_const(a)]
    ids = sorted(set(x.df._id))
    with st.container(border=True, key="opt_index"):
        v, p, _ = o.model(det=False)
        c = st.columns([2, 1, 1, 1])
        cp = o.multi(c[0], "comp", "Indexes", ["common", "unit", "variable"], ["common", "unit", "variable"])
        fh = o.int(c[1], "fc", "Forecast horizon", 0, 0, 60)
        ho = o.int(c[2], "ho", "Periods held out", 0, 0, 60, help="Left out of the estimation to judge the forecasts.")
        H = o.int(c[3], "H", "Response horizon", 10, 1, 60)
        mc = o.chain(4000, 2000, 4)
        with advanced():
            c = st.columns(4)
            tv = o.tog(c[0], "tvp", "Indexes move over time", True)
            s2 = o.tog(c[1], "sigma2", "Add a unit-specific part")
            ch = o.tog(c[2], "chib", "Marginal likelihood of Chib")
            sd = o.tog(c[3], "std", "Standardise the data", True)
            c = st.columns(4)
            pre = o.multi(c[0], "pre", "Predetermined variables", [a for a in x.vars if a not in v], help="Variables common to all units, such as a world price. They enter with one lag.")
            gr = o.sel(c[1], "groups", "Groups of units", ["One group"] + uc, help="A variable, constant within units: one common index for each group.")
            ld = o.sel(c[2], "load", "Loadings", {"own": "Own unit and variable", "all": "Every index in every equation"})
            rho = o.num(c[3], "rho", "Persistence of the indexes", 1, 0., 1., step=.05)
            c = st.columns(4)
            bp = o.nums(c[0], "bprior", "Prior of the changes (a b)", "5 0.5", 2, 0)
            sg = o.nums(c[1], "sprior", "Prior of the unit part (v s)", "1 0.01", 2, 0)
            df = o.int(c[2], "df", "Prior degrees of freedom (0: NG+50)", 0, 0, 10000)
            lv = o.band(c[3], 68)
            sk = shockunit(o, c[0], x)
            ts = sorted(set(x.df._t))
            dt = o.sel(c[1], "date", "Date of the responses", {None: "Last period"} | {a: x.tlab(a) for a in ts[p:]})
            cond = None
            if fh and o.tog(c[2], "cond", "Conditional forecast", help="Fix the future path of some series; the others are forecast given it."):
                st.caption("Type the assumed values. Empty cells are free.")
                E = pd.DataFrame(np.full((len(ids) * len(v), fh), np.nan), columns=[x.tlab(x.df._t.max() - ho + h) for h in range(1, fh + 1)])
                E.insert(0, "Series", [f"{x.unit(i)}: {a}" for i in ids for a in v])
                ed = st.data_editor(E, hide_index=True, disabled=["Series"], key=o.k(f"ced{len(v)}{fh}{ho}"), width="stretch", column_config={k: st.column_config.NumberColumn(k) for k in E.columns[1:]})
                cond = ed.iloc[:, 1:].to_numpy(float)
    bad = [a for a in pre if not x.common(a)]
    if bad:
        st.warning(f"{', '.join(bad)}: not the same in all units. The mean over units in each period is used, because these variables enter as common to all units.")

    def go(cb):
        Y, i, t, K = W(x, v)
        Wd = None
        if pre:
            Wd = x.df.groupby("_t")[pre].mean().reindex(t).to_numpy()
        g = None if gr == "One group" else x.df.groupby("_id")[gr].first().reindex(i).to_numpy()
        return dict(et.index(Y, i, t, K, p, Wd, tuple(int(a in cp) for a in ("common", "unit", "variable")), g, ld, rho, tv, s2, bp, sg, df or None, H=H, forecast=fh, holdout=ho, condition=cond,
                             irfdate=dt, standardize=sd, chib=ch, level=lv, shk=sk, cb=cb, **mc), ids=i, Y=Y, g=g)
    r = run(o, go, extra=None if cond is None else np.nan_to_num(cond, nan=-9e99).tobytes(), note="Large models take a minute or more. Try a few hundred draws first.")
    if not r:
        return
    z, q = r["out"], r["val"]
    V, G, lv = q["vars"], len(q["vars"]), q["level"]
    un = [x.unit(i) for i in z["ids"]]
    names = []
    if "common" in q["comp"]:
        g = [None] if z["g"] is None else np.unique(z["g"])
        names += ["Common" + ("" if a is None else f", group {a:g}") for a in g]
    if "unit" in q["comp"]:
        names += [f"Unit: {a}" for a in un]
    if "variable" in q["comp"]:
        names += [f"Variable: {a}" for a in V]
    names += [f"{w} → {a}" for w in q["pre"] for a in V]
    R = report(o, r, "Multicountry index VAR")
    R.cards({"Units": len(un), "Equations": len(un) * G, "Indexes": int(z["d"]), "Periods used": int(z["T"]), "Log ML, harmonic mean": f"{z['ml_hm']:.1f}", "Schwarz": f"{z['schwarz']:.1f}"}
            | ({"Log ML, Chib": f"{z['ml_chib']:.2f}"} if q["chib"] else {}) | ({"Acceptance rate": f"{z['accept']:.2f}"} if q["sigma2"] else {}))
    t = st.tabs(["Indexes", "Impulse responses", "Forecasts", "Diagnostics"], key=o.k("tabs"))
    with t[0]:
        Th = frame(z["theta"], ["index", "time", "mean", "sd", "median", "lo", "hi"])
        sh = st.multiselect("Indexes to show", range(len(names)), list(range(min(6, len(names)))), format_func=lambda i: names[i], key=o.k("th"), persist_state=P)
        if sh:
            A = [Th[Th["index"] == i] for i in sh]
            R.fig(pl.panels(x.time(A[0].time), [a["median"].to_numpy() for a in A], [names[i] for i in sh], bands=[(a.lo, a.hi) for a in A]), f"Coefficients of the indexes over time, median and {lv}% band",
                  data=pd.concat(A).assign(index=lambda d: [names[int(i)] for i in d["index"]], time=lambda d: [x.tlab(i) for i in d.time]))
        rows = []
        for i, n in enumerate(names):
            a = Th[Th["index"] == i]
            m = a["median"].to_numpy()
            rows.append([n, m[0], m[-1], m.min(), m.max(), a.lo.iloc[-1], a.hi.iloc[-1]])
        R.table(pd.DataFrame(rows, columns=["Index", "First", "Last", "Minimum", "Maximum", "Lower, last", "Upper, last"]), "Index coefficients: posterior medians over time", f"{lv}% credible band for the last period.", 3)
        hn = [n for n, k in (("Common", "common"), ("Unit", "unit"), ("Variable", "variable")) if k in q["comp"]] + (["Predetermined"] if q["pre"] else [])
        hn = [f"Variance of changes: {a}" for a in hn] + ["Variance of the unit-specific part"]
        hy = pd.DataFrame(z["hyper"], columns=["Mean", "S.D.", "Median", "Lower", "Upper"])
        hy.insert(0, "Parameter", hn[:len(hy)])
        R.table(hy if q["sigma2"] else hy.iloc[:-1], "Variances of the coefficient changes", digits=5)
    with t[1]:
        st.caption(f"Responses with the coefficients of {x.tlab(z['irfdate'])}.")
        big_irf(o, R, z, x, z["ids"], V, lv, q["shk"])
    with t[2]:
        fc_view(o, R, x, z, z["ids"], V, lv, z["Y"])
    with t[3]:
        R.table(diagtab(z["diag"], ["Log likelihood"]), "Convergence of the chain", "Geweke z beyond ±2 or a high autocorrelation: use more draws. An acceptance rate between 0.2 and 0.5 is good.")
        c = z["chain"] if q["sigma2"] else z["chain"][:, :-1]
        R.fig(pl.chain(c, ["Log likelihood"] + hn[:c.shape[1] - 1]), "Chains")
    R.export()


def page_tvp():
    x = panel()
    o = Opt("tvp", x)
    header("Time-varying panel VAR for forecasting", "timeline", "Each unit reacts to all units with coefficients that change over time, under a prior that shrinks units towards each other. Made for forecasts and turning points.",
           DOI("Canova and Ciccarelli (2004)", "10.1016/S0304-4076(03)00216-1"), "xtpsvarcsd tvp")
    with st.container(border=True, key="opt_tvp"):
        v, p, d = o.model()
        c = st.columns(4)
        me = o.sel(c[0], "method", "Method", {"gibbs": "Gibbs sampler", "eb": "Empirical Bayes (fast)"})
        fh = o.int(c[1], "fc", "Forecast horizon", 4, 0, 60)
        ho = o.int(c[2], "ho", "Periods held out", 0, 0, 60, help="Left out of the estimation to judge the forecasts.")
        H = o.int(c[3], "H", "Response horizon", 10, 1, 60)
        mc = o.chain(2000, 1000, 2)
        with advanced():
            c = st.columns(4)
            sk = shockunit(o, c[0], x)
            lv = o.band(c[1], 68)
            pm = o.num(c[2], "pm", "Prior mean of the own first lag", 1, -1., 1., step=.1)
            op = o.tog(c[3], "opt", "Search the prior values", off=me != "eb", help="Maximises the predictive density (empirical Bayes only).")
            st.markdown("**Prior values**")
            c = st.columns(5)
            h = [o.num(c[i % 5], f"h{i}", n, a, 0., None, step=.05, fmt="%.4f") for i, (n, a) in enumerate(zip(et.TVP_HNAMES, et.TVP_HYPER))]
            ar = o.tog(c[4], "archon", "Variance follows an ARCH path", off=me != "gibbs")
            av = o.nums(st, "arch", "ARCH values (persistence, scale)", "0 0.1", 2, -1e-9) if ar and me == "gibbs" else None

    def go(cb):
        Y, i, t, K = W(x, v)
        return dict(et.tvp(Y, i, t, K, p, d, me, h, op and me == "eb", arch=av, pm=pm, H=H, forecast=fh, holdout=ho, level=lv, shk=sk, cb=cb, **mc), ids=i, Y=Y)
    r = run(o, go, note="The Gibbs sampler can take a minute or more. Empirical Bayes answers in seconds.")
    if not r:
        return
    z, q = r["out"], r["val"]
    V, G, lv, N = q["vars"], len(q["vars"]), q["level"], len(z["ids"])
    un = [x.unit(i) for i in z["ids"]]
    R = report(o, r, "Time-varying panel VAR")
    R.cards({"Units": N, "Periods used": int(z["T"]), "Coefficients per equation": int(z["k"]), "Draws": int(z["kept"])} | ({"Log predictive density": f"{z['lpd']:.2f}"} if "lpd" in z else {}))
    if z.get("converged") is False:
        R.note("The search for the prior values stopped at its iteration limit.", "warning")
    t = st.tabs(["Forecasts", "Time variation", "Impulse responses", "Coefficients", "Units"], key=o.k("tabs"))
    with t[0]:
        fc_view(o, R, x, z, z["ids"], V, lv, z["Y"])
    with t[1]:
        Th = frame(z["theta"], ["index", "time", "mean", "sd", "median", "lo", "hi"])
        A = [Th[Th["index"] == g] for g in range(G)]
        R.fig(pl.panels(x.time(A[0].time), [a["median"].to_numpy() for a in A], [f"{a}: own first lag" for a in V], bands=[(a.lo, a.hi) for a in A], zero=False, h=280),
              f"Common time variation of the own first lag, median and {lv}% band", data=pd.concat(A).assign(index=lambda d: [V[int(i)] for i in d["index"]], time=lambda d: [x.tlab(i) for i in d.time]))
    with t[2]:
        big_irf(o, R, z, x, z["ids"], V, lv, q["shk"])
    k, M = z["k"], N * G
    own = [(l - 1) * M + g for l in range(1, q["lags"] + 1) for g in range(G)]
    regs = lagnames(V, q["lags"])
    with t[3]:
        B = z["b"].reshape(G, k, 5)
        a, n = coef_table(B[:, own, 0], B[:, own, 1], V, regs)
        R.table(a, "Average unit: coefficients on its own lags at the end of the sample", "Posterior means, posterior standard deviations in parentheses. Stars use a normal approximation.", numbers=n)
        R.table(pd.DataFrame({"Prior value": et.TVP_HNAMES, "Value": z["hyper"]}), "Prior values" + (" found by the search" if q["opt"] and q["method"] == "eb" else ""))
        R.fig(pl.heat(z["SigmaN"] / np.sqrt(np.outer(np.diag(z["SigmaN"]), np.diag(z["SigmaN"]))), un, un, "Correlation", -1, 1, text=N <= 14), "Correlation of the errors across units")
    with t[4]:
        U, SU = (z[a].reshape(N, G, k)[:, :, own].reshape(N, -1) for a in ("b_units", "sd_units"))
        _units_tab(R, x, z["ids"], U, SU, V, regs, "Own-lag coefficients by unit, end of the sample", o, B[:, own, 0].ravel(), B[:, own, 1].ravel())
    R.export()
