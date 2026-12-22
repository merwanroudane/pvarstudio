"""Pages of the panel quantile VAR (package xtpqvar)."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import qvar as eq
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, P, advanced, header, irf_view, panel, report, run
from ui.report import cell, coef_table, stars

D = lambda t, d: f"<a href='https://doi.org/{d}' target='_blank'>{t}</a>"
REFS = (D("Chavleishvili and Manganelli (2024)", "10.1002/jae.3009") + ", " + D("Beutel et al. (2025)", "10.1016/j.jimonfin.2025.103342") + ", " + D("Montes-Rojas (2019)", "10.1111/jtsa.12452"))
EST = {"mg": "Mean group", "mdg": "Median group", "cce": "Common correlated effects (CCE) mean group", "fe": "Fixed effects", "twfe": "Two-way fixed effects", "ife": "Interactive effects"}
IDL = {"coexceed": "Co-exceedance Cholesky", "cm": "Random-coefficient, short run", "cmlr": "Random-coefficient, long run", "ols": "Cholesky of the mean VAR", "recursive": "Recursive structural shock"}


def page_qlag():
    x = panel()
    o = Opt("qlag", x)
    header("Lag length of the quantile VAR", "straighten", "Bayesian information criterion of the quantile VAR over all chosen quantiles, averaged over units.",
           "<a href='https://arxiv.org/abs/2601.04663' target='_blank'>Ando, Hoshino and Tsay (2026)</a>", "xtpqvar lagselect")
    with st.container(border=True, key="opt_qlag"):
        c = st.columns([2.4, 1.6, 1, 1.3, 1.3])
        v = o.multi(c[0], "vars", "Endogenous variables", x.vars, x.vars[:2])
        ex = o.multi(c[1], "exog", "Exogenous variables", [a for a in x.vars if a not in v])
        pm = o.int(c[2], "pmax", "Longest lag", 4, 1, 12)
        q = o.nums(c[3], "q", "Quantiles", "0.1 0.5 0.9", None, 0, 1)
        e = o.sel(c[4], "est", "Estimator", {"mg": "Mean group (own coefficients)", "fe": "Fixed effects"})
    if len(v) < 2:
        st.warning("Choose at least two variables.")
        return
    r = run(o, lambda cb: eq.lagselect(x.df, "_id", "_t", v, pm, sorted(q), ex, e), "Select the lags")
    if not r:
        return
    b = r["out"]
    n = np.arange(1, len(b) + 1)
    R = report(o, r, "Lag length of the panel quantile VAR")
    R.cards({"Chosen lags": int(b.argmin() + 1), "Lowest BIC": float(b.min())})
    R.table(pd.DataFrame({"Lags": n, "BIC": b, "Chosen": ["yes" if i == b.argmin() else "" for i in range(len(b))]}), "Information criterion by lag length", "Common sample for all lag lengths.")
    R.fig(pl.lines(n, [b], ["BIC"], "BIC", "Lags", markers=True, height=320), "BIC by lag length")
    R.export()


def _thetas(o, V, n="th", label="Quantile of", val=.5):
    c = st.columns(min(len(V), 5))
    return [o.num(c[i % len(c)], f"{n}{i}", f"{label} {a}", val, .01, .99, step=.05) for i, a in enumerate(V)]


def _post(o, fn, tok, label, note="", extra=None):
    """Runs a step on the estimated model; results of an earlier model are not shown."""
    r = run(o, lambda cb: (tok, fn(cb)), label, note, extra=(tok, extra))
    if r and r["out"][0] != tok:
        st.info("The model has been estimated again. Compute this step again.")
        return None
    return r


def page_qvar():
    x = panel()
    o = Opt("qvar", x)
    header("Panel quantile VAR", "ssid_chart", "How shocks move the whole distribution, not only the mean: downside and upside risks, quantile impulse responses, stress tests and density forecasts for panels.", REFS, "xtpqvar")
    with st.container(border=True, key="opt_qvar"):
        c = st.columns([2.6, 1.7, .8, 1.4])
        v = o.multi(c[0], "vars", "Endogenous variables", x.vars, x.vars[:2], help="The order matters for recursive shocks: a variable reacts within the period only to the variables placed before it.")
        ex = o.multi(c[1], "exog", "Exogenous variables", [a for a in x.vars if a not in v])
        p = o.int(c[2], "lags", "Lags", 1, 1, 12)
        q = sorted(set(o.nums(c[3], "q", "Quantiles", "0.1 0.5 0.9", None, 0, 1)))
        c = st.columns(3)
        e = o.sel(c[0], "est", "Estimator", EST)
        pooled = e in eq.FEFAM
        me = o.sel(c[1], "method", "Fit", {"qr": "Quantile regression", "bayes": "Bayesian", "sqvar": "Non-crossing (SQVAR)"} if not pooled else {"qr": "Quantile regression"}, help="Bayesian and non-crossing fits work with the mean-group, median-group and CCE estimators.")
        fo = o.sel(c[2], "form", "Form", {"reduced": "Reduced form", "recursive": "Recursive (structural)"})
        k = {}
        if e == "fe":
            c = st.columns(3)
            k["biascorr"] = o.sel(c[0], "spj", "Bias correction", {"": "None", "spj": "Split-panel jackknife"})
            k["vce"] = o.sel(c[1], "vce", "Standard errors", {"": "Kernel sandwich", "cs": "Robust to common shocks"} | ({} if k["biascorr"] else {"boot": "Random-weighted bootstrap"}))
            if k["vce"] == "boot":
                k["reps"] = o.int(c[2], "breps", "Bootstrap replications", 200, 20, 5000, step=50)
        elif pooled:
            c = st.columns(3)
            k["biascorr"] = o.sel(c[0], "spj", "Bias correction", {"": "None", "spj": "Split-panel jackknife"})
            if e == "ife":
                f = o.int(c[1], "fac", "Factors (-1: chosen by criterion)", -1, -1, 10)
                k["factors"] = None if f < 0 else f
                k["rmax"] = o.int(c[2], "rmax", "Largest number of factors", 8, 1, 15, off=f >= 0)
        elif e == "cce":
            cl = o.int(st.columns(3)[0], "crl", "Lags of the cross-section averages (-1: T^(1/3))", -1, -1, 12)
            k["crlags"] = None if cl < 0 else cl
        elif e == "mdg":
            k["reps"] = o.int(st.columns(3)[0], "mreps", "Bootstrap replications", 200, 50, 20000, step=50)
        if me == "bayes":
            c = st.columns(4)
            k["draws"] = o.int(c[0], "draws", "Draws, with burn-in", 5000, 200, 200000, step=500)
            k["burn"] = o.int(c[1], "burn", "Burn-in draws", 2500, 0, 100000, step=500)
            k["thin"] = o.int(c[2], "thin", "Keep one draw in", 1, 1, 50)
            k["loose"] = o.tog(c[3], "loose", "Estimate the overall tightness")
            c = st.columns(4)
            k["prior"] = o.nums(c[0], "prior", "Prior: tightness, cross, constant, decay", "0.2 0.5 100000 1", 4, 0)
            k["ownlag"] = o.num(c[1], "own", "Prior mean of the own first lag", 0, -1., 1., step=.1)
        if me == "sqvar":
            c = st.columns(4)
            k["knots"] = o.int(c[0], "knots", "Inner knots", 2, 0, 10)
            k["sqgrid"] = o.int(c[1], "grid", "Quantile levels in the loss", 30, 5, 99)
        with advanced():
            c = st.columns(4)
            k["mintime"] = o.int(c[0], "mint", "Fewest periods per unit (0: automatic)", 0, 0, 1000, help="Automatic: the larger of 10 and three times the number of coefficients.")
            k["seed"] = o.int(c[1], "seed", "Random seed", 1, 0)
    if len(v) < 2:
        st.warning("Choose at least two variables.")
        return
    r = run(o, lambda cb: eq.QVAR(x.df, "_id", "_t", v, p, q, e, ex, fo, me, cb=cb, **k), "Estimate the model")
    if not r:
        return
    m, V, K = r["out"], r["out"].yvars, r["out"].K
    x = r["ctx"]
    tok = id(m)
    R = report(o, r, "Panel quantile VAR")
    un = [x.unit(i) for i in m.ids]
    R.cards({"Estimator": EST[m.est], "Units": m.N, "Observations": m.n, "Periods per unit": f"{m.Ti.min()} to {m.Ti.max()}"} | ({"Factors": ", ".join(f"{a}: {b}" for a, b in zip(V, m.fac))} if m.fac is not None else {})
            | ({"Lags of the averages": int(m.crlags)} if m.est == "cce" else {}))
    if m.dropped:
        R.note(f"{len(set(x.df._id)) - m.N} units ({m.dropped} observations) have fewer than {m.mintime} usable periods and are left out.", "warning")
    if m.est == "twfe" and m.N * min(m.taus[0], 1 - m.taus[-1]) < 1:
        R.note(f"With {m.N} units, the period effects at the most extreme quantiles fit one unit exactly in every period. Read those quantiles with caution, or use quantiles between {1 / m.N:.2f} and {1 - 1 / m.N:.2f}.", "warning")
    t = st.tabs(["Coefficients", "Quantile impulse responses", "Variance decomposition", "Forecasts and stress tests", "Tests", "Heterogeneity", "Units"], key=o.k("tabs"))
    with t[0]:
        _coefs(o, R, m, V)
    with t[1]:
        ir = _irf(x, R, m, V, tok, un)
    with t[2]:
        _fevd(x, R, m, V, tok, un)
    with t[3]:
        _forecast(x, R, m, V, tok, un)
    with t[4]:
        _tests(x, R, m, V, tok)
    with t[5]:
        _heterog(x, R, m, V, tok, un, ir)
    with t[6]:
        _unitcoef(o, R, m, V, un)
    R.export()


def _coefs(o, R, m, V):
    se = np.sqrt(np.maximum(np.diag(m.V), 0))
    note = {"mg": "standard errors from the dispersion of the units", "cce": "standard errors from the dispersion of the units", "mdg": "bootstrap standard errors over units", "fe": "kernel sandwich standard errors", "twfe": "kernel sandwich standard errors",
            "ife": "sandwich standard errors of Chen, Shin and Zheng (2023)"}[m.est]
    note = {"cs": "standard errors robust to common shocks", "boot": "random-weighted bootstrap standard errors"}.get(m.vce, note)
    if m.N == 1:
        note = {"bayes": "posterior standard deviations", "sqvar": "sieve sandwich standard errors", "qr": "sandwich standard errors joint over equations and quantiles"}[m.method]
    nq = len(m.taus)
    hd = [f"τ = {t:g}" for t in m.taus]
    for a, y in enumerate(V):
        rg = [n for n in m.names(a, not m.pooled)]
        ix = np.array([i for i, l in enumerate(m.lab) if l[0] == a]).reshape(nq, -1)
        tab, num = coef_table(m.b[ix], se[ix], hd, ["Constant" if n == "_cons" else n for n in rg])
        R.table(tab, f"Equation of {y}", f"Quantiles in columns, {note} in parentheses. * p<0.10, ** p<0.05, *** p<0.01.", numbers=num.rename(columns={"Equation": "Quantile"}))
    if nq > 1:
        y = st.selectbox("Equation", range(K := len(V)), format_func=lambda i: V[i], key=o.k("ceq"), persist_state=P)
        rg = m.names(y, not m.pooled)
        ix = np.array([i for i, l in enumerate(m.lab) if l[0] == y]).reshape(nq, -1).T
        R.fig(pl.qcoef(m.taus, m.b[ix], se[ix], ["Constant" if n == "_cons" else n for n in rg], 1.96), f"Coefficients across quantiles: equation of {V[y]}", "Bands: 95%." + (" Add quantiles in the options for a finer picture." if nq < 7 else ""))


def _irf(x, R, m, V, tok, un):
    o, K = Opt("qvar_irf", x), len(V)
    with st.container(border=True, key="opt_qirf"):
        c = st.columns([2, 1.8, 1, 1])
        im = o.multi(c[0], "imp", "Shocks to", V, V[:1])
        idn = o.sel(c[1], "ident", "Identification", IDL)
        H = o.int(c[2], "H", "Horizon", 16, 1, 100)
        lv = o.band(c[3])
        st.caption("Quantile path: the quantile at which each variable evolves after the shock.")
        th = _thetas(o, V)
        c = st.columns([1.3, 1, 1.3, 1.6])
        sz = o.sel(c[0], "size", "Shock size", {"sd": "One standard deviation", "unit": "One structural unit", "num": "A chosen value"})
        val = o.num(c[1], "sval", "Value", 1, None, None, step=.5, off=sz != "num")
        ag = o.sel(c[2], "agg", "Average over units", {"mean": "Mean group", "median": "Median group"}, index=int(m.est == "mdg"), off=m.pooled or m.N == 1)
        cm = o.text(c[3], "cmp", "Compare common quantiles (optional)", "", help="For example 0.1 0.5 0.9: the responses when all the variables follow the same quantile are drawn together.")
        with advanced():
            c = st.columns(4)
            lp = o.tog(c[0], "lp", "Local projections", off=m.pooled, help="Montes-Rojas (2019), Jordà (2005); mean group of the units.") and not m.pooled
            de = o.sel(c[1], "dens", "Density at zero", {"powell": "Powell", "kernel": "Gaussian kernel"}, off=idn != "coexceed")
            rp = o.int(c[2], "reps", "Bootstrap replications (median group)", 500, 50, 20000, step=50)
            bd = o.tog(c[3], "bands", "Confidence bands", True)
            c = st.columns(2)
            gr = o.nums(c[0], "grid", "Quantile grid of the random-coefficient schemes", " ".join(f"{g:g}" for g in eq.CMGRID), None, 0, 1)
            sp = o.num(c[1], "step", "Step of the numerical derivatives", .001, 1e-6, .1, fmt="%.4f", step=.001)
    if not im:
        st.warning("Choose at least one shock.")
        return None
    a = dict(H=H, ident=idn, shocksize=val if sz == "num" else sz, grid=tuple(sorted(gr)), aggregate=ag, level=lv, reps=rp, density=de, step=sp, lp=lp)

    def go(cb):
        try:
            cq = [float(s) for s in cm.replace(",", " ").split()]
            assert all(0 < s < 1 for s in cq)
        except (ValueError, AssertionError):
            raise eq.ModelError("Type the quantiles to compare as numbers between 0 and 1, for example 0.1 0.5 0.9.")
        n = len(im) * (1 + len(cq))
        J = [V.index(s) for s in im]
        A = {j: m.irf(j, th, bands=bd, cb=lambda s, i=i: cb((i + s) / n), **a) for i, j in enumerate(J)}
        C = {(j, s): m.irf(j, s, bands=False, **a)["irf"] for j in J for s in cq}
        return A, C
    r = _post(o, go, tok, "Compute the responses")
    if not r:
        return None
    A, C = r["out"][1]
    q = r["val"]
    z0 = next(iter(A.values()))
    rows = [np.column_stack([np.full((K * (z0["H"] + 1), 1), j), np.repeat(np.arange(K), z0["H"] + 1), np.tile(np.arange(z0["H"] + 1), K)] + [z[s].ravel() for s in ("irf", "lo", "hi", "dlo", "dhi")]) for j, z in A.items()]
    F = pd.DataFrame(np.vstack(rows), columns=["shock", "response", "step", "est", "lo", "hi", "dlo", "dhi"])
    many = len(z0["units"]) > 1
    c = st.columns(2)
    sd = c[0].toggle("Show the dispersion of the units (± one s.d.)", many, key=o.k("sd"), persist_state=P, disabled=not many) and many
    su = c[1].toggle("Show every unit", key=o.k("su"), persist_state=P, disabled=not many) and many
    path = ", ".join(f"{a} {b:g}" for a, b in zip(V, z0["theta"]))
    irf_view(o, R, F, {j: V[j] for j in A}, dict(enumerate(V)), "Quantile impulse responses", f"{q['level']}% band", (lambda s, k: A[s]["units"][:, k]) if su else None, outer=("dlo", "dhi", "± one s.d. of the units") if sd else None,
             est={"mean": "Mean group", "median": "Median group"}[z0["aggregate"]] if many else "Estimate")
    st.caption(f"Quantile path: {path}. " + ("Local projections. " if z0["lp"] else "") + ("Bands by the delta method." if z0["one"] else "Bands from the dispersion of the units."))
    if C:
        cq = sorted({s for _, s in C})
        nr = [(j, k) for j in A for k in range(K)]
        nc = min(3, len(nr)) if len(A) == 1 else K
        f = pl.grid(int(np.ceil(len(nr) / nc)), nc, [f"{V[j]} → {V[k]}" for j, k in nr])
        for i, (j, k) in enumerate(nr):
            for b, s in enumerate(cq):
                f.add_scatter(x=np.arange(z0["H"] + 1), y=C[j, s][k], mode="lines", line=dict(color=CAT[b % 8], width=2.2), name=f"τ = {s:g}", legendgroup=str(s), showlegend=i == 0, hovertemplate="%{y:.4g}", row=i // nc + 1, col=i % nc + 1)
            f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=i // nc + 1, col=i % nc + 1)
        f.update_yaxes(title_text="Response", col=1)
        R.fig(pl.finish(f, 90 + 270 * int(np.ceil(len(nr) / nc)), True), "Responses at common quantiles", "All variables follow the same quantile. Horizon on the horizontal axis.",
              pd.DataFrame([[V[j], V[k], s, h, C[j, s][k, h]] for j, s in C for k in range(K) for h in range(z0["H"] + 1)], columns=["Shock", "Response", "Quantile", "Horizon", "Estimate"]))
    return A


def _fevd(x, R, m, V, tok, un):
    o, K = Opt("qvar_fevd", x), len(V)
    with st.container(border=True, key="opt_qfevd"):
        c = st.columns([1.8, 1, 1.4])
        idn = o.sel(c[0], "ident", "Identification", {k: v for k, v in IDL.items() if k != "recursive"})
        H = o.int(c[1], "H", "Horizon", 12, 1, 100)
        de = o.sel(c[2], "dens", "Density at zero", {"powell": "Powell", "kernel": "Gaussian kernel"}, off=idn != "coexceed")
        th = _thetas(o, V)
    r = _post(o, lambda cb: m.fevd(th, H, idn, density=de, cb=cb), tok, "Compute the decomposition")
    if not r:
        return
    F = r["out"][1]
    u = st.selectbox("Unit", range(len(F)), format_func=lambda i: un[i], key=o.k("u"), persist_state=P) if len(F) > 1 else 0
    hs = np.arange(F.shape[2])
    d = pd.DataFrame([[un[i] if len(F) > 1 else "Panel", V[k], h] + list(100 * F[i, k, h]) for i in range(len(F)) for k in range(K) for h in hs], columns=["Unit", "Response", "Horizon"] + [f"Shock: {a}" for a in V])
    R.fig(pl.shares(None, range(K), [(f"Shock: {V[j]}", CAT[j % 8], "", lambda k, j=j: (hs, F[u, k, :, j])) for j in range(K)], dict(enumerate(V))), "Pseudo variance decomposition" + (f": {un[u]}" if len(F) > 1 else ""),
          "Shares of the cumulated squared quantile responses to unit-variance shocks (Schüler 2020).", d)
    keep = [h for h in (0, 1, 2, 4, 8, 12, 16, 24) if h in hs]
    s = d[(d.Unit == (un[u] if len(F) > 1 else "Panel")) & d.Horizon.isin(keep)]
    R.table(s.drop(columns="Unit"), "Variance decomposition, percent", digits=1)


def _forecast(x, R, m, V, tok, un):
    if m.est in ("cce", "twfe", "ife"):
        st.info("Forecasts are available for the mean-group, median-group and fixed-effects estimators. The other estimators would need future values of the common effects.")
        return
    o, K = Opt("qvar_fc", x), len(V)
    with st.container(border=True, key="opt_qfc"):
        c = st.columns([1.6, 1, 1.4, 1])
        u = o.sel(c[0], "unit", "Unit", dict(enumerate(un)))
        H = o.int(c[1], "H", "Horizon", 8, 1, 60)
        ts = m.t[m.sl[u]]
        og = o.sel(c[2], "orig", "Forecast origin", {None: "Last period"} | {float(a): x.tlab(a) for a in ts[::-1]})
        lv = o.band(c[3])
        st.caption("Quantile path of the forecast: 0.5 gives the median forecast, a low quantile gives an adverse one.")
        th = _thetas(o, V)
        sc = None
        if o.tog(st, "sc", "Stress test: set the quantile of each variable period by period"):
            n = o.int(st.columns(4)[0], "ns", "Periods in the scenario", min(3, H), 1, H)
            E = pd.DataFrame(np.tile(np.array([.9] + [.1] * (K - 1)), (n, 1)), columns=V)
            E.insert(0, "Step", range(1, n + 1))
            ed = st.data_editor(E, hide_index=True, disabled=["Step"], key=o.k(f"sced{n}{K}"), column_config={a: st.column_config.NumberColumn(a, min_value=.01, max_value=.99, step=.01, required=True) for a in V})
            sc = ed[V].to_numpy(float)
            st.caption("After the scenario, the quantiles above apply.")
        c = st.columns(3)
        de = o.tog(c[0], "dens", "Density forecast", True, help="Simulated paths with random quantiles.")
        rp = o.int(c[1], "reps", "Simulated paths", 1000, 100, 200000, step=500, off=not de)
        bd = o.tog(c[2], "bands", "Confidence band of the path", True)
    r = _post(o, lambda cb: m.forecast(u, H, th, sc, og, de, rp, level=lv, bands=bd, cb=cb), tok, "Forecast", extra=None if sc is None else sc.tobytes())
    if not r:
        return
    z, q = r["out"][1], r["val"]
    k = st.selectbox("Variable", range(K), format_func=lambda i: V[i], key=o.k("v"), persist_state=P)
    fx = x.time(z["origin"] + np.arange(1, z["H"] + 1))
    ht, hy = x.time(z["hist_t"][-24:]), z["hist"][-24:, k]
    name = un[z["unit"]]
    if "pct" in z:
        p = z["pct"][k, 1:]
        f = pl.fan(ht, hy, fx, [(p[:, 0], p[:, 6], "5 to 95%"), (p[:, 1], p[:, 5], "10 to 90%"), (p[:, 2], p[:, 4], "25 to 75%")], p[:, 3], ytitle=V[k], centername="Median of the density", path=z["fc"][k, 1:])
    else:
        f = pl.fan(ht, hy, fx, [(z["lo"][k, 1:], z["hi"][k, 1:], f"{z['level']}% band")] if z["bands"] else [], z["fc"][k, 1:], ytitle=V[k], centername="Quantile path")
    R.fig(f, f"{'Stress test' if z['nscen'] else 'Forecast'} of {V[k]}: {name}")
    rows = []
    for h in range(1, z["H"] + 1):
        w = [x.tlab(z["origin"] + h), " / ".join(f"{a:g}" for a in z["path"][h - 1])]
        for j in range(K):
            w += [cell(z["fc"][j, h]) + (f" [{cell(z['lo'][j, h], 3)}, {cell(z['hi'][j, h], 3)}]" if z["bands"] else "")]
        rows.append(w)
    R.table(pd.DataFrame(rows, columns=["Period", "Quantiles"] + V), f"Forecast along the quantile path: {name}", (f"{z['level']}% band in brackets. " if z["bands"] else "") + "Quantiles in the order " + ", ".join(V) + ".")
    if "pct" in z:
        R.table(pd.DataFrame([[V[j], x.tlab(z["origin"] + h)] + list(z["pct"][j, h]) for j in range(K) for h in range(1, z["H"] + 1)], columns=["Variable", "Period"] + ["5%", "10%", "25%", "50%", "75%", "90%", "95%"]), f"Percentiles of the density forecast: {name}", digits=3)
    R.table(pd.DataFrame([[un[i], V[j]] + list(z["units"][i, j]) for i in range(m.N) for j in range(K)], columns=["Unit", "Variable", "Origin"] + [f"h = {h}" for h in range(1, z["H"] + 1)]), "Forecasts of all units along the same path", "Each unit starts from its last period, except the chosen unit when an origin is set.")


def _tests(x, R, m, V, tok):
    o, K, nq = Opt("qvar_t", x), len(V), len(m.taus)
    rn = [(a, f"{t:g}") for a in V for t in m.taus]
    G = m.test_granger()
    H0 = [f"{V[int(a)]} does not cause {V[int(b)]}" for a, b in G[:, :2]]
    g = pd.DataFrame({"Null hypothesis": H0, "Quantile": ["all" if a < 0 else f"{m.taus[int(a)]:g}" for a in G[:, 2]], "W": G[:, 3], "df": G[:, 4], "p-value": G[:, 5], "": [stars(a) for a in G[:, 5]]})
    R.table(g.assign(df=[cell(a, 0) for a in g.df]), "Quantile Granger non-causality", "Wald tests on the lags of the cause. * p<0.10, ** p<0.05, *** p<0.01." + (" The joint rows are not computed with the bootstrap covariance." if m.vce == "boot" else ""))
    low = np.isnan(G[:, 5]) & (G[:, 4] < G[:, 6])
    if nq > 1 and m.vce != "boot":
        c = st.columns(4)
        a = c[0].selectbox("Equality test: first quantile", range(nq), 0, format_func=lambda i: f"{m.taus[i]:g}", key=o.k("e1"), persist_state=P)
        b = c[1].selectbox("Second quantile", range(nq), nq - 1, format_func=lambda i: f"{m.taus[i]:g}", key=o.k("e2"), persist_state=P)
        if a != b:
            T = m.test_equality(a, b)
            low = np.r_[low, np.isnan(T[:, 2])]
            R.table(pd.DataFrame({"Equation": V + ["Joint"], "Wald": T[:, 0], "df": [cell(a, 0) for a in T[:, 1]], "p-value": T[:, 2], "": [stars(a) for a in T[:, 2]]}), f"Equal slopes at the quantiles {m.taus[a]:g} and {m.taus[b]:g}",
                    "H0: the slopes are the same (a location-shift VAR, where quantiles add nothing to the mean).")
    if low.any():
        R.note(f"Some joint tests are not reported: they have more restrictions than the {m.N} units can support, so their covariance matrix is singular and the statistic is not defined.", "warning")
    with st.container(border=True, key="opt_qt"):
        c = st.columns(3)
        s1 = o.tog(c[0], "cd", "Cross-sectional dependence of the residuals", True)
        s2 = o.tog(c[1], "cds", "Cross-sectional dependence of the quantile scores", True)
        s3 = o.tog(c[2], "hom", "Slope homogeneity across units", not m.pooled and m.N > 1, off=m.pooled or m.N < 2) and not m.pooled
    r = _post(o, lambda cb: dict(cd=m.test_cd() if s1 else None, cds=m.test_cd(True) if s2 else None, hom=m.test_homogeneity() if s3 else None), tok, "Run the diagnostic tests")
    if not r:
        return
    z = r["out"][1]
    for k, l in (("cd", "Pesaran CD test of the residuals"), ("cds", "Pesaran CD test of the quantile scores τ - 1(u<0)")):
        if z[k] is not None:
            C = z[k]
            R.table(pd.DataFrame({"Equation": [a for a, _ in rn], "Quantile": [b for _, b in rn], "CD": C[:, 0], "p-value": C[:, 1], "Mean correlation": C[:, 2], "Pairs": [cell(a, 0) for a in C[:, 3]]}), l,
                    "H0: no cross-sectional dependence." + (" With CCE and interactive effects the test is only indicative." if m.est in ("cce", "ife") else ""))
    if z["hom"] is not None:
        C = z["hom"]
        R.table(pd.DataFrame({"Equation": [a for a, _ in rn], "Quantile": [b for _, b in rn], "S": C[:, 0], "df": C[:, 1].astype(int), "p-value": C[:, 2], "Delta": C[:, 3], "p-value of Delta": C[:, 4]}), "Slope homogeneity (Swamy type)", "H0: the same slopes in all units.")


def _heterog(x, R, m, V, tok, un, ir):
    if m.pooled or m.N < 3:
        st.info("This analysis needs the responses of at least three units: use the mean-group, median-group or CCE estimator.")
        return
    if not ir:
        st.info("Compute the quantile impulse responses first. This step explains why the responses differ between units.")
        return
    o = Opt("qvar_het", x)
    H = next(iter(ir.values()))["H"]
    with st.container(border=True, key="opt_qhet"):
        c = st.columns([1, 1, 1, 2.2])
        j = o.sel(c[0], "imp", "Shock to", {i: V[i] for i in ir})
        k = o.sel(c[1], "resp", "Response of", dict(enumerate(V)), index=1)
        h = o.int(c[2], "h", "Accumulate to horizon", min(3, H), 0, H)
        zc = [a for a in x.vars if x.unit_const(a)]
        Z = o.multi(c[3], "z", "Unit characteristics", x.vars, zc[:1], help="The mean over time of each unit is used.")
        rb = o.tog(st, "rob", "Robust standard errors", True)
    if not Z or j not in ir:
        st.warning("Choose at least one characteristic.")
        return
    M = x.df.groupby("_id")[Z].mean().reindex(m.ids).to_numpy()
    r = _post(o, lambda cb: m.heterog(ir[j], M, k, h, rb), tok, "Explain the differences", extra=id(ir))
    if not r:
        return
    z, q = r["out"][1], r["val"]
    nm = q["z"] + ["Constant"]
    R.table(pd.DataFrame({"Characteristic": nm, "Coefficient": z["b"], "S.E.": z["se"], "t": z["t"], "p-value": z["p"], "Lower 95%": z["lo"], "Upper 95%": z["hi"]}), f"Cumulated response of {V[q['resp']]} to {V[q['imp']]} (h = 0 to {q['h']}) on unit characteristics", f"Units: {z['n']}. R-squared: {z['r2']:.3f}. {'Robust' if q['rob'] else 'Conventional'} standard errors.")
    s = len(q["z"])
    f = pl.caterpillar(z["b"][:s], (z["hi"] - z["b"])[:s] / 1.96, q["z"], "Coefficient")
    R.fig(f, "Second-stage coefficients with 95% intervals")
    R.fig(pl.caterpillar(z["cum"], None, un, "", z["cum"].mean(), xtitle="Cumulated response"), "Cumulated response of each unit", "Line: mean over units.", pd.DataFrame({"Unit": un, "Cumulated response": z["cum"]} | {a: M[:, i] for i, a in enumerate(q["z"]) if i < M.shape[1]}))


def _unitcoef(o, R, m, V, un):
    if m.b_unit is None:
        if m.alpha is not None:
            cn = [f"{a}, τ = {t:g}" for a in V for t in m.taus]
            R.table(pd.concat([pd.DataFrame({"Unit": un}), pd.DataFrame(m.alpha, columns=cn)], axis=1), "Unit effects by equation and quantile")
            j = st.selectbox("Equation and quantile", range(len(cn)), format_func=lambda i: cn[i], key=o.k("ual"), persist_state=P)
            R.fig(pl.caterpillar(m.alpha[:, j], None, un, "", m.alpha[:, j].mean(), xtitle="Unit effect"), f"Unit effects: {cn[j]}")
        return
    lab = [f"{V[a]}, τ = {m.taus[g]:g}: {'Constant' if n == '_cons' else n}" for a, g, n in m.lab]
    j = st.selectbox("Coefficient", range(len(lab)), min(1, len(lab) - 1), format_func=lambda i: lab[i], key=o.k("uc"), persist_state=P)
    s = np.sqrt(max(m.V[j, j], 0))
    R.fig(pl.caterpillar(m.b_unit[:, j], None, un, "", m.b[j], (m.b[j] - 1.96 * s, m.b[j] + 1.96 * s)), f"Unit estimates: {lab[j]}", "Line and band: panel estimate with its 95% interval.")
    R.table(pd.concat([pd.DataFrame({"Unit": un}), pd.DataFrame(m.b_unit, columns=lab)], axis=1), "Coefficients of each unit")
