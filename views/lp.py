"""Page of the panel local projections (Stata xtlp and locproj, R lpirfs)."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import lp as el
from engine.core import ModelError
from ui import plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell

EST = {"fe": "Fixed effects (within)", "spj": "Split-panel jackknife (corrects the Nickell bias)", "re": "Random effects", "pooled": "Pooled OLS", "fd": "First differences", "iv": "Fixed effects with instruments (2SLS)", "gmm": "Difference GMM (Arellano and Bond)", "between": "Between units"}
EFF = {"id": "Unit effects", "twoway": "Unit and period effects", "time": "Period effects", "none": "None"}
NL = {None: "None: linear responses", "state": "Two states: smooth switching", "dummy": "Two states: a 0/1 variable", "inter": "Interaction, evaluated at chosen values", "sign": "Rises and falls of the shock"}
D = lambda t, d: f"<a href='https://doi.org/{d}' target='_blank'>{t}</a>"
REF = D("Jordà (2005)", "10.1257/0002828053828518") + ", " + D("Mei, Sheng and Shi (2026)", "10.1016/j.jinteco.2025.104210") + ", " + D("Driscoll and Kraay (1998)", "10.1162/003465398557825") + ", R package " + "<a href='https://CRAN.R-project.org/package=lpirfs' target='_blank'>lpirfs</a>"


def wide(x, v):
    """Units x periods array of a variable."""
    a = np.full(x.lpshape, np.nan)
    a[x.lpi, x.lpt] = x.df[v].to_numpy(float)
    return a


def page_lp():
    x = panel()
    o = Opt("lp", x)
    header("Panel local projections", "moving", "The response of one outcome to a shock, estimated horizon by horizon with panel regressions. No VAR has to be specified, and states, asymmetries and instruments are easy to add.", REF, "xtlp, locproj")
    ids = sorted(set(x.df._id))
    with st.container(border=True, key="opt_lp"):
        c = st.columns([1.2, 1.6, 1.8])
        y = o.sel(c[0], "y", "Outcome", x.vars)
        rest = [a for a in x.vars if a != y]
        s = o.multi(c[1], "shocks", "Shock variables", rest, rest[:1])
        w = o.multi(c[2], "ctl", "Controls", [a for a in rest if a not in s])
        if not s:
            st.warning("Choose at least one shock variable.")
            st.stop()
        c = st.columns(4)
        H = o.int(c[0], "H", "Horizon", 8, 1, 60)
        how = o.sel(c[1], "how", "Outcome at horizon h", el.TRANSF, index=0)
        est = o.sel(c[2], "est", "Estimator", EST)
        fx = est in ("fe", "spj", "iv", "gmm")
        eff = o.sel(c[3], "eff", "Effects", {k: EFF[k] for k in (("id", "twoway") if est in ("spj", "gmm") else ("id", "twoway", "time", "none"))} if fx else {"none": "Not used by this estimator"} if est in ("re", "between") else {"none": "None", "time" if est == "pooled" else "twoway": "Period effects"})
        iv, sh2 = [], False
        if est == "iv":
            c = st.columns(2)
            iv = o.multi(c[0], "iv", "Instruments for the shocks", [a for a in rest if a not in s + w])
            sh2 = o.tog(c[1], "sh2", "Transform the shock like the outcome", help="With the cumulative sum of both, the response is a cumulative multiplier.")
            if len(iv) < len(s):
                st.warning("Choose at least as many instruments as shocks.")
                st.stop()
        c = st.columns(4)
        yl = o.int(c[0], "ylags", "Lags of the outcome", 1, 1 if est == "gmm" else 0, 24)
        sl = o.int(c[1], "slags", "Lags of the shocks", 1, 0, 24)
        cl_ = o.int(c[2], "clags", "Lags of the controls", 0, 0, 24, help="Added to the current values.")
        lv = o.band(c[3], 90)
        nl, zv, g, lg, sd, hpl, at = None, None, 2., True, True, 0, None
        if est not in ("iv", "gmm"):
            c = st.columns([1.5, 1.2, 1, 1])
            nl = o.sel(c[0], "nl", "Nonlinear responses", NL)
            if nl in ("state", "dummy", "inter"):
                zv = o.sel(c[1], "zv", "State variable" if nl != "inter" else "Interaction variable", [a for a in x.vars if a not in s])
            if nl == "state":
                g = o.num(c[2], "gam", "Speed of switching γ", 2, .01, None, step=.5)
                lg = o.tog(c[3], "zlag", "State dated one period earlier", True)
                c = st.columns([1.5, 1.2, 2])
                sd = o.tog(c[0], "zstd", "Standardize the state variable", True)
                hpl = o.num(c[1], "hpl", "HP filter λ (0: no filter)", 0, 0., None, step=100., help="With λ above zero, the state is the cycle of the variable: 6.25 for annual data, 1600 quarterly, 129600 monthly.")
                c[2].caption("State 1 has high values of the variable, state 2 has low values: F = exp(−γz) / (1 + exp(−γz)).")
            elif nl == "dummy":
                lg = o.tog(c[2], "zlag", "State dated one period earlier", True)
            elif nl == "inter":
                at = o.nums(c[2], "at", "Percentiles of the variable", "10 90", None, 0, 100)
                lg = o.tog(c[3], "zlag", "Variable dated one period earlier", True)
        with advanced():
            c = st.columns(4)
            if est == "gmm":
                tr = o.sel(c[0], "trans", "Transformation", {"fod": "Forward orthogonal deviations", "fd": "First differences"})
                g1, g2 = o.int(c[1], "g1", "First lag used as instrument", 2, 1, 50), o.int(c[2], "g2", "Last lag used as instrument", 4, 1, 99)
                stp = o.sel(c[3], "steps", "Steps", {2: "Two, corrected standard errors", 1: "One, robust standard errors"})
                c = st.columns(4)
                col = o.tog(c[0], "coll", "Collapse the instruments", True)
                vce, c1, c2, L, small, scc = "cluster", "id", None, None, True, False
                c[1].caption("Standard errors are robust and clustered by unit.")
            else:
                tr, g1, g2, stp, col = "fod", 2, 4, 2, True
                vce = o.sel(c[0], "vce", "Standard errors", {"cluster": "Clustered", "dk": "Driscoll and Kraay", "robust": "Robust to heteroskedasticity", "unadjusted": "Conventional"}, help="Clustering by unit is the usual choice. Driscoll and Kraay also allows for cross-sectional dependence and needs many periods.")
                cv = {"id": f"Units ({x.idv})", "time": f"Periods ({x.tv})"} | {a: a for a in x.vars}
                c1 = o.sel(c[1], "c1", "Cluster by", cv, off=vce != "cluster")
                c2 = o.sel(c[2], "c2", "and by", {None: "No second cluster"} | {k: v for k, v in cv.items() if k != c1}, off=vce != "cluster")
                L = o.int(c[1], "dkl", "Lags of Driscoll and Kraay (-1: automatic)", -1, -1, 100) if vce == "dk" else -1
                L = None if L < 0 else L
                c = st.columns(4)
                small = o.tog(c[0], "small", "Small-sample adjustment", True)
                scc = o.tog(c[1], "scc", "Do not count the effects (as in xtscc)", off=vce != "dk") if vce == "dk" else False
            c = st.columns(4)
            hs = o.sel(c[0], "hs", "First horizon", {0: "0: the period of the shock", 1: "1: the next period"})
            fc = o.multi(c[1], "fc", "Controls that move with the horizon", [a for a in rest if a not in s + w + iv], help="Their value at t+h enters the regression of horizon h.")
            cm = o.tog(c[2], "common", "Same sample at every horizon")
            ks = o.tog(c[3], "keeps", "Keep groups with one observation", off=est not in ("fe", "spj"))
            c = st.columns(4)
            sz = o.num(c[0], "size", "Size of the shock", 1, None, None, step=1.)
            uns = o.tog(c[1], "onesd", "In standard deviations of the shock", help="Multiplies each response by the standard deviation of the shock variable.")
            sc = o.tog(c[2], "sctl", "Let the controls differ between states", True, off=nl not in ("state", "dummy")) if nl in ("state", "dummy") else True
            cmp_ = o.tog(c[3], "cmp", "Compare FE with the split-panel jackknife", est == "spj") if est in ("fe", "spj") else False

    def go(cb):
        x.lpi = np.searchsorted(ids, x.df._id)
        t0 = int(x.df._t.min())
        x.lpt = (x.df._t - t0).to_numpy(int)
        x.lpshape = len(ids), int(x.lpt.max()) + 1
        G = lambda a: wide(x, a)
        S = [G(a) / (np.nanstd(G(a), ddof=1) if uns else 1.) for a in s]
        X = [el.lag(G(a), l) for a in w for l in range(cl_ + 1)]
        k = dict(how=how, shtransf=sh2, ylags=yl, slags=sl, est="fe" if est == "iv" else est, eff=eff, Z=[G(a) for a in iv] or None, F=[G(a) for a in fc], vce=vce, cl=[a if a in ("id", "time") else G(a) for a in ([c1] + ([c2] if c2 else []))], L=L, small=small, scc=scc,
                 singles=ks, common=cm, size=sz, trans=tr, glags=(g1, g2), collapse=col, steps=stp, hs=hs)
        nm, sp = [""], None
        if nl in ("state", "dummy"):
            z = G(zv)
            if nl == "state":
                f = el.state(z, g, hpl or None, lg, sd)
            else:
                if not set(np.unique(z[np.isfinite(z)])) <= {0., 1.}:
                    raise ModelError(f"{zv} must be 0 or 1. For a continuous variable use smooth switching.")
                f = el.lag(z, 1) if lg else z
            if np.nanstd(f) == 0:
                raise ModelError("The state does not vary.")
            k |= dict(st=f, statectl=sc)
            nm, sp = [f"State 1: high {zv}", f"State 2: low {zv}"] if nl == "state" else [f"{zv} = 0", f"{zv} = 1"], f
        elif nl == "inter":
            z = el.lag(G(zv), 1) if lg else G(zv)
            v = np.nanpercentile(z, at)
            k |= dict(inter=z, at=v)
            nm = [f"{zv} at percentile {a:g} ({b:.3g})" for a, b in zip(at, v)]
        elif nl == "sign":
            k |= dict(sign=True)
            nm = ["Rise of the shock", "Fall of the shock"]
        r = el.lp(G(y), S, X, H, cb=lambda a: cb(a * (.7 if cmp_ else 1)), **k)
        out = dict(r=r, names=nm, state=sp, t0=t0)
        if cmp_:
            q = dict(k)
            q["est"] = "fe" if est == "spj" else "spj"
            out["alt"] = el.lp(G(y), S, X, H, cb=lambda a: cb(.7 + .3 * a), **q)
        return out
    r = run(o, go)
    if not r:
        return
    z, q = r["out"], r["val"]
    a, h, sn, nm = z["r"], z["r"]["h"], q["shocks"], z["names"]
    nl_ = q.get("nl")
    k, ns, lv = a["k"], a["states"], q["level"]
    tc = stats.t.ppf(.5 + lv / 200, np.where(np.isfinite(a["df"]), a["df"], 1e9))[:, None]
    nH = len(h)
    J = lambda c: np.arange(nH) * (k * ns) + c             # positions of curve c in the joint covariance
    R = report(o, r, "Panel local projections")
    if a["stop"]:
        R.note(a["stop"], "warning")
    pk = np.abs(a["b"][:, 0]).argmax()
    R.cards({"Outcome": q["y"], "Units": int(a["N"][0]), "Observations, first horizon": int(a["n"][0]), "Observations, last horizon": int(a["n"][-1]), f"Largest response to {sn[0]}": f"{a['b'][pk, 0]:.4g} at h = {h[pk]}"} | ({"First-stage F, first horizon": float(a["F"][0].min())} if "F" in a else {}))
    if "F" in a and a["F"][0].min() < 10:
        R.note("The first-stage F is below 10: the instruments are weak and the standard bands are not reliable.", "warning")
    t = st.tabs(["Responses", "Coefficients", "Tests"] + (["States"] if z["state"] is not None else []) + (["FE and jackknife"] if "alt" in z else []), key=o.k("tabs"))
    t = iter(t)
    with next(t):
        c = st.columns([2, 1.4])
        j = c[0].selectbox("Shock", range(k), format_func=lambda i: sn[i], key=o.k("sj"), persist_state=P) if k > 1 else 0
        su = c[1].toggle("Add the band for the whole path (sup-t)", key=o.k("sup"), persist_state=P, help="Covers the entire response with the chosen probability, not each horizon by itself.") if ns == 1 else False
        cu = [i * k + j for i in range(ns)]
        B, SE = a["b"][:, cu], a["se"][:, cu]
        yl_ = f"Response of {q['y']}"
        if ns == 1:
            f = pl.lines(h, [B[:, 0]], ["Estimate"], yl_, "Horizon", [(B[:, 0] - tc[:, 0] * SE[:, 0], B[:, 0] + tc[:, 0] * SE[:, 0])], zero=True, markers=True)
            if su:
                m = el.supt(a["VH"][np.ix_(J(j), J(j))], lv)
                for sg, sh in ((-1, False), (1, True)):
                    f.add_scatter(x=h, y=B[:, 0] + sg * m * SE[:, 0], mode="lines", line=dict(color="#7a6a4c", width=1.4, dash="dot"), name=f"{lv}% sup-t band", legendgroup="s", showlegend=sh, hovertemplate="%{y:.4g}")
                f.update_layout(showlegend=True)
            R.fig(f, f"Response of {q['y']} to {sn[j]}", f"{lv}% confidence band at each horizon" + (f"; dotted: {lv}% band for the whole path, critical value {m:.2f}." if su else "."), data=pd.DataFrame({"Horizon": h, "Estimate": B[:, 0], "S.E.": SE[:, 0]}))
        else:
            f = pl.lines(h, list(B.T), nm, yl_, "Horizon", [(B[:, i] - tc[:, 0] * SE[:, i], B[:, i] + tc[:, 0] * SE[:, i]) for i in range(ns)], zero=True, markers=True)
            R.fig(f, f"Response of {q['y']} to {sn[j]}", f"{lv}% confidence bands at each horizon.", data=pd.DataFrame(np.column_stack([h, B, SE]), columns=["Horizon"] + nm + ["S.E. " + n for n in nm]))
            if ns == 2:
                d = B[:, 1] - B[:, 0]
                sd_ = np.array([np.sqrt(max(V[cu[1], cu[1]] + V[cu[0], cu[0]] - 2 * V[cu[0], cu[1]], 0)) for V in a["V"]])
                R.fig(pl.lines(h, [d], ["Difference"], "Difference", "Horizon", [(d - tc[:, 0] * sd_, d + tc[:, 0] * sd_)], zero=True, markers=True, height=300), f"Difference: {nm[1]} minus {nm[0]}", f"{lv}% confidence band.", data=pd.DataFrame({"Horizon": h, "Difference": d, "S.E.": sd_}))
        rows = []
        for i, e in enumerate(cu):
            b, s_ = a["b"][:, e], a["se"][:, e]
            tt = b / s_
            pv = 2 * stats.t.sf(np.abs(tt), np.where(np.isfinite(a["df"]), a["df"], 1e9))
            rows += [([nm[i]] if ns > 1 else []) + [int(h[g_]), b[g_], s_[g_], tt[g_], pv[g_], b[g_] - tc[g_, 0] * s_[g_], b[g_] + tc[g_, 0] * s_[g_], int(a["n"][g_])] for g_ in range(nH)]
        R.table(pd.DataFrame(rows, columns=(["Response"] if ns > 1 else []) + ["Horizon", "Estimate", "S.E.", "t", "p-value", "Lower", "Upper", "Obs."]), f"Response of {q['y']} to {sn[j]}: estimates", f"{r['lab']['Estimator']}. {lv}% confidence intervals.", 4)
    with next(t):
        base = {"level": q["y"], "csum": q["y"]}.get(q["how"], "Δ" + q["y"])
        ct = [f"L{l}.{base}" for l in range(1, q["ylags"] + 1)] + [f"L{l}.{v}" for v in sn for l in range(1, q["slags"] + 1)] + [f"L{l}.{v}" if l else v for v in q["ctl"] for l in range(q["clags"] + 1)] + [f"F(h).{v}" for v in q["fc"]]
        if nl_ in ("state", "dummy"):
            sf = [" × " + n.split(":")[0] for n in nm]
            nam = [v + e for e in sf for v in sn] + ([v + e for e in sf for v in ct] if q["sctl"] else ct) + ["Probability of the second state"]
        elif nl_ == "sign":
            nam = [f"{v}: rises" for v in sn] + [f"{v}: falls" for v in sn] + ct
        elif nl_ == "inter":
            nam = sn + [f"{v} × {q['zv']}" for v in sn] + [q["zv"]] + ct
        else:
            nam = sn + ct
        nam += ["Constant"] if len(a["fits"][0]["b"]) > len(nam) else []
        rows = [[n] + [x_ for f_ in a["fits"] for x_ in [cell(f_["b"][i]) + _star(f_["b"][i], f_["V"][i, i], f_["df"]) + f" ({cell(np.sqrt(max(f_['V'][i, i], 0)))})"]] for i, n in enumerate(nam)]
        rows += [["Observations"] + [str(int(v)) for v in a["n"]], ["Units"] + [str(int(v)) for v in a["N"]]] + ([["R² (within)"] + [cell(v, 3) for v in a["r2"]]] if np.isfinite(a["r2"]).all() else [])
        num = pd.DataFrame([[n, int(h[g_]), f_["b"][i], np.sqrt(max(f_["V"][i, i], 0))] for g_, f_ in enumerate(a["fits"]) for i, n in enumerate(nam)], columns=["Regressor", "Horizon", "Coefficient", "S.E."])
        R.table(pd.DataFrame(rows, columns=["Regressor"] + [f"h = {v}" for v in h]), "Coefficients of every regression", "Standard errors in parentheses. * p < 0.10, ** p < 0.05, *** p < 0.01. For one unit of each regressor.", numbers=num)
    with next(t):
        rows = []
        for e in range(k * ns):
            V = a["VH"][np.ix_(J(e), J(e))]
            w_, d_, p_ = el.wald(a["b"][:, e], V)
            cs, cse = a["b"][:, e].sum(), np.sqrt(max(V.sum(), 0))
            rows.append([sn[e % k] + (f", {nm[e // k]}" if ns > 1 else ""), w_, d_, p_, cs, cse, 2 * stats.norm.sf(abs(cs / cse))])
        R.table(pd.DataFrame(rows, columns=["Response to", "Wald, all horizons zero", "d.f.", "p-value", "Sum over the horizons", "S.E.", "p-value of the sum"]), "Joint tests over the horizons", "Based on the joint covariance of the estimates of all horizons. The Wald test needs clearly more clusters than horizons.", 3)
        if ns == 2:
            rows = []
            for j_ in range(k):
                d = a["b"][:, k + j_] - a["b"][:, j_]
                C = np.zeros((nH, nH * k * ns))
                C[np.arange(nH), J(k + j_)], C[np.arange(nH), J(j_)] = 1, -1
                rows.append([sn[j_], *el.wald(d, C @ a["VH"] @ C.T)])
            R.table(pd.DataFrame(rows, columns=["Shock", "Wald", "d.f.", "p-value"]), "Equal responses in the two cases, all horizons", digits=3)
        if "F" in a:
            R.table(pd.DataFrame([[int(h[g_])] + [float(v) for v in a["F"][g_]] + [float(v) for v in a["pr2"][g_]] for g_ in range(nH)], columns=["Horizon"] + [f"First-stage F: {v}" for v in sn] + [f"Partial R²: {v}" for v in sn]), "Strength of the instruments", "F test of the excluded instruments with the chosen standard errors.", 3)
        if "J" in a:
            R.table(pd.DataFrame([[int(h[g_]), *a["J"][g_]] for g_ in range(nH)], columns=["Horizon", "Hansen J", "d.f.", "p-value"]), "Overidentifying restrictions", "H0: the instruments are valid.", 3)
        if "F" not in a and "J" not in a and ns != 2:
            st.caption("Instrument tests appear here when the model uses instruments, and tests of equal responses when it has two states.")
    if z["state"] is not None:
        with next(t):
            u = st.selectbox("Unit", range(len(z["state"])), format_func=lambda i: x.unit(ids[i]), key=o.k("zu"), persist_state=P)
            f = z["state"][u]
            e = np.isfinite(f)
            ti = x.time(z["t0"] + np.where(e)[0])
            lab = "Probability of state 2" if nl_ == "state" else f"{q['zv']} = 1"
            R.fig(pl.lines(ti, [f[e]], [lab], lab), f"{lab}: {x.unit(ids[u])}", data=pd.DataFrame({"Period": [x.tlab(v) for v in z["t0"] + np.where(e)[0]], lab: f[e]}))
            st.caption(f"Average over all units and periods: {np.nanmean(z['state']):.2f}.")
    if "alt" in z:
        with next(t):
            A = z["alt"]
            nn = ["Fixed effects", "Split-panel jackknife"]
            m = min(nH, len(A["h"]))
            p1, p2 = (a, A) if q["est"] == "fe" else (A, a)
            for e in range(min(k * ns, 4)):
                l_ = sn[e % k] + (f", {nm[e // k]}" if ns > 1 else "")
                R.fig(pl.lines(h[:m], [p1["b"][:m, e], p2["b"][:m, e]], nn, yl_, "Horizon", [(v["b"][:m, e] - tc[:m, 0] * v["se"][:m, e], v["b"][:m, e] + tc[:m, 0] * v["se"][:m, e]) for v in (p1, p2)], zero=True, markers=True), f"Fixed effects and jackknife: response to {l_}", "A gap between the lines measures the bias of the fixed-effects estimator in short panels.",
                      data=pd.DataFrame({"Horizon": h[:m], nn[0]: p1["b"][:m, e], nn[1]: p2["b"][:m, e]}))
    R.export()


def _star(b, v, df):
    if not v > 0:
        return ""
    p = 2 * stats.t.sf(abs(b) / np.sqrt(v), df if np.isfinite(df) else 1e9)
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""
