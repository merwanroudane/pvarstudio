"""Pages of the panel cointegration and mean-group (S)VAR family (R pvars, Stata xtpvarcoint)."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import coint as eg
from engine.core import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, P, advanced, header, irf_view, panel, report, run
from ui.report import coef_table

D = lambda t, d: f"<a href='https://doi.org/{d}' target='_blank'>{t}</a>"
REFR = ", ".join([D("Johansen (1991)", "10.2307/2938278"), D("Larsson, Lyhagen and Loethgren (2001)", "10.1111/1368-423X.00059"), D("Breitung (2005)", "10.1081/ETC-200067895"), D("Bai and Ng (2004)", "10.1111/j.1468-0262.2004.00528.x"),
                  D("Oersal and Arsova (2017)", "10.1016/j.ecosta.2016.10.001"), D("Arsova and Oersal (2021)", "10.1016/j.ecosta.2020.05.002")])
REFV = ", ".join([D("Breitung (2005)", "10.1081/ETC-200067895"), D("Pesaran and Smith (1995)", "10.1016/0304-4076(94)01644-F"), D("Herwartz and Wang (2024)", "10.1002/jae.3044"), D("Jentsch and Lunsford (2022)", "10.1080/07350015.2021.1990770"),
                  D("Calhoun et al. (2001)", "10.1002/hbm.1048")])
METH = {"SL": "Saikkonen-Luetkepohl, panel average", "JO": "Johansen, panel average", "BR": "Breitung two-step, panel average", "CAIN": "CAIN: allows correlated units"}
SLT = {"SL_trend": "Constant and trend", "SL_mean": "Constant"}
ID = {"chol": "Recursive (Cholesky)", "bq": "Long-run recursive (Blanchard-Quah)", "grt": "Zeros on short- and long-run effects (SVECM)", "iv": "Proxy variables (instruments)", "dc": "Independent components: distance covariance",
      "cvm": "Independent components: Cramer-von Mises", "none": "None: residuals of each equation"}


def take(x, v, extra=()):
    """One array of variables x periods for each unit, without gaps. Returns ids, first periods, Y, extra."""
    c = list(dict.fromkeys(list(v) + list(extra)))
    ids, t0, Y, E = [], [], [], []
    for i, g in x.df.dropna(subset=c).groupby("_id"):
        t = g._t.to_numpy()
        if len(t) != t[-1] - t[0] + 1:
            raise ModelError(f"Unit {x.unit(i)} has gaps inside its sample. These models need every period between the first and the last. Shorten the sample or remove the unit.")
        ids.append(i), t0.append(int(t[0])), Y.append(g[list(v)].to_numpy(float).T.copy()), E.append(g[list(extra)].to_numpy(float).T.copy())
    if len(ids) < 1:
        raise ModelError("No unit has complete data for these variables.")
    return ids, t0, Y, E


def breaks(o, x, blip=False):
    """Widgets for breaks; returns a function (first period, length) -> dictionary."""
    T = list(range(int(x.df._t.min()) + 2, int(x.df._t.max())))
    nm = {t: str(x.tlab(t)) for t in T}
    c = st.columns(4)
    b = o.multi(c[0], "brk", "Breaks in trend", T, names=nm, mx=2, help="First period of the new trend.")
    s = o.multi(c[1], "shift", "Level shifts", T, names=nm, mx=2, help="First period of the new level.")
    m = o.multi(c[2], "imp", "One-period dummies", T, names=nm)
    n = o.int(c[3], "season", "Seasons in a year", 0, 0, 52, help="4 for quarterly and 12 for monthly data adds centred seasonal dummies; 0 adds none.")
    f = lambda L, t0, T: tuple(t - t0 + 1 for t in sorted(L) if 2 < t - t0 + 1 <= T - 1)
    return lambda t0, T: dict(brk=f(b, t0, T), shift=f(s, t0, T), impulse=f(m, t0, T), season=int(n))


def lagwid(o, c, cc, default=2):
    k = o.sel(c, "lagk", "Lag length", {"fix": "Fixed by you, all units", "SIC": "Chosen for the panel: SIC", "HQC": "Chosen for the panel: HQC", "AIC": "Chosen for the panel: AIC"}, help="The criteria add the likelihoods of all units and give one lag order for the panel.")
    p = o.int(cc, "lags", "Lags" if k == "fix" else "Largest number of lags", default if k == "fix" else 4, 1, 24, help="Lags of the VAR in levels. A VECM with p lags has p - 1 lagged differences.")
    return k, int(p)


def lagfit(Y, t0, k, p, type="const"):
    """One lag order for the whole panel."""
    if k != "fix":
        a = eg.lagpanel(Y, t0, type, p)
        p = int(a[a[:, dict(AIC=1, HQC=2, SIC=3)[k]].argmin(), 0])
    return [p] * len(Y)


def seq(p, a):
    """Sequential choice of the rank."""
    return next((i for i, v in enumerate(p) if not v < a), len(p))


def pcell(s, p):
    return f"{s:.3f} ({p:.3f})" if np.isfinite(s) else ""


def need(v, n=2):
    if len(v) < n:
        st.warning(f"Choose at least {n} variables.")
        st.stop()


def page_rank():
    x = panel()
    o = Opt("rank", x)
    header("Cointegration rank", "link", "How many long-run relations tie the variables together. Each test starts at rank 0 and stops at the first rank that is not rejected.", REFR, "xtpvarcoint pcoint, xtpvarcoint coint")
    with st.container(border=True, key="opt_rank"):
        c = st.columns([2.6, 1.5, 1])
        v = o.multi(c[0], "vars", "Endogenous variables, in levels", x.vars, x.vars[:3])
        lk, p = lagwid(o, c[1], c[2])
        c = st.columns([1.7, 1.7, 1, .9])
        m = o.sel(c[0], "method", "Test", METH)
        sl = m in ("SL", "CAIN")
        ty = o.sel(c[1], "typesl" if sl else "type", "Deterministic terms", SLT if sl else eg.CASES, index=0 if sl else 2)
        nf = o.int(c[2], "nf", "Common factors", 0, 0, 10, help="Removes common factors first (PANIC) and tests the idiosyncratic parts. Use it when the units are correlated.") if m in ("SL", "JO") else 0
        a = o.sel(c[3], "alpha", "Test level, %", [1, 5, 10], index=1)
        it = o.int(st.columns([2, 3])[0], "iter", "Extra iterations of the two-step estimator", 0, 0, 100) if m == "BR" else 0
        with advanced("Breaks and dummies"):
            bf = breaks(o, x)
            st.caption("Every test uses the distributions that belong to the chosen breaks, unit by unit. The Johansen and Breitung tests take level shifts with the constant inside the long-run relations (case 2) and trend breaks with the trend inside them (case 4). All tests allow at most two break dates.")
    need(v)

    def go(cb):
        ids, t0, Y, _ = take(x, v)
        L = lagfit(Y, t0, lk, p, "const" if ty in ("SL_mean", "Case1", "Case2") else "both")
        t = [bf(s, y.shape[1]) for s, y in zip(t0, Y)]
        z = dict(ids=ids, lags=L, T=[y.shape[1] for y in Y])
        if len(Y) < 2:
            raise ModelError("A panel test needs at least two units.")
        return z | eg.pcoint(Y, L, m, ty, t1=t, factors=nf, iterations=it)
    r = run(o, go, "Run the tests")
    if not r:
        return
    z, w = r["out"], r["val"]
    K, al = len(w["vars"]), w["alpha"] / 100
    un = [x.unit(i) for i in z["ids"]]
    H = [f"r = 0"] + [f"r <= {k}" for k in range(1, K)]
    ru = [seq(z["P"][:, i], al) for i in range(len(un))]
    R = report(o, r, "Cointegration rank tests")
    c = {"Units": len(un), "Periods": f"{min(z['T'])} to {max(z['T'])}" if min(z["T"]) < max(z["T"]) else str(z["T"][0]), "Lags": "-".join(map(str, sorted({min(z["lags"]), max(z["lags"])})))}
    if "stat" in z:
        rk = {n: seq(z["p"][j], al) for j, n in enumerate(z["names"])}
        c |= {f"Rank by {n}": k for n, k in rk.items()}
    R.cards(c | {"Most frequent rank of the units": int(np.bincount(ru).argmax())})
    if "stat" in z:
        R.table(pd.DataFrame({"H0: rank": H} | {n: [pcell(a, b) for a, b in zip(z["stat"][j], z["p"][j])] for j, n in enumerate(z["names"])}), "Panel tests of the cointegration rank",
                "p-values in parentheses. " + (f"Mean absolute correlation of the residuals between units: {z['eps']:.3f}. All three tests allow correlated units." if "eps" in z else "LR-bar averages the trace statistics; the Choi tests combine the p-values of the units. They assume that the units are independent" + (" after the common factors are removed." if w.get("nf") else ".")))
    R.fig(pl.heat(z["P"].T, H, un, zmin=0, zmax=1, height=max(260, 24 * len(un) + 90), text=len(un) <= 40, xtitle="Null hypothesis", ytitle=""), "p-values that enter the panel test")
    d = {"Unit": un, "Lags": z["lags"]} | {h: [pcell(a, b) for a, b in zip(z["S"][k], z["P"][k])] for k, h in enumerate(H)} | {"Rank": ru}
    R.table(pd.DataFrame(d), "What each unit adds to the panel statistic", f"Trace statistics with p-values in parentheses. Rank: sequential choice at {w['alpha']}%.")
    if z.get("F"):
        F = z["F"]
        n = F["F"].shape[1]
        R.fig(pl.lines(x.time(np.arange(len(F["F"])) + int(x.df._t.min())), F["F"].T, [f"Factor {k + 1}" for k in range(n)], zero=True), "Common factors, cumulated")
    R.export()


# ============================================================== specification
def page_pspec():
    x = panel()
    o = Opt("pspec", x)
    header("Lags, breaks and factors", "straighten", "One lag order for the whole panel, alone or together with break dates common to all units, and the number of common factors by eleven rules.",
           ", ".join([D("Bai and Ng (2002)", "10.1111/1468-0262.00273"), D("Bai (2004)", "10.1016/j.jeconom.2003.10.022"), D("Onatski (2010)", "10.1162/REST_a_00043"), D("Ahn and Horenstein (2013)", "10.3982/ECTA8968")]), "xtpvarcoint speci")
    with st.container(border=True, key="opt_pspec"):
        c = st.columns([2.6, 1, 1.4])
        v = o.multi(c[0], "vars", "Endogenous variables", x.vars, x.vars[:3])
        p = o.int(c[1], "lags", "Largest number of lags", 4, 1, 24)
        d = o.sel(c[2], "det", "Deterministic terms", {"const": "Constant", "both": "Constant and trend", "none": "None"})
        c = st.columns(4)
        nb = o.int(c[0], "nb", "Unknown breaks", 0, 0, 2, help="The dates that minimize each criterion are found by a full search.")
        bt = o.sel(c[1], "bt", "Type of break", {"const": "Level", "trend": "Trend", "both": "Level and trend"}, off=not nb)
        tr = o.num(c[2], "trim", "Shortest segment, share of the sample", .15, .05, .4, step=.05, off=not nb)
        du = o.tog(c[3], "dum", "Dummies after each break", help="One-period dummies in the first p periods after a break, as in a VECM with breaks.", off=not nb)
        c = st.columns(4)
        km = o.int(c[0], "kmax", "Largest number of factors", 8, 1, 30)
        df = o.tog(c[1], "diff", "Factors from first differences", True, help="Use differences for non-stationary variables.")
        ce, sc = o.tog(c[2], "center", "Subtract the means", True), o.tog(c[3], "scale", "Divide by standard deviations", True)
    need(v, 1)

    def go(cb):
        ids, t0, Y, _ = take(x, v)
        for i, y in zip(ids, Y):
            if y.shape[1] < 3 * p + 5:
                raise ModelError(f"Unit {x.unit(i)} has only {y.shape[1]} periods. Use fewer lags.")
        A = eg.lagpanel(Y, t0, d, p, nb, tr, bt, du, cb)
        f = None
        if len({(a, y.shape[1]) for a, y in zip(t0, Y)}) == 1 and len(Y) * len(v) > 8:
            f = eg.nfactors(np.vstack(Y).T, km, diff=df, center=ce, scale=sc)
        return dict(ids=ids, t0=t0, A=A, f=f)
    r = run(o, go, "Compute the criteria")
    if not r:
        return
    z, w = r["out"], r["val"]
    A, CR, nb = z["A"], ["AIC", "HQC", "SIC", "FPE"], w["nb"]
    b = np.array([A[A[:, 1 + nb + j].argmin(), :1 + nb] for j in range(4)]).astype(int)
    R = report(o, r, "Lags, breaks and factors")
    R.cards({"Units": len(z["ids"])} | {f"Lags by {n}": int(b[j, 0]) for j, n in enumerate(CR)} | ({"Factors, median of the rules": int(np.median([k for k in z["f"]["pick"].values() if k >= 0]))} if z["f"] else {}))
    if nb:
        R.table(pd.DataFrame({"Criterion": CR, "Lags": b[:, 0]} | {f"Break {k + 1}": [str(x.tlab(q)) for q in b[:, 1 + k]] for k in range(nb)}), "Lag order and break dates of the panel", "The dates are the same for all units: first period of the new regime.")
    lg = np.arange(1, w["lags"] + 1)
    M = np.array([[A[A[:, 0] == q, 1 + nb + j].min() for j in range(4)] for q in lg])
    R.table(pd.DataFrame({"Lags": lg} | {n + (" (log)" if n == "FPE" else ""): M[:, j] for j, n in enumerate(CR)}), "Panel information criteria", "Sums over units, weighted by their periods, on the same periods for all lag orders." + (" Best break dates for each lag order." if nb else ""))
    R.fig(pl.panels(lg, list(M.T), CR, xtitle="Lags", zero=False, nc=4), "Panel information criteria by lag order")
    if z["f"]:
        f = z["f"]
        R.table(pd.DataFrame({"Rule": list(f["pick"]), "Number of factors": ["no convergence" if k < 0 else k for k in f["pick"].values()]}), "Number of common factors", "PC and IC: Bai and Ng (2002). IPC: Bai (2004), for non-stationary data in levels. Ratios: Ahn and Horenstein (2013). Edge distribution: Onatski (2010).")
        n = min(len(f["ev"]), w["kmax"] + 4)
        R.fig(pl.bars([str(k + 1) for k in range(n)], [100 * f["ev"][:n] / f["ev"].sum()], "Share of the variance, %", "Factor"), "Variance explained by each factor")
    else:
        R.note("The factor rules need a balanced panel with more than eight series, so they are not shown.")
    R.export()


# ==================================================================== models
def _zeros(o, v):
    K = len(v)
    S = {f"{i},{j}": f"Shock {j + 1} on {v[i]}" for j in range(K) for i in range(K)}
    c = st.columns(2)
    a = o.multi(c[0], "sr", "No effect on impact", list(S), names=S, help="Each choice sets one element of the impact matrix to zero.")
    b = o.multi(c[1], "lr", "No effect in the long run", list(S), names=S, help="With rank r, only K - r shocks can have permanent effects. A shock without any permanent effect needs K long-run zeros, which count as K - r independent ones.")

    def f(L):
        M = np.full((K, K), np.nan)
        for s in L:
            M[tuple(map(int, s.split(",")))] = 0
        return M
    st.caption(f"{K * (K - 1) // 2} independent zeros identify all shocks. The model checks this before it estimates.")
    return f(a), f(b)


def page_pvec():
    x = panel()
    o = Opt("pvec", x)
    header("Panel VAR, VECM and SVAR", "device_hub", "A separate VAR or VECM for every unit, summarized by mean-group averages. Long-run relations can be common to all units. Six ways to identify the shocks, with a panel block bootstrap.", REFV, "xtpvarcoint pvar, pvec, vecm, pid, irf, fevd, sboot")
    with st.container(border=True, key="opt_pvec"):
        md = o.seg(st, "model", "Model", {"var": "VAR", "vec": "VECM with long-run relations"})
        c = st.columns([2.6, 1.5, 1])
        v = o.multi(c[0], "vars", "Endogenous variables", x.vars, x.vars[:3], help="The order matters for recursive shocks, and in a VECM the first variables are the ones that each long-run relation is solved for.")
        need(v)
        K = len(v)
        lk, p = lagwid(o, c[1], c[2])
        rest = [a for a in x.vars if a not in v]
        c = st.columns(4)
        rk, pool, fb = None, None, True
        if md == "var":
            ty = o.sel(c[0], "det", "Deterministic terms", {"const": "Constant", "both": "Constant and trend", "none": "None"})
            nf = o.int(c[1], "nf", "Common factors in the errors", 0, 0, 10, help="Interactive effects: principal components of the residuals, estimated together with the coefficients.")
            it = o.int(c[2], "iter", "Iterations", 5, 0, 500, off=not nf)
        else:
            ty = o.sel(c[0], "type", "Deterministic terms", eg.CASES, index=2)
            rk = o.int(c[1], "rank", "Cointegration rank", 1, 1, K - 1)
            pk = o.sel(c[2], "pool", "Long-run relations", {"own": "Different for each unit", "all": "Common to all units"})
            it = o.int(c[3], "iter", "Extra iterations", 0, 0, 100, off=pk == "own", help="0 gives the two-step estimator of Breitung (2005).")
            nf, pool = 0, None if pk == "own" else list(range(K))
        c = st.columns([2, 1, 1, 1])
        idn = o.sel(c[0], "ident", "Shocks", {k: n for k, n in ID.items() if not (k == "grt" and md == "var") and not (k == "bq" and md == "vec")})
        H, lv = o.int(c[1], "H", "Horizon", 12, 1, 100), o.band(c[2], 90)
        un1 = o.tog(c[3], "unit", "Shocks of size one", help="Scales each shock so that it moves its own variable by one unit on impact.", off=idn == "none")
        kw, iv = {}, []
        if idn == "grt":
            kw["SR"], kw["LR"] = _zeros(o, v)
        elif idn == "iv":
            c = st.columns([2, 1.4, 1.6])
            iv = o.multi(c[0], "iv", "Proxy variables", rest, mx=K, help="Observed variables that move with the target shock and not with the others. Put them in the order of the shocks.")
            kw["combine"] = o.sel(c[1], "ivc", "Identify", {"pool": "All units together", "indiv": "Each unit, then mean group"})
            kw["s2"] = o.sel(c[2], "s2", "Method", {"NQ": "Jentsch and Lunsford (2022)", "JL": "Jentsch and Lunsford (2019)", "MR": "Mertens and Ravn (2013)"}, off=kw["combine"] == "pool")
            if not iv:
                st.warning("Choose at least one proxy variable.")
                st.stop()
        elif idn in ("dc", "cvm"):
            c = st.columns([1.6, 1, 1, 1])
            kw["combine"] = o.sel(c[0], "icc", "Identify", {"pool": "All units together", "group": "Shocks common to all units", "indiv": "Each unit, then mean group"})
            if kw["combine"] == "group":
                kw["k"] = o.int(c[1], "ick", "Number of common shocks", K, 1, K)
            kw["iters"] = o.int(c[2], "ici", "Search iterations", 100, 10, 2000, step=10)
            kw["seed"] = o.int(c[3], "ics", "Random seed of the search", 1, 0) if idn == "cvm" else 1
        c = st.columns([1.7, 1, 1, 1])
        bk = o.sel(c[0], "band", "Bands", {"mg": "Mean-group standard errors", "units": "Percentiles over the units", "boot": "Panel block bootstrap", "none": "None"})
        rp = bti = bi = 0
        bc = False
        if bk == "boot":
            rp = o.int(c[1], "reps", "Bootstrap replications", 200, 20, 10000, step=50)
            bti = o.int(c[2], "bt", "Length of the time blocks", 5, 0, 100, help="Blocks of periods are the same for all units, which keeps their correlation. 0 keeps the periods.")
            bi = o.int(c[3], "bi", "Length of the unit blocks", 1, 0, 100, help="0 keeps the units.")
            c = st.columns([1.7, 1, 1, 1])
            if md == "var":
                bc = o.tog(c[0], "bias", "Correct the small-sample bias (Kilian)", help="Runs the bootstrap twice.")
            else:
                fb = o.tog(c[0], "fixb", "Keep the long-run relations fixed", True)
            sd = o.int(c[1], "seed", "Random seed", 1, 0)
        with advanced("Breaks, weights and averages"):
            bf = breaks(o, x)
            c = st.columns(2)
            wv = o.sel(c[0], "w", "Weights of the units", {"": "Equal"} | {a: f"Mean of {a}" for a in x.vars})
            mn = o.sel(c[1], "mean", "Mean-group response", {"irf": "Average of the responses", "par": "Response of the average model"})

    def go(cb):
        ids, t0, Y, E = take(x, v, iv)
        L = lagfit(Y, t0, lk, p, "both" if ty in ("both", "Case4", "Case5") else "const")
        if len(Y) < 2:
            raise ModelError("These models need at least two units.")
        t = [bf(s, y.shape[1]) for s, y in zip(t0, Y)]
        t1, t2 = t, None
        if md == "vec":
            t1, t2 = [dict(brk=a["brk"], shift=a["shift"]) for a in t], [dict(impulse=a["impulse"], season=a["season"]) for a in t]
        m = eg.Panel(Y, L, rk, ty, t1, t2, pool, nf, it, list(v))
        if wv:
            w = np.array([x.df[x.df._id == i][wv].mean() for i in ids])
            if not (w > 0).all():
                raise ModelError(f"The mean of {wv} is not positive in every unit, so it cannot be a weight.")
            m.w = w / w.sum()
        if idn == "iv":
            kw["iv"] = E
        m.identify(idn, cb=cb if rp == 0 else None, **kw)
        if (mean := mn) == "par" and nf and idn == "none":
            mean = "irf"
        b, B = None, None
        if bk == "boot":
            b = m.boot(H, rp, bti, bi, fb, bc, un1, sd, cb, mean)
            m, B = b["model"], b["B"]
        IU, est = m.irf(H, un1, mean)
        z, ps = eg.stats.norm.ppf(.5 + lv / 200), [50 - lv / 2, 50 + lv / 2]
        if bk == "boot":
            lo, hi = np.percentile(b["draws"], ps, 0)
        elif bk == "units":
            lo, hi = np.percentile(IU, ps, 0)
        elif bk == "mg":
            s = m.mg(IU)[1]
            lo, hi = est - z * s, est + z * s
        else:
            lo = hi = np.full(est.shape, np.nan)
        dg = []
        for i, u in enumerate(m.U):
            y, l = Y[i], L[i]
            Z = m.Df[i] if md == "vec" else None
            Z = np.vstack([Z.Z2, m.beta[i].T @ Z.Z1]) if md == "vec" else eg.lagstack(y, l, m.D[i].v)
            j = eg.jb(u)
            with np.errstate(all="ignore"):
                s = eg.serial(u, Z, max(1, min(4, (u.shape[1] - len(Z)) // (3 * K)))) if u.shape[1] - len(Z) > 2 * K + 5 else (np.nan,) * 4
            dg.append([j[0], j[3], s[2], s[3], *eg.arch(u, 1)])
        return dict(m=m, ids=ids, IU=IU, est=est, lo=lo, hi=hi, fevd=m.mg(m.fevd(max(H, 1)))[0], dg=np.array(dg), PP=m.persistence(H) if md == "vec" else None, fail=b["fail"] if b else 0, B=B)
    r = run(o, go)
    if not r:
        return
    z, w = r["out"], r["val"]
    m, V, K, H, lv = z["m"], w["vars"], len(w["vars"]), w["H"], w["level"]
    un, sh = [x.unit(i) for i in z["ids"]], m.shocks
    vec = m.vec is not None
    R = report(o, r, "Panel VECM" if vec else "Panel VAR")
    big = np.array([q[m.K - m.rank] if vec else q[0] for q in m.roots()])
    R.cards({"Units": m.N, "Observations": int(m.T.sum()), "Lags": "-".join(map(str, sorted({min(m.lags), max(m.lags)})))} | ({"Rank": m.rank} if vec else {"Common factors": m.factors}) | {"Largest root" + (" below one" if vec else "") + ", median": f"{np.median(big):.3f}", "Units with a root of one or more": int((big >= 1).sum())})
    if z["fail"]:
        R.note(f"{z['fail']} bootstrap samples failed and were left out.")
    t = st.tabs(["Coefficients", "Impulse responses", "Variance decomposition", "Shocks"] + (["Persistence"] if vec else []) + ["Diagnostics", "Units"], key=o.k("tabs"))
    T = dict(zip(["co", "irf", "fe", "sh"] + (["pp"] if vec else []) + ["dg", "un"], t))
    note = "Mean-group standard errors in parentheses. * p<0.10, ** p<0.05, *** p<0.01."
    C, rg = m.coef()
    mc, sc = m.mg(C)
    with T["co"]:
        if vec:
            en = [f"EC{k + 1}" for k in range(m.rank)]
            be, se = m.mg(np.array(m.beta))
            a, n = coef_table(be.T, np.where(se.T < 1e-12, np.nan, se.T), en, m.bn)
            R.table(a, "Long-run relations", "Each column is one relation. " + ("The same coefficients hold for all units; the standard error of deterministic terms comes from the units. " if m.pool else "") + note, numbers=n)
            al = m.mg(np.array([q["alpha"] for q in m.vec]))
            nd = min(q["GAMMA"].shape[1] - K * (l - 1) for q, l in zip(m.vec, m.lags))
            G = m.mg(m.cube([q["GAMMA"] for q in m.vec], nd, [l - 1 for l in m.lags]))
            lab = en + m.dn[:nd] + [("LD" if l == 1 else f"L{l}D") + "." + a for l in range(1, max(m.lags)) for a in V]
            a, n = coef_table(np.hstack([al[0], G[0]]), np.hstack([al[1], G[1]]), V, lab)
            R.table(a, "Adjustment and short-run coefficients, mean over units", "Equations in columns. EC rows: speed of adjustment to each long-run relation. " + note, numbers=n)
        a, n = coef_table(mc, sc, V, rg)
        R.table(a, "VAR in levels, mean over units", "Equations in columns. A lag that a unit does not have counts as zero. " + note, numbers=n)
    sn, rn = dict(enumerate(sh)), dict(enumerate(V))
    F = lambda A, lo, hi: pd.DataFrame([[s, q, h, A[q, s, h], lo[q, s, h], hi[q, s, h]] for s in sn for q in rn for h in range(H + 1)], columns=["shock", "response", "step", "est", "lo", "hi"])
    bn = {"mg": f"{lv}% band, mean-group", "units": f"{lv}% of the units", "boot": f"{lv}% bootstrap band", "none": "No band"}[w["band"]]
    with T["irf"]:
        c = st.columns(2)
        cu, su = c[0].toggle("Cumulated responses", key=o.k("cum"), persist_state=P), c[1].toggle("Show every unit", key=o.k("sp"), persist_state=P)
        E, lo, hi, IU = z["est"], z["lo"], z["hi"], z["IU"]
        if cu:
            E, IU = E.cumsum(2), IU.cumsum(3)
            if w["band"] == "units":
                lo, hi = np.percentile(IU, [50 - lv / 2, 50 + lv / 2], 0)
            elif w["band"] == "mg":
                s = m.mg(IU)[1] * eg.stats.norm.ppf(.5 + lv / 200)
                lo, hi = E - s, E + s
            else:
                lo = hi = np.full(E.shape, np.nan)
                if w["band"] == "boot":
                    st.caption("Bootstrap bands are shown for the responses that are not cumulated.")
        irf_view(o, R, F(E, lo, hi), sn, rn, "Impulse responses" + (", cumulated" if cu else ""), bn if np.isfinite(lo).any() else "No band", (lambda s, q: IU[:, q, s]) if su else None, est="Mean group")
    with T["fe"]:
        if len(sh) == K or m.ident != "none":
            fe = 100 * z["fevd"]
            hh = np.arange(1, fe.shape[2] + 1)
            R.fig(pl.shares(None, list(rn), [(n, CAT[j % 8], "", (lambda q, j=j: (hh, fe[q, j]))) for j, n in sn.items()], rn), "Forecast error variance decomposition, mean over units", "" if len(sh) == K and m.ident != "none" else "The shares need not add to 100%: the shocks are correlated or fewer than the variables.")
            R.table(pd.DataFrame([[V[q], h] + [fe[q, j, h - 1] for j in sn] for q in rn for h in (1, 4, 8, 12, 20) if h <= fe.shape[2]], columns=["Variable", "Horizon"] + [f"{n}, %" for n in sh]), "Variance decomposition at selected horizons", digits=2)
    with T["sh"]:
        B = np.array(m.B)
        b, s = m.mg(B)
        if z["B"] is not None:
            s = z["B"].std(0, ddof=1)
        a, n = coef_table(b.T, np.where(s.T < 1e-14, np.nan, s.T), sh, V)
        R.table(a, "Impact of the shocks, mean over units", "Shocks in columns. " + ("Bootstrap" if z["B"] is not None else "Mean-group") + " standard errors in parentheses. * p<0.10, ** p<0.05, *** p<0.01.", numbers=n)
        q = m.idinfo
        if "LR" in q:
            a, n = coef_table(*[k.T for k in m.mg(np.array(q["LR"]))], sh, V)
            R.table(a, "Long-run effects of the shocks, mean over units", note, numbers=n)
        if "F" in q:
            R.table(pd.DataFrame({"Unit": un} | {f"F, {k}": q["F"][:, j] for j, k in enumerate(w["iv"])}), "Strength of the proxies", "F statistic of the regression of each proxy on the residuals. Values below 10 point to a weak proxy.", digits=2)
        if "eps" in q and m.ident in ("dc", "cvm"):
            e = q["eps"]
            R.table(pd.DataFrame({"Shock": sh[:e.shape[1]], "Skewness": eg.stats.skew(e), "Kurtosis": eg.stats.kurtosis(e, fisher=False), "Jarque-Bera p-value": [eg.jb(k)[3] for k in e.T]}), "Shape of the identified shocks", "Identification by independent components needs at most one Gaussian shock.")
            R.fig(pl.hists(e.T, sh[:e.shape[1]]), "Distribution of the identified shocks")
        if m.PCA:
            R.fig(pl.lines(x.time(np.arange(-m.PCA["F"].shape[1] + 1, 1) + int(x.df._t.max())), m.PCA["F"], [f"Factor {k + 1}" for k in range(m.factors)], zero=True), "Common factors of the errors")
    if vec:
        with T["pp"]:
            pp, pv = z["PP"]
            L = [f"Relation {k + 1}" for k in range(m.rank)]
            y = [pp[:, k, k] for k in range(m.rank)]
            R.fig(pl.panels(np.arange(H + 1), [a.mean(0) for a in y], L, "Persistence", "Horizon", [(np.percentile(a, 25, 0), np.percentile(a, 75, 0)) for a in y], nc=2), "Persistence of the long-run relations after a system-wide shock", "Line: mean over units. Band: quartiles of the units. The profile starts at 1 and falls to 0 when the relation holds.")
            half = [[next((h for h in range(H + 1) if a[i, h] < .5), None) for a in y] for i in range(m.N)]
            R.table(pd.DataFrame({"Unit": un} | {f"{l}: periods to one half": [str(k[j]) if k[j] is not None else f"more than {H}" for k in half] for j, l in enumerate(L)}), "Speed of return to the long-run relations")
            R.fig(pl.lines(np.arange(H + 1), pv[:, 0].mean(0), sh, "Response of relation 1", "Horizon", zero=True), "Response of the first long-run relation to each shock, mean over units")
    with T["dg"]:
        g = z["dg"]
        f = np.array([eg.fisher(g[:, k]) for k in (1, 3, 5)])
        R.table(pd.DataFrame({"H0 in all units": ["Normal residuals", "No serial correlation", "No ARCH"], "Fisher P": [pcell(a[0], a[1]) for a in f], "Choi Z": [pcell(a[2], a[3]) for a in f], "Units that reject at 5%, %": [100 * np.nanmean(g[:, k] < .05) if np.isfinite(g[:, k]).any() else np.nan for k in (1, 3, 5)]}),
                "Panel residual diagnostics", "p-values in parentheses. The panel statistics combine the p-values of all units (Maddala and Wu 1999; Choi 2001). Tests of each unit: Jarque-Bera, Edgerton and Shukur (1999) F, LM.")
        R.fig(pl.unitcircle(np.concatenate([np.linalg.eigvals(eg.comp(a, l)) for a, l in zip(m.A, m.lags)])), "Roots of all units", f"A VECM has {K - m.rank} roots equal to one in each unit." if vec else "")
        R.table(pd.DataFrame({"Unit": un, "Periods": m.T, "Largest root" + (" below one" if vec else ""): big, "p normality": g[:, 1], "p serial correlation": g[:, 3], "p ARCH": g[:, 5]}), "p-values and roots that enter the panel tests")
    with T["un"]:
        lab = [f"{e}: {q}" for e in V for q in rg]
        X, ms, ss = C.reshape(m.N, -1), mc.ravel(), sc.ravel()
        j = st.selectbox("Coefficient (equation: regressor)", range(len(lab)), format_func=lambda i: lab[i], key=o.k("ucoef"), persist_state=P)
        R.fig(pl.caterpillar(X[:, j], None, un, lab[j], ms[j], (ms[j] - 1.96 * ss[j], ms[j] + 1.96 * ss[j])), f"{lab[j]}, unit by unit", "Line and band: average over units and its 95% interval.")
        R.table(pd.concat([pd.DataFrame({"Unit": un}), pd.DataFrame(X, columns=lab)], axis=1), "Coefficients of each unit")
        if vec:
            R.table(pd.DataFrame({"Unit": un} | {f"{b}, relation {k + 1}": [q[i, k] for q in m.beta] for k in range(m.rank) for i, b in enumerate(m.bn)}), "Long-run relations of each unit")
    R.export()
