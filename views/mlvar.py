"""Pages of the multilevel panel VAR (R package mlVAR) and of the random-intercept panel VAR by maximum likelihood (R package psychonetrics)."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import mlvar as em
from engine.core import ModelError
from ui import plots as pl
from ui.kit import Opt, P, advanced, coef_table, header, irf_view, panel, report, run
from views.hpvar import _data

D = lambda t, d: f"<a href='https://doi.org/{d}' target='_blank'>{t}</a>"
ID = {"chol": "Recursive (Cholesky), in the order of the variables", "girf": "Generalized (order does not matter)", "unit": "One unit of each variable, no correlation"}


def _net(o, R, A, p, names, title, note, key, directed):
    """Significance filter, network and matrix. p: p-values with the shape of A."""
    c = st.columns([1.3, 3])
    al = c[0].selectbox("Links to show", [.05, .1, .01, None], format_func=lambda a: "All" if a is None else f"p below {a:g}", key=o.k("al" + key), persist_state=P) if p is not None else None
    Z = np.array(A, float)
    if not directed:
        np.fill_diagonal(Z, 0)
    if al:
        Z = np.where(np.nan_to_num(p, nan=1.) < al, Z, 0)
    if np.abs(Z).max() > 0:
        R.fig(pl.network(Z, names, directed), title, note + (f" Links with p < {al:g}." if al else ""), data=pd.DataFrame(Z, names, names).reset_index(names="Response" if directed else "Variable"))
    else:
        st.info("No link is significant at this level.")


def _irf(B, S, dr, H, kind, lv):
    """Long table of responses with percentile bands from the draws (B, S)."""
    K = len(S)
    a = em.irf(B, S, H, kind)
    q = np.array([em.irf(b, s, H, kind) for b, s in dr])
    lo, hi = np.percentile(q, [50 - lv / 2, 50 + lv / 2], 0) if len(q) else (a * np.nan,) * 2
    return pd.DataFrame([[s, r, h, a[r, s, h], lo[r, s, h], hi[r, s, h]] for s in range(K) for r in range(K) for h in range(H + 1)], columns=["shock", "response", "step", "est", "lo", "hi"])


def _stable(B):
    K = len(B)
    p = B.shape[1] // K
    C = np.eye(K * p, k=-K)
    C[:K] = B
    return np.linalg.eigvals(C)


def page_mlvar():
    x = panel()
    o = Opt("mlvar", x)
    header("Multilevel panel VAR", "diversity_3", "A VAR whose coefficients vary at random across units. It separates three layers: effects over time inside a unit, links within the same period, and links between the averages of the units. Best with 20 or more periods per unit.",
           D("Epskamp, Waldorp, Mõttus and Borsboom (2018)", "10.1080/00273171.2018.1454823") + ", R package <a href='https://CRAN.R-project.org/package=mlVAR' target='_blank'>mlVAR</a>")
    ids = sorted(set(x.df._id))
    with st.container(border=True, key="opt_mlvar"):
        v, p, _ = o.model(n=3, det=False)
        K = len(v)
        c = st.columns([1.5, 1.5, 1])
        te = o.sel(c[0], "temporal", "Effects over time", {"correlated": "Random, correlated across coefficients", "orthogonal": "Random, uncorrelated", "fixed": "The same in every unit"}, index=0 if K * p <= 6 else 1, help="Correlated random effects are heavy when there are many coefficients. Above six, uncorrelated is the usual choice.")
        co = o.sel(c[1], "contemp", "Links within the period", {"correlated": "Random, correlated", "orthogonal": "Random, uncorrelated", "fixed": "The same in every unit", "unique": "Separate for every unit"}, index=0 if K <= 6 else 1)
        sc = o.tog(c[2], "scale", "Standardize the variables", True)
        with advanced():
            c = st.columns(3)
            ar = o.tog(c[0], "ar", "Own lags only")
            sw = o.tog(c[1], "sw", "Standardize inside every unit too")
            cmp_ = o.tog(c[2], "cmp", "Compare numbers of lags", help="Fits one lag up to the chosen number plus one on the same observations.")
            c = st.columns(4)
            idn = o.sel(c[0], "ident", "Shocks", ID)
            H = o.int(c[1], "H", "Response horizon", 10, 1, 60)
            lv = o.band(c[2], 95)
            nd = o.int(c[3], "nd", "Draws for the band", 500, 0, 5000, step=100)

    def go(cb):
        if te == "correlated" and K * p > 14:
            raise ModelError("More than 14 correlated random effects per equation cannot be estimated reliably. Choose uncorrelated random effects.")
        Y = _data(x, v, [], ids)[0]
        r = em.mlvar(Y, p, te, co, sc, sw, ar, lambda a: cb(a * (.5 if cmp_ else .9)))
        rng = np.random.default_rng(1)
        L = np.array([np.linalg.cholesky(V + 1e-14 * np.eye(len(V))) for V in r["BV"]])
        dr = [(r["B"] + np.einsum("kij,kj->ki", L, rng.normal(size=(K, K * p))), r["Se"]) for _ in range(nd)]
        dr = [d for d in dr if np.abs(_stable(d[0])).max() < 1]
        out = dict(r=r, F=_irf(r["B"], r["Se"], dr, H, idn, lv))
        if cmp_:
            # the same observations for every number of lags
            Z = []
            for y in Y:
                ok = np.array([t > p and np.isfinite(y[t - p - 1:t + 1]).all() for t in range(len(y))])
                Z.append(ok)
            out["cmp"] = [em.mlvar(Y, l, "fixed" if te == "fixed" else "orthogonal", "fixed", sc, sw, ar, keep=Z)["fit"] for l in range(1, p + 2)]
        return out
    r = run(o, go)
    if not r:
        return
    m, q = r["out"]["r"], r["val"]
    v, p, K = q["vars"], q["lags"], len(q["vars"])
    R = report(o, r, "Multilevel panel VAR")
    ev = _stable(m["B"])
    R.cards({"Units": len(m["Bu"]), "Observations": m["n"], "Fewest periods in a unit": int(m["nT"].min()), "Largest eigenvalue": float(np.abs(ev).max())})
    if m["nT"].min() < 20:
        R.note("Some units have fewer than 20 usable periods. The coefficients on the lags are then biased towards zero because the unit averages are estimated.", "warning")
    if any(m["singular"]):
        R.note("Some variances or combinations of the random effects are zero at the maximum. Uncorrelated random effects are simpler and often enough.")
    if q["scale"]:
        R.note("Coefficients are in standard deviations of each variable over the whole panel.")
    t = iter(st.tabs(["Over time", "Within the period", "Between units", "Unit by unit", "Impulse responses", "Fit"], key=o.k("tabs")))
    un = [x.unit(i) for i in ids]
    regs = [f"L{l}.{a}" for l in range(1, p + 1) for a in v]
    with next(t):
        l = st.segmented_control("Lag", list(range(1, p + 1)), default=1, key=o.k("lg"), persist_state=P) or 1 if p > 1 else 1
        s = slice((l - 1) * K, l * K)
        with np.errstate(all="ignore"):
            pv = 2 * stats.norm.sf(np.abs(m["B"] / np.where(m["SE"] > 0, m["SE"], np.nan)))
        _net(o, R, m["B"][:, s], pv[:, s], v, f"Effects over time, lag {l}", "An arrow goes from the lagged variable to the variable it predicts. Solid: positive; dashed: negative.", "t", True)
        T, num = coef_table(m["B"], np.where(m["SE"] > 0, m["SE"], np.nan), v, regs)
        R.table(T, "Average coefficients", "Standard errors in parentheses. * p < 0.10, ** p < 0.05, *** p < 0.01.", numbers=num)
        if q["temporal"] != "fixed":
            R.table(pd.DataFrame(m["SD"].T, columns=v).assign(Regressor=regs)[["Regressor"] + v], "Standard deviations of the coefficients between units", "Zero: the coefficient does not differ between units.")
    with next(t):
        C = em.pcor(m["Se"])
        _net(o, R, C, m["Sep"].max(0), v, "Links within the period: partial correlations", "Partial correlations of the innovations. A link is kept when both regressions behind it are significant.", "c", False)
        R.table(pd.DataFrame(C + np.eye(K), columns=v).assign(Variable=v)[["Variable"] + v], "Partial correlations of the innovations", digits=3)
        d = np.sqrt(np.diag(m["Se"]))
        R.table(pd.DataFrame(m["Se"] / np.outer(d, d), columns=v).assign(Variable=v)[["Variable"] + v], "Correlations of the innovations", digits=3)
    with next(t):
        if "Sb" in m:
            C = em.pcor(m["Sb"])
            _net(o, R, C, m["Sbp"].max(0), v, "Links between units: partial correlations of the unit means", "Do units with a high average of one variable also have a high average of another, holding the others fixed?", "b", False)
            R.table(pd.DataFrame(C + np.eye(K), columns=v).assign(Variable=v)[["Variable"] + v], "Partial correlations of the unit means", digits=3)
        else:
            st.info("The means of at least one variable do not differ between units, so links between units are not defined. This always happens when the variables are standardized inside every unit or demeaned.")
        R.table(pd.DataFrame(dict(Variable=v, Mean=m["mu"], SE=m["muse"], SD=m["musd"])).rename(columns=dict(SE="S.E.", SD="S.D. between units")), "Average level and spread between units", "Intercepts of the regressions; the predictors are centred inside each unit.")
    with next(t):
        if q["temporal"] == "fixed":
            st.info("The effects over time are the same in every unit in this model.")
        else:
            c = st.columns(2)
            i = c[0].selectbox("Equation", range(K), format_func=lambda a: v[a], key=o.k("ue"), persist_state=P)
            j = c[1].selectbox("Regressor", range(K * p), format_func=lambda a: regs[a], key=o.k("ur"), persist_state=P)
            b, s = m["B"][i, j], m["SE"][i, j]
            R.fig(pl.caterpillar(m["Bu"][:, i, j], None, un, regs[j], mean=b, meanband=(b - 1.96 * s, b + 1.96 * s)), f"{regs[j]} in the equation of {v[i]}, by unit", "Predictions for each unit, pulled towards the average. Line and band: average and its 95% interval.", data=pd.DataFrame({"Unit": un, "Coefficient": m["Bu"][:, i, j]}))
            A = pd.DataFrame(m["Bu"].reshape(len(un), -1), columns=[f"{a}: {b_}" for a in v for b_ in regs])
            A.insert(0, "Unit", un)
            R.table(A, "Coefficients of every unit", digits=3)
        if m["Seu"] is not None and K > 1:
            C = np.array([em._cor(s)[np.tril_indices(K, -1)] if np.isfinite(s).all() else np.full(K * (K - 1) // 2, np.nan) for s in m["Seu"]])
            A = pd.DataFrame(C, columns=[f"{v[a]}, {v[b_]}" for a, b_ in zip(*np.tril_indices(K, -1))])
            A.insert(0, "Unit", un)
            R.table(A, "Correlations of the innovations in every unit", digits=3)
    with next(t):
        n = dict(enumerate(v))
        irf_view(o, R, r["out"]["F"], n, n, "Impulse responses of the average unit", f"{q['level']}% interval")
        st.caption("Intervals come from draws of the average coefficients. The covariance of the innovations is held at its estimate.")
    with next(t):
        R.table(pd.DataFrame(m["fit"], columns=["Log likelihood", "AIC", "BIC"]).assign(Equation=v)[["Equation", "Log likelihood", "AIC", "BIC"]], "Fit by equation", digits=2)
        if "cmp" in r["out"]:
            C = r["out"]["cmp"]
            A = pd.DataFrame([[l + 1, *f.sum(0)] for l, f in enumerate(C)], columns=["Lags", "Log likelihood", "AIC", "BIC"])
            R.table(A, "Numbers of lags, same observations", f"Lowest AIC: {int(A.Lags[A.AIC.argmin()])}. Lowest BIC: {int(A.Lags[A.BIC.argmin()])}. Random effects are taken as uncorrelated in this comparison.", 2)
        R.fig(pl.unitcircle(ev), "Stability of the average unit", "Every root must lie inside the circle.")
    R.export()


def page_ripvar():
    x = panel()
    o = Opt("ripvar", x)
    header("Random-intercept panel VAR", "groups_3", "One VAR for all units, with stable differences between units as random intercepts. It is estimated by maximum likelihood from the exact density, so it works with few periods, gaps and missing periods.",
           D("Hamaker, Kuiper and Grasman (2015)", "10.1037/a0038889") + ", " + D("Epskamp (2020)", "10.1007/s11336-020-09697-3") + ", R package <a href='https://CRAN.R-project.org/package=psychonetrics' target='_blank'>psychonetrics</a>")
    ids = sorted(set(x.df._id))
    with st.container(border=True, key="opt_ripvar"):
        v, _, _ = o.model(n=2, det=False, lags=0)
        K = len(v)
        c = st.columns([1.6, 1.2, 1.2])
        ini = o.sel(c[0], "init", "First period of each unit", {"stationary": "From the long-run distribution of the VAR", "free": "Its own covariance matrix"}, help="The long-run distribution is more precise but needs a process that started long ago.")
        bt = o.tog(c[1], "between", "Random intercepts", True, help="Off: a pooled VAR without unit effects.")
        tm = o.tog(c[2], "tmean", "Remove period means", help="Takes out shocks that hit all units alike.")
        with advanced():
            c = st.columns(4)
            idn = o.sel(c[0], "ident", "Shocks", ID)
            H = o.int(c[1], "H", "Response horizon", 10, 1, 60)
            lv = o.band(c[2], 95)
            nd = o.int(c[3], "nd", "Draws for the band", 500, 0, 5000, step=100)
        st.caption("The model has one lag.")

    def go(cb):
        if K > 6:
            raise ModelError("Choose at most six variables for this model.")
        Y = _data(x, v, [], ids)[0]
        Y = [y for y in Y if np.isfinite(y).all(1).any()]
        m = em.RIVar(Y, ini, bt, tm, True, cb)
        alt = em.RIVar(Y, ini, False, tm, True) if bt else None
        s = m.sc
        fF = lambda F, Se, Sb: F * np.outer(s, 1 / s)
        g = lambda f: (lambda b, V: (b, np.sqrt(np.maximum(np.diag(V), 0)), V))(*m.stat(f))
        dr = [(p[0] * np.outer(s, 1 / s), p[1] * np.outer(s, s)) for p in m.draws(nd)]
        F, S = fF(m.F, 0, 0), m.Se * np.outer(s, s)
        return dict(F=g(fF), P=g(em.pdc_), C=g(lambda F, Se, Sb: em.pcor(Se)), B=g(lambda F, Se, Sb: em.pcor(Sb)) if bt else None, icc=g(lambda F, Se, Sb: np.diag(Sb) / (np.diag(Sb) + np.diag(em.gamma0(F, Se)))) if bt else None,
                    Se=S, Sb=m.Sb * np.outer(s, s), mu=m.mu, muse=m.muse, fit=(m.ll_data, m.k, m.aic - 2 * (m.ll_data - m.ll), m.bic - 2 * (m.ll_data - m.ll)), pool=(alt.ll_data, alt.k) if alt else None, n=m.n, N=m.N, pd=m.pd, bound=bool(bt and np.linalg.eigvalsh(m.Sb / np.sqrt(np.outer(np.diag(m.Sb), np.diag(m.Sb)))).min() < 1e-4) if bt else False, I=_irf(F, S, dr, H, idn, lv), gmax=m.gmax)
    r = run(o, go)
    if not r:
        return
    m, q = r["out"], r["val"]
    v, K = q["vars"], len(q["vars"])
    R = report(o, r, "Random-intercept panel VAR")
    F, SE = m["F"][0].reshape(K, K), m["F"][1].reshape(K, K)
    ev = np.linalg.eigvals(F)
    R.cards({"Units": m["N"], "Observations": m["n"], "Log likelihood": m["fit"][0], "Largest eigenvalue": float(np.abs(ev).max())})
    if m["bound"]:
        R.note("The covariance of the unit effects is at the edge of its range: some unit effects have no variance or are perfectly correlated. Standard errors that involve them are not shown.", "warning")
    if not m["pd"]:
        R.note("The likelihood is flat in some direction, so some standard errors are not defined. Fewer variables or the other choice for the first period may help.", "warning")
    t = iter(st.tabs(["Over time", "Within the period", "Between units", "Impulse responses", "Tests and fit"], key=o.k("tabs")))
    Mx = lambda z: z.reshape(K, K)

    def zp(b, s):
        with np.errstate(all="ignore"):
            return 2 * stats.norm.sf(np.abs(b / np.where(s > 0, s, np.nan)))
    with next(t):
        _net(o, R, Mx(m["P"][0]), Mx(zp(m["P"][0], m["P"][1])), v, "Effects over time: partial directed correlations", "An arrow goes from the lagged variable to the variable it predicts. Solid: positive; dashed: negative.", "t", True)
        T, num = coef_table(F, SE, v, [f"L1.{a}" for a in v])
        R.table(T, "Coefficients within units", "Standard errors in parentheses. * p < 0.10, ** p < 0.05, *** p < 0.01.", numbers=num)
        R.table(pd.DataFrame(dict(Variable=v, Mean=m["mu"], SE=m["muse"])).rename(columns=dict(SE="S.E.")), "Means")

    def block(z, title, note, key, S, st_, edge=False):
        A, s = Mx(z[0]), Mx(z[1]) * (np.nan if edge else 1)
        _net(o, R, A, None if edge else Mx(zp(z[0], z[1])), v, title, note, key, False)
        i, j = np.tril_indices(K, -1)
        d = np.sqrt(np.diag(S))
        R.table(pd.DataFrame({"First": [v[a] for a in j], "Second": [v[a] for a in i], "Correlation": (S / np.outer(d, d))[i, j], "Partial correlation": A[i, j], "S.E.": s[i, j], "p-value": zp(A[i, j], s[i, j])}), st_, "No standard errors: the covariance of the unit effects is at the edge of its range." if edge else "Standard errors refer to the partial correlations.", 3)
    with next(t):
        block(m["C"], "Links within the period: partial correlations", "Partial correlations of the innovations.", "c", m["Se"], "Correlations of the innovations")
    with next(t):
        if m["B"]:
            block(m["B"], "Links between units: partial correlations of the unit effects", "Stable differences between units, net of the movements over time.", "b", m["Sb"], "Correlations of the unit effects", m["bound"])
            R.table(pd.DataFrame({"Variable": v, "S.D. of the unit effects": np.sqrt(np.diag(m["Sb"])), "Share of variance between units": m["icc"][0], "S.E.": m["icc"][1] * (np.nan if m["bound"] else 1)}), "How much of the variance lies between units", digits=3)
        else:
            st.info("The model has no random intercepts.")
    with next(t):
        n = dict(enumerate(v))
        irf_view(o, R, m["I"], n, n, "Impulse responses within a unit", f"{q['level']}% interval")
    with next(t):
        rows, V = [], m["F"][2]
        for i in range(K):
            for j in [k for k in range(K) if k != i] + ([-1] if K > 2 else []):
                k = [i * K + j] if j >= 0 else [i * K + a for a in range(K) if a != i]
                b = m["F"][0][k]
                w = float(b @ np.linalg.pinv(V[np.ix_(k, k)]) @ b)
                rows.append([v[i], v[j] if j >= 0 else "All other variables", w, len(k), stats.chi2.sf(w, len(k))])
        R.table(pd.DataFrame(rows, columns=["Response", "Predictor left out", "Wald", "d.f.", "p-value"]), "Granger causality within units", "H0: the lag of the predictor has no effect.", 3)
        f = m["fit"]
        R.table(pd.DataFrame([[f[0], f[1], f[2], f[3]]], columns=["Log likelihood", "Parameters", "AIC", "BIC"]), "Fit", "BIC counts the units.", 2)
        if m["pool"]:
            lr, d = 2 * (f[0] - m["pool"][0]), f[1] - m["pool"][1]
            R.table(pd.DataFrame([[max(lr, 0), d, stats.chi2.sf(max(lr, 0), d)]], columns=["LR", "d.f.", "p-value (upper limit)"]), "Are there differences between units?", "H0: no random intercepts. The variances are at the edge of their range under H0, so the true p-value is smaller than the one shown.", 3)
        R.fig(pl.unitcircle(ev), "Stability", "Every root must lie inside the circle.")
    R.export()
