"""Pages of the Bayesian hierarchical panel VAR for forecasting (R package bpvars)."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import hpvar as eh
from engine.core import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, P, advanced, coef_table, header, irf_view, panel, report, run

REF = "Woźniak (2025), R package <a href='https://CRAN.R-project.org/package=bpvars' target='_blank'>bpvars</a>, and <a href='https://doi.org/10.1002/jae.1082' target='_blank'>Jarociński (2010)</a>"
KIND = {"panel": "Hierarchical: each unit its own VAR, common prior mean", "jaro": "Jarociński (2010): flat prior on the common mean", "group": "Groups: units of a group share one VAR", "gprior": "Group prior: own VARs, one prior mean per group"}
IRFC = ["shock", "response", "step"]


def rhat(x):
    """Split R-hat over chains. x: chains x draws x ..."""
    n = x.shape[1] // 2
    if n < 5:
        return np.full(x.shape[2:], np.nan)
    q = np.concatenate([x[:, :n], x[:, -n:]])
    w = q.var(1, ddof=1).mean(0)
    with np.errstate(all="ignore"):
        return np.sqrt((n - 1) / n + q.mean(1).var(0, ddof=1) / w)


def _data(x, v, ex, ids):
    """Unit arrays over the longest run of periods each unit is observed; inner gaps stay missing."""
    Y, Z, T = [], [], []
    for u in ids:
        d = x.df[x.df._id == u].set_index("_t")
        d = d.reindex(range(int(d.index.min()), int(d.index.max()) + 1))
        k = np.where(np.isfinite(d[v].to_numpy(float)).any(1))[0]
        if not len(k):
            raise ModelError(f"{x.unit(u)} has no observation of the chosen variables.")
        d = d.iloc[k[0]:k[-1] + 1]
        Y.append(d[v].to_numpy(float))
        Z.append(d[ex].to_numpy(float) if ex else None)
        T.append(d.index.to_numpy())
        if ex and not np.isfinite(Z[-1]).all():
            raise ModelError(f"An exogenous variable has missing values in {x.unit(u)}. They must be complete over the periods used.")
    return Y, Z if ex else None, T


def _exfuture(x, u, ex, t1, H, how):
    """Future values of the exogenous variables: from the data where they exist, otherwise the last value or the mean."""
    d = x.df[x.df._id == u].set_index("_t")[ex]
    f = d.reindex(range(int(t1) + 1, int(t1) + H + 1)).to_numpy(float)
    b = d.loc[:t1].iloc[-1].to_numpy(float) if how == "last" else d.loc[:t1].mean().to_numpy(float)
    return np.where(np.isfinite(f), f, b)


def page_hpvar():
    x = panel()
    o = Opt("hpvar", x)
    header("Bayesian panel VAR for forecasting", "online_prediction", "Every unit has its own VAR and the units inform each other through a common prior. Handles short and unbalanced samples, missing values, groups of units, conditional forecasts and variables with bounds such as rates.", REF)
    ids = sorted(set(x.df._id))
    with st.container(border=True, key="opt_hpvar"):
        v, p, _ = o.model(n=3, det=False)
        c = st.columns([2, 1, 1])
        kd = o.sel(c[0], "kind", "Model", KIND)
        H = o.int(c[1], "H", "Forecast horizon", 8, 1, 60)
        lv = o.band(c[2], 68)
        gr, G, gv = kd in ("group", "gprior"), 1, None
        if gr:
            c = st.columns([2, 1, 1])
            gv = o.sel(c[0], "gvar", "Groups of units", {None: "Estimated from the data"} | {a: f"Values of {a}" for a in x.vars}, help="A variable that takes one value for each unit defines the groups, for example a region code. Otherwise the groups are estimated.")
            G = o.int(c[1], "G", "Number of groups", 2, 1, 20, off=gv is not None)
        c = st.columns(2)
        ex = o.multi(c[0], "exog", "Exogenous variables", [a for a in x.vars if a not in v])
        fex = o.sel(c[1], "fex", "Their future values", {"last": "Data if available, otherwise last value", "mean": "Data if available, otherwise mean"}, off=not ex)
        mc = o.chain(3000, 1000, 1)
        with advanced():
            c = st.columns(4)
            nch = o.int(c[0], "chains", "Independent chains", 2, 1, 8, help="Two or more chains let you check convergence.")
            sta = o.multi(c[1], "stat", "Stationary variables", v, help="Their prior mean is zero instead of a random walk.")
            sc = o.tog(c[2], "scale", "Standardize variables inside the sampler", True, help="The prior does not adapt to the units of measurement. Standardizing makes the results independent of them.")
            oos = o.tog(c[3], "oos", "Forecast evaluation out of sample", help="Estimates the model again at each origin and compares forecasts with the data.")
            c = st.columns(4)
            lam = o.num(c[0], "lam", "Prior mean of ν", 72, 1., None, step=1., help="Large: the units have similar error covariances.")
            sw = o.num(c[1], "sw", "Prior scale of w", 1, .0001, None, step=.1, help="Overall looseness of the coefficients around the common mean.")
            mm = o.num(c[2], "mm", "Prior mean of m", 1, None, None, step=.1, help="Persistence towards which the coefficients are shrunk: one is the random walk.")
            tr = max(p + 3, int(.7 * len(set(x.df._t))))
            c = st.columns(4)
            tr = o.int(c[0], "train", "Periods in the first estimation", tr, p + 3, None, off=not oos)
            ev = o.int(c[1], "every", "Move the origin by", 4, 1, 50, off=not oos)
            oh = o.int(c[2], "ohor", "Steps to evaluate", min(4, H), 1, 40, off=not oos)
        B, cond = None, None
        with st.expander("Bounds and conditional forecasts", icon=":material/tune:"):
            if o.tog(st, "bnd", "Bounds for some variables, for example 0 and 100 for a rate"):
                E = st.data_editor(pd.DataFrame({"Variable": v, "Lowest": np.nan, "Highest": np.nan}), hide_index=True, disabled=["Variable"], key=o.k("bnd" + "_".join(v)), column_config={a: st.column_config.NumberColumn(a) for a in ("Lowest", "Highest")})
                B = E[["Lowest", "Highest"]].to_numpy(float)
                o.lab["Bounds"] = "; ".join(f"{a}: {b[0]:g} to {b[1]:g}" for a, b in zip(v, B) if np.isfinite(b).any()) or "none"
            if o.tog(st, "cnd", "Fix the future path of some variables", help="The other variables are forecast given these values."):
                E = st.data_editor(pd.DataFrame(np.full((H, len(v)), np.nan), columns=v).assign(Step=range(1, H + 1))[["Step"] + v], hide_index=True, disabled=["Step"], key=o.k(f"cnd{H}" + "_".join(v)), column_config={a: st.column_config.NumberColumn(a) for a in v})
                cond = E[v].to_numpy(float)
                rl = o.sel(st.columns(2)[0], "crel", "The values are", {"abs": "Levels, the same in every unit", "rel": "Changes from the last value of each unit"})
                st.caption("Leave a cell empty to forecast that value.")
                o.lab["Fixed values"] = f"{int(np.isfinite(cond).sum())} cells"

    def go(cb):
        Y, Z, T = _data(x, v, ex, ids)
        ga = None
        gl = None
        if gr and gv:
            q = x.df.groupby("_id")[gv]
            if q.nunique(dropna=False).max() > 1:
                raise ModelError(f"{gv} changes over time inside a unit, so it cannot define groups.")
            gl, ga = np.unique(q.first().reindex(ids).to_numpy(), return_inverse=True)
        k = dict(p=p, kind=kd, G=min(G, len(ids)), groups=ga, stationary=[a in sta for a in v], scale=sc)
        N = len(v)
        pr = {} if kd == "jaro" else dict(lam=lam, s_w=sw, mu_m=mm)
        sh = .5 if oos else 1.
        ms = []
        for j in range(nch):
            ms.append(eh.HP(Y, Z=Z, prior=pr, **k, **(mc | dict(seed=mc["seed"] + 1000 * j)), cb=lambda a, j=j: cb(sh * (j + a) / nch)))
        m = ms[0]
        lb, ub = (np.where(np.isfinite(B[:, 0]), B[:, 0], -np.inf), np.where(np.isfinite(B[:, 1]), B[:, 1], np.inf)) if B is not None else (None, None)
        if B is not None and (lb >= ub).any():
            raise ModelError("A lowest value must be smaller than the highest value.")
        L = np.array([np.where(np.isfinite(y[-1]), y[-1], np.nanmean(y, 0)) for y in Y])
        cd = None if cond is None else cond[None] + (L[:, None] if rl == "rel" else 0) * np.ones((len(ids), 1, 1))
        Zf = np.array([_exfuture(x, u, ex, t[-1], H, fex) for u, t in zip(ids, T)]) if ex else None
        a = 50 - lv / 2
        F = np.concatenate([q.forecast(H, Zf, cd, lb, ub, seed=mc["seed"] + 7 * i)[0] for i, q in enumerate(ms)])
        F = np.moveaxis(np.array([F.mean(0), F.std(0), *np.percentile(F, [50, a, 100 - a, 5, 95], axis=0)]), 0, -1)
        cat = lambda f: np.concatenate([f(q) for q in ms])
        A, S = cat(lambda q: q.A), cat(lambda q: q.S)
        th = max(1, len(A) // 1000)
        IG = np.concatenate([q.irf(H, True)[::max(1, len(q.A) // 1000)] for q in ms])
        pc = lambda I: np.moveaxis(np.array([*np.percentile(I, [50, a, 100 - a], axis=0), I.mean(0), I.std(0)]), 0, -1)
        IU = pc(np.concatenate([q.irf(H)[::th] for q in ms]).astype("f4"))
        gg = np.array([np.bincount(q, minlength=m.G) for q in cat(lambda q: q.ga).T]) / len(A) if gr else None
        hy = np.array([q.H for q in ms])
        out = dict(F=F, irfg=pc(IG), irfu=IU, vdg=eh.fevd(IG).mean(0), A=np.array([A.mean(0), A.std(0)]), S=S.mean(0), Ag=np.array([cat(lambda q: q.Ag).mean(0), cat(lambda q: q.Ag).std(0)]), Sg=cat(lambda q: q.Sg).mean(0), hyper=hy[:, ::max(1, hy.shape[1] // 2000)],
                   hsum=np.concatenate(hy), rA=rhat(np.array([q.A for q in ms])), rS=rhat(np.array([q.S for q in ms])), rH=rhat(np.log(np.maximum(np.abs(hy), 1e-300))), gprob=gg, glab=None if gl is None else [f"{gv} = {g:g}" if isinstance(g, (int, float, np.number)) else str(g) for g in gl],
                   acc=np.mean([q.acc for q in ms]), Y=Y, T=T, ids=ids, miss=int(sum(np.isnan(y).sum() for y in Y)), ex=ex)
        out["roots"] = np.array([np.abs(np.linalg.eigvals(_comp(a, N, p))).max() for a in A.mean(0)])
        if oos:
            z = eh.poos(Y, Z, tr, oh, lb, ub, cb=lambda a: cb(.5 + .5 * a), every=ev, prior=pr, **k, **(mc | dict(draws=max(300, mc["draws"] // 3), burn=max(300, mc["burn"] // 2))))
            rw = [[y[len(y) - min(map(len, Y)) + q] for y in Y] for q in z["origins"]]
            n = min(map(len, Y))
            ac = np.array([[y[len(y) - n + q + 1:len(y) - n + q + 1 + oh] for y in Y] for q in z["origins"]])
            out["oos"], out["rw"], out["norg"] = eh.scores(z), np.sqrt(np.nanmean((ac - np.array(rw)[:, :, None]) ** 2, 0)), len(z["origins"])
        return out
    r = run(o, go, note="The random numbers are fixed by the seed, so the results can be reproduced.")
    if not r:
        return
    z, q = r["out"], r["val"]
    V, N, K = q["vars"], len(q["vars"]), z["A"].shape[2]
    un = {i: x.unit(u) for i, u in enumerate(z["ids"])}
    regs = [f"L{l}.{a}" for l in range(1, q["lags"] + 1) for a in V] + ["Constant"] + list(z["ex"])
    ng = z["Ag"].shape[1]
    gn = z["glab"] or [f"Group {i + 1}" for i in range(ng)]
    R = report(o, r, "Bayesian panel VAR for forecasting")
    rm = np.nanmax(z["rA"]) if np.isfinite(z["rA"]).any() else np.nan
    R.cards({"Units": len(un), "Periods per unit": f"{np.mean([len(y) for y in z['Y']]):.1f}", "Missing values filled": z["miss"], "Draws kept": len(z["hsum"]), "Largest R-hat": rm, "Largest root over units": float(z["roots"].max())})
    if rm > 1.1:
        R.note("Some coefficients have not converged (R-hat above 1.1). Use more draws and a longer burn-in before you report the results.", "warning")
    t = st.tabs(["Forecasts"] + (["Out of sample"] if "oos" in z else []) + ["Impulse responses", "Variance decomposition", "Coefficients"] + (["Groups"] if z["gprob"] is not None else []) + ["Prior and convergence"], key=o.k("tabs"))
    t = iter(t)
    with next(t):
        c = st.columns(2)
        u = c[0].selectbox("Unit", list(un), format_func=lambda i: un[i], key=o.k("fu"), persist_state=P)
        g = c[1].selectbox("Variable", range(N), format_func=lambda i: V[i], key=o.k("fv"), persist_state=P)
        F, y, tt = z["F"][u, :, g], z["Y"][u][-30:, g], z["T"][u]
        d = x.df[x.df._id == z["ids"][u]].set_index("_t")[V[g]]
        R.fig(pl.fan(x.time(tt[-30:]), y, x.time(tt[-1] + np.arange(1, q["H"] + 1)), [(F[:, 5], F[:, 6], "90% band")] * (q["level"] < 90) + [(F[:, 3], F[:, 4], f"{q['level']}% band")], F[:, 2], ytitle=V[g], centername="Posterior median"), f"Forecast of {V[g]}: {un[u]}",
              data=pd.DataFrame(F, columns=["Mean", "S.D.", "Median", "Lower", "Upper", "5%", "95%"]).assign(Period=[x.tlab(tt[-1] + s + 1) for s in range(q["H"])]))
        rows = [[un[i], V[j], x.tlab(z["T"][i][-1] + s + 1), s + 1] + list(z["F"][i, s, j, [2, 3, 4, 0, 1]]) for i in un for j in range(N) for s in range(q["H"])]
        R.table(pd.DataFrame(rows, columns=["Unit", "Variable", "Period", "Step", "Median", "Lower", "Upper", "Mean", "S.D."]), "Forecasts of all units", f"Predictive distribution, {q['level']}% bands.")
    if "oos" in z:
        with next(t):
            s = z["oos"]
            nh = s["RMSFE"].shape[1]
            rows = [[V[j], h + 1, s["RMSFE"][-1, h, j], s["RMSFE"][-1, h, j] / np.sqrt(np.nanmean(z["rw"][:, h, j] ** 2)), s["MAFE"][-1, h, j], s["LPS"][-1, h, j]] for j in range(N) for h in range(nh)]
            R.table(pd.DataFrame(rows, columns=["Variable", "Step", "RMSFE", "RMSFE / random walk", "MAFE", "Log predictive score"]), "Accuracy of the forecasts, all units", f"{z['norg']} forecast origins. A ratio below one beats the random walk. Higher log scores are better.", 3)
            j = st.selectbox("Variable ", range(N), format_func=lambda i: V[i], key=o.k("ov"), persist_state=P)
            R.fig(pl.heat(s["RMSFE"][:-1, :, j] / z["rw"][:, :, j], [f"h = {h + 1}" for h in range(nh)], list(un.values()), "Ratio", text=len(un) <= 40, height=160 + 22 * len(un)), f"RMSFE relative to the random walk: {V[j]}")
    with next(t):
        c = st.columns(2)
        w = c[0].selectbox("Responses of", [f"g{i}" for i in range(ng)] + list(un), format_func=lambda i: un[i] if i in un else ("Common mean of the units" if ng == 1 else gn[int(i[1:])]), key=o.k("iw"), persist_state=P)
        I = z["irfu"][w] if w in un else z["irfg"][int(w[1:])]
        s, a, h = np.meshgrid(range(N), range(N), range(I.shape[2]), indexing="ij")
        D = pd.DataFrame({"shock": s.ravel(), "response": a.ravel(), "step": h.ravel()})
        for i, n in enumerate(("est", "lo", "hi", "mean", "sd")):
            D[n] = I[..., i].transpose(1, 0, 2).ravel()
        nn = dict(enumerate(V))
        irf_view(o, R, D, nn, nn, "Impulse responses, recursive identification", f"{q['level']}% credible band", est="Posterior median")
    with next(t):
        w = st.selectbox("Decomposition of", range(ng), format_func=lambda i: "Common mean of the units" if ng == 1 else gn[i], key=o.k("dw"), persist_state=P)
        S = 100 * z["vdg"][w]
        R.fig(pl.shares(None, list(range(N)), [(b, CAT[j % 8], "", (lambda a, j=j: (np.arange(S.shape[2]), S[a, j] / 100))) for j, b in enumerate(V)], dict(enumerate(V))), "Forecast error variance decomposition", "Recursive identification, posterior mean.")
        R.table(pd.DataFrame([[V[a], h] + list(S[a, :, h]) for a in range(N) for h in range(S.shape[2])], columns=["Variable", "Horizon"] + [f"Shock: {b}" for b in V]), "Variance decomposition, posterior mean", "Percent.", 1)
    with next(t):
        w = st.selectbox("Coefficients of", [f"g{i}" for i in range(ng)] + list(un), format_func=lambda i: un[i] if i in un else ("Common mean of the units" if ng == 1 else gn[int(i[1:])]), key=o.k("cw"), persist_state=P)
        B, C, nm = (z["A"][:, w], z["S"][w], un[w]) if w in un else (z["Ag"][:, int(w[1:])], z["Sg"][int(w[1:])], "common mean" if ng == 1 else gn[int(w[1:])])
        a, n = coef_table(B[0].T, B[1].T, V, regs)
        R.table(a, f"Coefficients: {nm}", "Posterior means, posterior standard deviations in parentheses. Stars compare the mean with its standard deviation (normal approximation).", numbers=n)
        R.table(pd.DataFrame(C, columns=V).assign(**{" ": V})[[" "] + V], f"Error covariance matrix, posterior mean: {nm}", digits=4)
        c = st.columns(2)
        e = c[0].selectbox("Equation", range(N), format_func=lambda i: V[i], key=o.k("ce"), persist_state=P)
        k = c[1].selectbox("Regressor", range(K), format_func=lambda i: regs[i], key=o.k("ck"), persist_state=P)
        R.fig(pl.caterpillar(z["A"][0, :, k, e], z["A"][1, :, k, e], list(un.values()), "Posterior mean by unit", mean=z["Ag"][0, 0, k, e] if ng == 1 else None), f"{regs[k]} in the equation of {V[e]}, by unit")
    if z["gprob"] is not None:
        with next(t):
            g = z["gprob"]
            R.table(pd.DataFrame({"Unit": list(un.values()), "Group": [gn[i] for i in g.argmax(1)]} | {f"P({n})": g[:, i] for i, n in enumerate(gn)}), "Membership of the groups", "Posterior probabilities. With several chains the group numbers may be exchanged between chains, so compare them one chain at a time." if q["gvar"] is None else "Set by the chosen variable.", 3)
            R.fig(pl.heat(g.T, list(un.values()), gn, "Probability", 0, 1, height=150 + 45 * len(gn)), "Probability of belonging to each group")
    with next(t):
        hn = ["ν: similarity of the covariances", "m: persistence of the prior mean", "w: looseness of the coefficients", "s: overall scale"]
        kp = [i for i in range(4) if not (q["kind"] == "jaro" and i < 3)]
        h = z["hsum"]
        R.table(pd.DataFrame([[hn[i], h[:, i].mean(), h[:, i].std(), *np.percentile(h[:, i], [5, 50, 95]), z["rH"][i]] for i in kp], columns=["Parameter", "Mean", "S.D.", "5%", "Median", "95%", "R-hat"]), "Hyperparameters", "On the scale used inside the sampler. R-hat near one: the chains agree." + (" ν is updated by a random walk with an acceptance rate of %.2f." % z["acc"] if q["kind"] != "jaro" else ""), 4)
        i = st.selectbox("Trace of", range(len(kp)), format_func=lambda i: hn[kp[i]], key=o.k("tr"), persist_state=P)
        X = z["hyper"][:, :, kp[i]]
        R.fig(pl.lines(np.arange(X.shape[1]), list(X), [f"Chain {j + 1}" for j in range(len(X))], hn[kp[i]].split(":")[0], "Kept draw"), f"Trace of {hn[kp[i]]}")
        R.table(pd.DataFrame([["Coefficients of the units", np.nanmedian(z["rA"]), rm, 100 * np.nanmean(z["rA"] > 1.1)], ["Error covariances", np.nanmedian(z["rS"]), np.nanmax(z["rS"]), 100 * np.nanmean(z["rS"] > 1.1)]], columns=["Block", "Median R-hat", "Largest R-hat", "Above 1.1, %"]), "Convergence", "Split R-hat of Gelman and Rubin over the chains.", 3)
    R.export()


def _comp(A, N, p):
    F = np.zeros((N * p, N * p))
    F[:N] = A[:N * p].T
    F[N:, :-N] = np.eye(N * (p - 1))
    return F
