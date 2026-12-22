"""Interactive figures (plotly), drawn so that they can go straight into an article."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from .colors import CAT, STYLES, resolve_colorscale



class _Style:
    """Choices of the sidebar, separate for each reader."""
    base = {"style": "Sunny", "scale": "Parula", "size": 13}

    def __getitem__(self, k):
        return st.session_state.get("fig_" + k, self.base[k])

    def __setitem__(self, k, v):
        st.session_state["fig_" + k] = v


S = _Style()
INK, SOFT, GRID = "#33291a", "#6f624c", "#eee6d3"


def main():
    return STYLES[S["style"]]


def scale():
    return resolve_colorscale(S["scale"])


def rgba(h, a):
    return "rgba(%d,%d,%d,%g)" % (*(int(h[i:i + 2], 16) for i in (1, 3, 5)), a)


def finish(f, height, legend=False, unified=True):
    n = S["size"]
    f.update_layout(template="none", height=int(height), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=legend,
                    font=dict(size=n, color=INK, family="Source Sans Pro, Arial, sans-serif"), margin=dict(l=58, r=18, t=34, b=46),
                    legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, xanchor="left", yref="container", font=dict(size=n)),
                    hovermode="x unified" if unified else "closest", hoverlabel=dict(bgcolor="white", font_size=n))
    if legend:
        f.update_layout(margin_t=74, legend_y=.995, legend_yanchor="top")
    f.update_xaxes(showgrid=False, zeroline=False, linecolor=SOFT, ticks="outside", tickcolor=SOFT, tickfont=dict(size=n - 1, color=SOFT), automargin=True)
    f.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(size=n - 1, color=SOFT), automargin=True)
    f.update_xaxes(title_font_size=n)
    f.update_yaxes(title_font_size=n)
    f.update_annotations(font=dict(size=n, color=INK))
    return f


def grid(rows, cols, titles, **k):
    return make_subplots(rows, cols, subplot_titles=titles, horizontal_spacing=min(.07, .5 / cols), vertical_spacing=min(.17, .5 / rows), **k)


def band(f, x, lo, hi, color, name="Band", row=None, col=None, show=False, group=None):
    x, lo, hi = np.asarray(x), np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        f.add_scatter(x=np.r_[x[ok], x[ok][::-1]], y=np.r_[hi[ok], lo[ok][::-1]], fill="toself", fillcolor=color, line=dict(width=0), mode="lines",
                      hoverinfo="skip", name=name, showlegend=show, legendgroup=group or name, row=row, col=col)


def fmtband(lo, hi):
    return [f" [{a:.4g}, {b:.4g}]" if np.isfinite(a) and np.isfinite(b) else "" for a, b in zip(lo, hi)]


def irf(d, shocks, resps, sname, rname, bandname="Band", extra=None, outer=None, units=None, ytitle="Response", estname="Estimate"):
    """d: shock, response, step, est, lo, hi. One row per response, one column per shock; a single shock wraps."""
    L, B, L2 = main()
    wrap = len(shocks) == 1 or len(resps) == 1
    cells = [(s, r) for r in resps for s in shocks]
    nc = min(3, len(cells)) if wrap else len(shocks)
    nr = int(np.ceil(len(cells) / nc))
    f = grid(nr, nc, [f"{sname[s]} → {rname[r]}" for s, r in cells])
    for i, (s, r) in enumerate(cells):
        a = d[(d.shock == s) & (d.response == r)]
        ro, co, first = i // nc + 1, i % nc + 1, i == 0
        if units is not None:
            U = units(s, r)
            x = np.tile(np.r_[a.step, np.nan], len(U))
            f.add_scatter(x=x, y=np.column_stack([U, np.full(len(U), np.nan)]).ravel(), mode="lines", line=dict(color="rgba(140,120,80,.38)", width=1),
                          name="Units", showlegend=first, legendgroup="u", hoverinfo="skip", row=ro, col=co)
        if outer:
            band(f, a.step, a[outer[0]], a[outer[1]], "rgba(150,140,120,.20)", outer[2], ro, co, first)
        band(f, a.step, a.lo, a.hi, B, bandname, ro, co, first)
        f.add_scatter(x=a.step, y=a.est, mode="lines", line=dict(color=L, width=2.4), name=estname, showlegend=first, legendgroup="e", customdata=fmtband(a.lo, a.hi),
                      hovertemplate="%{y:.4g}%{customdata}<extra></extra>", row=ro, col=co)
        if extra:
            f.add_scatter(x=a.step, y=a[extra[0]], mode="lines", line=dict(color=L2, width=1.8, dash="dash"), name=extra[1], showlegend=first, legendgroup="x",
                          hovertemplate="%{y:.4g}<extra>" + extra[1] + "</extra>", row=ro, col=co)
        f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=ro, col=co)
    f.update_xaxes(title_text="Horizon", row=nr)
    f.update_yaxes(title_text=ytitle, col=1)
    return finish(f, 90 + (250 if nr > 1 else 310) * nr, True)


def shares(d, resps, segs, rname, ytitle="Share of the forecast error variance, %"):
    """Stacked shares by step. segs: list of (label, colour, pattern, function(response) -> steps, values)."""
    nc = min(3, len(resps))
    nr = int(np.ceil(len(resps) / nc))
    f = grid(nr, nc, [rname[r] for r in resps])
    for i, r in enumerate(resps):
        for lab, c, pat, fn in segs:
            x, y = fn(r)
            f.add_bar(x=x, y=100 * np.asarray(y), name=lab, legendgroup=lab, showlegend=i == 0, marker=dict(color=c, line=dict(color="white", width=1), pattern=dict(shape=pat, fgcolor="white", bgcolor=c, size=6, solidity=.3)),
                      hovertemplate="%{y:.1f}%<extra>" + lab + "</extra>", row=i // nc + 1, col=i % nc + 1)
    f.update_layout(barmode="stack", bargap=.12)
    f.update_yaxes(range=[0, 100.01])
    f.update_yaxes(title_text=ytitle, col=1)
    f.update_xaxes(title_text="Horizon", row=nr)
    return finish(f, 100 + 270 * nr, True)


def lines(x, Y, names, ytitle="", xtitle="", bands=None, colors=None, zero=False, height=380, markers=False):
    f = go.Figure()
    for j, n in enumerate(names):
        c = (colors or ([main()[0]] if len(names) == 1 else CAT))[j % 8]
        if bands:
            band(f, x, bands[j][0], bands[j][1], rgba(c, .18) if len(names) > 1 else main()[1], n + " band")
        f.add_scatter(x=x, y=Y[j], mode="lines+markers" if markers else "lines", name=n, line=dict(color=c, width=2.2), marker=dict(size=8), hovertemplate="%{y:.4g}")
    if zero:
        f.add_hline(y=0, line=dict(color="#8a7a5c", width=1))
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, len(names) > 1)


def panels(x, Y, names, ytitle="", xtitle="", bands=None, zero=True, markers=None, nc=3, h=230, overlay=None):
    """Small multiples, one line each."""
    L, B, L2 = main()
    nc = min(nc, len(names))
    nr = int(np.ceil(len(names) / nc))
    f = grid(nr, nc, list(names))
    for j in range(len(names)):
        ro, co = j // nc + 1, j % nc + 1
        xx = x[j] if isinstance(x, list) else x
        if bands:
            band(f, xx, bands[j][0], bands[j][1], B, "Band", ro, co, j == 0)
        f.add_scatter(x=xx, y=Y[j], mode="lines", line=dict(color=L, width=2), name="Estimate", showlegend=False, hovertemplate="%{y:.4g}<extra></extra>", row=ro, col=co)
        if zero:
            f.add_hline(y=0, line=dict(color="#b5a88c", width=1), row=ro, col=co)
    f.update_yaxes(title_text=ytitle, col=1)
    f.update_xaxes(title_text=xtitle, row=nr)
    return finish(f, 80 + (h if nr > 1 else h + 60) * nr)


def heat(Z, x, y, title="", zmin=None, zmax=None, text=True, fmt=".2f", height=None, xtitle="", ytitle="", mid=None):
    Z = np.asarray(Z, float)
    small = text and Z.size <= 400
    f = go.Figure(go.Heatmap(z=Z, x=[str(a) for a in x], y=[str(a) for a in y], colorscale=scale(), zmin=zmin, zmax=zmax, zmid=mid, xgap=1.5, ygap=1.5, hoverongaps=False,
                             colorbar=dict(title=dict(text=title, side="right"), thickness=14, outlinewidth=0), texttemplate="%{z:" + fmt + "}" if small else None,
                             hovertemplate="%{y} / %{x}<br>%{z:.3f}<extra></extra>"))
    f.update_yaxes(autorange="reversed", title_text=ytitle, type="category")
    f.update_xaxes(title_text=xtitle, type="category")
    finish(f, height or min(900, 130 + max(26, 34 if small else 14) * len(Z)), unified=False)
    f.update_yaxes(showgrid=False)
    return f


def caterpillar(b, se, names, title, mean=None, meanband=None, z=1.96, xtitle="Estimate"):
    """Units sorted by their estimate, with the average and its band."""
    b, se = np.asarray(b, float), np.asarray(se, float) if se is not None else None
    o = np.argsort(b)
    o = o[np.isfinite(b[o])]
    L, B, L2 = main()
    f = go.Figure()
    if meanband is not None and np.isfinite(meanband).all():
        f.add_vrect(x0=meanband[0], x1=meanband[1], fillcolor=B, line_width=0)
    if mean is not None:
        f.add_vline(x=mean, line=dict(color=L, width=2))
    err = dict(type="data", array=z * se[o], color="#8a7a5c", thickness=1.4, width=0) if se is not None else None
    f.add_scatter(x=b[o], y=[str(names[i]) for i in o], mode="markers", marker=dict(size=9, color=L2, line=dict(color="white", width=1)), error_x=err, hovertemplate="%{y}: %{x:.4g}<extra></extra>")
    f.add_vline(x=0, line=dict(color="#8a7a5c", width=1, dash="dot"))
    f.update_xaxes(title_text=xtitle or title)
    f.update_yaxes(type="category")
    return finish(f, max(300, 90 + 20 * len(o)), unified=False)


def bars(x, y, ytitle="", xtitle="", names=None, height=340, colors=None):
    """Grouped bars; y is a list of series."""
    f = go.Figure()
    for j, v in enumerate(y):
        f.add_bar(x=x, y=v, name=names[j] if names else "", marker=dict(color=(colors or ([main()[0]] if len(y) == 1 else CAT))[j], line=dict(color="white", width=1)), hovertemplate="%{y:.4g}")
    f.update_layout(barmode="group", bargap=.35)
    f.update_yaxes(title_text=ytitle)
    f.update_xaxes(title_text=xtitle)
    return finish(f, height, len(y) > 1)


def fan(hx, hy, fx, bands, center, actual=None, name="", ytitle="", centername="Median", path=None, unit_last=None):
    """History, nested forecast bands and the central path."""
    L, B, L2 = main()
    f = go.Figure()
    x0, y0 = hx[-1], hy[-1]
    X = np.concatenate([np.asarray([x0]), np.asarray(fx)])
    for i, (lo, hi, lab) in enumerate(bands):
        band(f, X, np.r_[y0, lo], np.r_[y0, hi], rgba(L, .16 + .10 * i) if L.startswith("#") else B, lab, show=True)
    f.add_scatter(x=hx, y=hy, mode="lines", line=dict(color=INK, width=2), name="Data", hovertemplate="%{y:.4g}")
    f.add_scatter(x=X, y=np.r_[y0, center], mode="lines", line=dict(color=L, width=2.4), name=centername, hovertemplate="%{y:.4g}")
    if path is not None:
        f.add_scatter(x=X, y=np.r_[y0, path], mode="lines+markers", line=dict(color=L2, width=2.2, dash="dash"), marker=dict(size=6), name="Stated quantile path", hovertemplate="%{y:.4g}")
    if actual is not None and np.isfinite(actual).any():
        f.add_scatter(x=fx, y=actual, mode="markers", marker=dict(size=9, color=L2, line=dict(color="white", width=1)), name="Actual", hovertemplate="%{y:.4g}")
    f.add_vline(x=x0, line=dict(color="#8a7a5c", width=1, dash="dash"))
    f.update_yaxes(title_text=ytitle)
    return finish(f, 390, True)


def turning(units, down, up, title=""):
    y = [str(u) for u in units]
    none = 1 - np.asarray(down) - np.asarray(up)
    f = go.Figure()
    f.add_bar(y=y, x=-100 * np.asarray(down), orientation="h", name="Downturn", marker=dict(color="#ec4647"), customdata=100 * np.asarray(down), hovertemplate="Downturn %{customdata:.0f}%<extra></extra>")
    f.add_bar(y=y, x=100 * np.asarray(up), orientation="h", name="Upturn", marker=dict(color="#257de0"), hovertemplate="Upturn %{x:.0f}%<extra></extra>")
    f.add_scatter(y=y, x=100 * none, mode="markers", name="Neither", marker=dict(color=INK, size=9, symbol="diamond"), hovertemplate="Neither %{x:.0f}%<extra></extra>")
    f.update_layout(barmode="relative", bargap=.4)
    f.update_xaxes(title_text="Posterior probability, %", tickvals=[-100, -50, 0, 50, 100], ticktext=["100", "50", "0", "50", "100"], range=[-104, 104])
    f.update_yaxes(autorange="reversed", type="category")
    return finish(f, 120 + 26 * len(y), True, False)


def histdec(x, parts, names, total=None):
    f = go.Figure()
    for j, (p, n) in enumerate(zip(parts, names)):
        f.add_bar(x=x, y=p, name=n, marker=dict(color=CAT[j % 8], line=dict(width=0)), hovertemplate="%{y:.3g}")
    f.add_scatter(x=x, y=total if total is not None else np.sum(parts, 0), mode="lines", line=dict(color=INK, width=2), name="Series less baseline", hovertemplate="%{y:.3g}")
    f.update_layout(barmode="relative", bargap=.05)
    return finish(f, 420, True)


def chain(D, names):
    f = panels(np.arange(1, len(D) + 1), [D[:, j] for j in range(D.shape[1])], names, xtitle="Kept draw", zero=False, nc=2, h=190)
    f.update_traces(line_width=1)
    return f


def qcoef(taus, b, se, names, z, ols=None):
    """Coefficients across quantiles."""
    L, B, _ = main()
    nc = min(3, len(names))
    nr = int(np.ceil(len(names) / nc))
    f = grid(nr, nc, names)
    for j in range(len(names)):
        ro, co = j // nc + 1, j % nc + 1
        band(f, taus, b[j] - z * se[j], b[j] + z * se[j], B, "Band", ro, co)
        f.add_scatter(x=taus, y=b[j], mode="lines+markers", line=dict(color=L, width=2.2), marker=dict(size=7), showlegend=False,
                      customdata=fmtband(b[j] - z * se[j], b[j] + z * se[j]), hovertemplate="%{y:.4g}%{customdata}<extra></extra>", row=ro, col=co)
        f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=ro, col=co)
    f.update_xaxes(title_text="Quantile", row=nr)
    f.update_yaxes(title_text="Coefficient", col=1)
    return finish(f, 80 + (230 if nr > 1 else 290) * nr)


def series(P, v, units, xt):
    """One variable, all units, with the mean over units."""
    d = P.df[P.df._id.isin(units)]
    f = go.Figure()
    few = len(units) <= 8
    for j, i in enumerate(units):
        a = d[d._id == i]
        f.add_scatter(x=xt(a._t), y=a[v], mode="lines", name=P.unit(i), line=dict(color=CAT[j] if few else "rgba(199,130,20,.30)", width=1.8 if few else 1.1), showlegend=few, hovertemplate="%{y:.4g}")
    if not few:
        m = d.groupby("_t")[v].mean()
        f.add_scatter(x=xt(m.index), y=m, mode="lines", name="Mean over units", line=dict(color=INK, width=2.6), hovertemplate="%{y:.4g}")
    f.update_yaxes(title_text=v)
    return finish(f, 400, True, few)


def unitcircle(z):
    """Roots of the companion matrix in the complex plane."""
    L, B, L2 = main()
    a = np.linspace(0, 2 * np.pi, 200)
    f = go.Figure()
    f.add_scatter(x=np.cos(a), y=np.sin(a), mode="lines", line=dict(color="#8a7a5c", width=1.5), hoverinfo="skip", showlegend=False)
    f.add_scatter(x=z.real, y=z.imag, mode="markers", marker=dict(size=11, color=[L if abs(v) < 1 else "#c0392b" for v in z], line=dict(color="white", width=1.5)), showlegend=False,
                  customdata=abs(z), hovertemplate="modulus %{customdata:.3f}<extra></extra>")
    m = max(1.1, 1.08 * abs(z).max())
    f.update_xaxes(range=[-m, m], title_text="Real part", constrain="domain")
    f.update_yaxes(range=[-m, m], title_text="Imaginary part", scaleanchor="x", scaleratio=1)
    return finish(f, 460, unified=False)


def hists(X, names, xtitle="", nc=3):
    """Small histograms with a normal curve of the same mean and variance."""
    L, B, L2 = main()
    nc = min(nc, len(names))
    nr = int(np.ceil(len(names) / nc))
    f = grid(nr, nc, list(names))
    for j, x in enumerate(X):
        x = np.asarray(x)
        x = x[np.isfinite(x)]
        ro, co = j // nc + 1, j % nc + 1
        n, b = np.histogram(x, min(40, max(10, int(np.sqrt(len(x))))), density=True)
        f.add_bar(x=(b[1:] + b[:-1]) / 2, y=n, width=(b[1] - b[0]) * .94, marker_color=L, opacity=.75, name="Data", showlegend=j == 0, hovertemplate="%{y:.3g}", row=ro, col=co)
        g = np.linspace(b[0], b[-1], 120)
        s = x.std()
        f.add_scatter(x=g, y=np.exp(-.5 * ((g - x.mean()) / s) ** 2) / (s * np.sqrt(2 * np.pi)), mode="lines", line=dict(color=L2, width=2), name="Normal", showlegend=j == 0, hoverinfo="skip", row=ro, col=co)
    f.update_yaxes(title_text="Density", col=1)
    f.update_xaxes(title_text=xtitle, row=nr)
    return finish(f, 100 + 250 * nr, True, unified=False)


def network(A, names, directed=False, height=430):
    """Variables on a circle. A: response x predictor (directed) or symmetric; zero or missing: no edge. Colour gives the sign, width the size."""
    K = len(names)
    a = np.pi / 2 - 2 * np.pi * np.arange(K) / K
    X = np.column_stack([np.cos(a), np.sin(a)])
    A = np.nan_to_num(np.asarray(A, float))
    m = np.abs(A).max() or 1.
    f = go.Figure()
    seen = set()
    r0 = .15
    for i in range(K):
        for j in range(K if directed else i):
            w = A[i, j]
            if not w:
                continue
            col = CAT[0] if w > 0 else CAT[1]
            wd = 1.2 + 6 * abs(w) / m
            if i == j:
                t = np.linspace(-.8 * np.pi, .8 * np.pi, 40)
                c = X[i] * 1.24
                e = X[i]
                n = np.array([-e[1], e[0]])
                P_ = c + .13 * (np.cos(t)[:, None] * e + np.sin(t)[:, None] * n)
            else:
                p, q = X[j], X[i]
                d = (q - p) / np.linalg.norm(q - p)
                n = np.array([-d[1], d[0]])
                mid = (p + q) / 2 + (.13 * n if directed else 0)
                t = np.linspace(0, 1, 40)[:, None]
                P_ = (1 - t) ** 2 * p + 2 * t * (1 - t) * mid + t ** 2 * q
                P_ = P_[(np.linalg.norm(P_ - p, axis=1) > r0) & (np.linalg.norm(P_ - q, axis=1) > r0 + (.03 if directed else 0))]
            lab = "Positive" if w > 0 else "Negative"
            h = f"{names[j]} → {names[i]}: {w:.3f}" if directed else f"{names[j]} and {names[i]}: {w:.3f}"
            f.add_scatter(x=P_[:, 0], y=P_[:, 1], mode="lines", line=dict(color=rgba(col, .85), width=wd, dash=None if w > 0 else "dash"), name=lab, legendgroup=lab, showlegend=lab not in seen, hovertemplate=h + "<extra></extra>")
            seen.add(lab)
            if directed:
                f.add_annotation(x=P_[-1, 0], y=P_[-1, 1], ax=P_[-4, 0], ay=P_[-4, 1], xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=max(.6, 2.2 / wd), arrowwidth=wd, arrowcolor=col, text="")
            k = P_[len(P_) * (3 if directed else 1) // (5 if directed else 2)] if i != j else P_[len(P_) // 2] * 1.07
            f.add_annotation(x=k[0], y=k[1], text=f"{w:.2f}", showarrow=False, bgcolor="rgba(255,255,255,.88)", borderpad=1)
    f.add_scatter(x=X[:, 0], y=X[:, 1], mode="markers+text", marker=dict(size=52, color="#fff3d1", line=dict(color="#c98a00", width=2)), text=[n if len(n) < 10 else n[:8] + "…" for n in names], textfont=dict(size=S["size"] - 1, color=INK), hovertext=list(names), hoverinfo="text", showlegend=False)
    finish(f, height, len(seen) > 1, unified=False)
    f.update_xaxes(visible=False, range=[-1.75, 1.75])
    f.update_yaxes(visible=False, range=[-1.5, 1.5], scaleanchor="x")
    f.update_layout(margin=dict(l=10, r=10, b=10))
    return f
