"""Simulated quarterly panel for trying the app (no real country is described)."""
import os
import numpy as np
import pandas as pd
r = np.random.default_rng(2026)
N, T, B = 12, 100, 60
A = np.array([[.45, -.05, -.10], [.12, .55, .05], [.10, .15, .70]])
C = np.array([[1.0, 0, 0], [.25, .6, 0], [.10, .15, .35]])
f = r.normal(size=(T + B, 3))
oil = np.zeros(T + B)
for t in range(1, T + B):
    oil[t] = .6 * oil[t - 1] + r.normal()
rows, per = [], pd.period_range("2001Q1", periods=T, freq="Q")
for i in range(N):
    op = r.uniform(.2, .9)
    l = .25 + .55 * op
    Ai, mu, y = A + .12 * (r.uniform(size=(3, 3)) - .5), np.array([.6, 2.2, 3.]) + r.normal(size=3) * [.3, .5, .8], np.zeros(3)
    e = l * f + np.sqrt(1 - l * l) * r.normal(size=(T + B, 3))
    for t in range(T + B):
        s = C @ e[t]
        s[0] *= 1 + .35 * np.tanh(-y[0])         # wider lower tail in downturns
        y = Ai @ y + s + np.array([-.12, .18, .05]) * oil[t]
        if t >= B:
            rows.append([f"Country {i + 1:02d}", str(per[t - B]).replace("Q", "q"), *np.round(y + mu, 4), round(oil[t], 4),
                         round(.7 * e[t, 0] + .6 * r.normal(), 4), round(100 * op, 1)])
pd.DataFrame(rows, columns=["country", "quarter", "growth", "inflation", "rate", "oil", "growth_news", "openness"]).to_csv(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_panel.csv"), index=False)
