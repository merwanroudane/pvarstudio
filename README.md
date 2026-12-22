[![PanelVAR Studio](docs/images/banner.png)](https://pvarstudio.streamlit.app/)

# PanelVAR Studio

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pvarstudio.streamlit.app/)

**Use the app online, with nothing to install: https://pvarstudio.streamlit.app/**

Panel VAR models in the browser: GMM, local projections, cointegration and SVAR, common shocks, Bayesian, multilevel and quantile models. Upload the data, choose the variables and the options, run the model, and export the tables and the figures.

Developed by **Dr Merwan Roudane** ([merwanroudane920@gmail.com](mailto:merwanroudane920@gmail.com), [github.com/merwanroudane](https://github.com/merwanroudane)).
The app started from his Stata packages `xtpsvarcsd`, `xtpqvar` and `xtpvarcoint`, and also covers the panel VAR models of the other Stata and R libraries. Everything is computed in Python: neither Stata nor R is needed.

## A look at the app

| Start | Load the data |
|---|---|
| ![Home page](docs/images/home.png) | ![Data page with the simulated example](docs/images/data.png) |
| **GMM: impulse responses** | **Local projections** |
| ![Impulse responses of a panel VAR estimated by GMM](docs/images/gmm.png) | ![Response by local projections with its table](docs/images/projections.png) |
| **Quantile VAR** | **Multilevel VAR** |
| ![Quantile impulse responses](docs/images/quantile.png) | ![Network of the effects over time](docs/images/multilevel.png) |

Every page ends with the export panel:

![Export panel](docs/images/export.png)

The pictures use the simulated example that comes with the app.

## Use it in four steps

1. **Load.** Open the page "Data" and upload a file, or load the simulated example. Check the unit and the time variable.
2. **Prepare.** Create logs, differences or growth rates if you need them, and choose the units and the periods.
3. **Run.** Open a model in the menu, choose the variables and the options, and press the run button. The tabs hold the coefficients, impulse responses, variance decompositions, tests and forecasts.
4. **Export.** Save the tables and the figures at the end of the page.

## Run it on your computer

Python 3.11 or later.

```
git clone https://github.com/merwanroudane/pvarstudio.git
cd pvarstudio
pip install -r requirements.txt
streamlit run app.py --server.address localhost
```

The app opens at http://localhost:8501. With `--server.address localhost` only your own computer can open it; leave it out to share the app on your network.

The first run of a Bayesian or bootstrap model compiles it, which can take a minute or more. Later runs are fast.

## Deploy your own copy on Streamlit Community Cloud

The public app runs at https://pvarstudio.streamlit.app/. To run your own copy, fork this repository first.

1. Sign in at https://share.streamlit.io with GitHub and choose **Create app**.
2. Choose your fork, branch `main`, main file `app.py`.
3. Press **Deploy**. `requirements.txt` installs the Python packages, and `packages.txt` installs the browser and the fonts for the image export.

Uploaded data stay in the memory of the session. Only SPSS and R files pass through a temporary file, which is deleted after reading. Long Bayesian runs are faster on your own computer than on the free cloud.

## Data

One row for each unit and period. Formats: xlsx, xls, xlsm, xlsb, ods, csv, txt, tsv, dta, sav, parquet, json, rds, rdata.
`sample_data/demo_panel.csv` is a simulated example (12 fictitious countries, 100 quarters).

## Models

| Page | Stata command or R package with the same method |
|---|---|
| GMM: lags, instruments | `xtvarsoc`, `pvarsoc` |
| GMM and fixed effects | `xtvar`, `pvar`, `xtvar2`; R `panelvar` |
| Local projections | `xtlp`, `locproj`; R `lpirfs` |
| Lags, breaks, factors | `xtpvarcoint speci` |
| Cointegration rank | `xtpvarcoint pcoint`, `coint`; R `pvars` |
| Panel VAR, VECM, SVAR | `xtpvarcoint pvar`, `pvec`, `pid`, `sboot`; R `pvars` |
| Cross-sectional dependence | `xtpsvarcsd csd` |
| Lag length | `xtpsvarcsd lagsel` |
| Common factors | `xtpsvarcsd factors` |
| Fully modified VAR | `xtpsvarcsd fmvar` |
| Mean group and FE | `xtpsvarcsd pool` |
| Common and own shocks | `xtpsvarcsd svar` |
| Proxy and recursive SVAR | `xtpsvarcsd proxy` |
| Granger causality | `xtpsvarcsd causality` |
| Forecasting panel VAR | R `bpvars` |
| Hierarchical VAR | `xtpsvarcsd hbayes` |
| Restriction search | `xtpsvarcsd s4` |
| Multicountry index VAR | `xtpsvarcsd index` |
| Time-varying VAR | `xtpsvarcsd tvp` |
| Multilevel VAR | R `mlVAR` |
| Random-intercept VAR | R `psychonetrics` (`panelvar`) |
| Quantile VAR: lags | `xtpqvar lagselect` |
| Quantile VAR | `xtpqvar estimate`, `irf`, `fevd`, `forecast`, `test`, `heterog` |

Time-series models and the global VAR (GVAR) are outside the scope of the app.

The page "Methods and references" lists the papers to cite.

## Export

Excel, Word, LaTeX, a web page with interactive figures, and figure files (PNG, TIFF, PDF, SVG) with the width in centimetres, the resolution, the font and the text size of your choice. Figure files need Google Chrome, Chromium or Microsoft Edge on the computer that runs the app.

## Methods worth knowing

- Tests for cross-sectional dependence and common factors accept unbalanced panels.
- Hierarchical VAR with factors: a weakly informative prior on the residual covariance is the default. A diffuse prior is also available.
- Panel index VAR: a predetermined variable that differs between units enters as its mean over units, with a warning.
- Quantile scores: the residuals of the fitted points count as non-positive. Small numerical differences from other programs are possible in the score tests, the homogeneity tests and the co-exceedance responses.
- Joint Wald tests with more restrictions than the units can support are shown as not available.
- Panel rank tests with breaks use the distributions that belong to the breaks. Combinations without known distributions are refused with an explanation.

## Tests

`tests/ref` holds output from Stata and R. `python tests/test_core.py`, `test_bayes.py`, `test_tvp.py`, `test_qvar.py`, `test_pvar.py`, `test_coint.py`, `test_hpvar.py`, `test_lp.py` and `test_mlvar.py` compare the app with it. `test_methods.py` checks the points listed above.
`python tests/test_app.py` runs every page with several sets of options. `python tests/test_browser.py OUTDIR example qvar` drives the running app on port 8601.
`python tests/screenshots.py` takes the pictures of this page.

The file `tests/ref/c_pcap.csv` comes from the R package `pvars` (MIT licence); the other test data are simulated.
