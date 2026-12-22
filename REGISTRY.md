# Panel VAR coverage: R and Stata libraries

"Reference" is the program whose output the Python code is compared with.

| Group | Libraries | Covered | Reference and test |
|---|---|---|---|
| Common shocks, Bayesian, quantile | Stata `xtpsvarcsd`, `xtpqvar` (Merwan Roudane) | all commands | both packages; `test_core`, `test_bayes`, `test_tvp`, `test_qvar` |
| GMM and LSDV | Stata `xtvar`, `pvar`, `xtvar2`; R `panelvar` | difference, forward-orthogonal and system GMM, one-step, two-step, iterated, LSDV, Hahn-Kuersteiner, selection criteria, bootstrap | `xtvar`, `pvar`, `panelvar`; `test_pvar` |
| Cointegration and panel SVAR | Stata `xtpvarcoint`; R `pvars` | rank tests, pooled VECM, mean-group VAR, identification, panel bootstraps | `pvars`; `test_coint` |
| Bayesian forecasting | R `bpvars` | four priors, conditional and bounded forecasts, out-of-sample evaluation | `bpvars`, exact conditional moments, rejection sampling; `test_hpvar` |
| Local projections | Stata `xtlp`, `locproj`; R `lpirfs` | linear, IV, GMM, jackknife, states, signs, interactions | `xtlp`, `xtreg`, `xtivreg`, `xtabond`, `reghdfe`, `ivreg2`, `lpirfs`; `test_lp` |
| Multilevel | R `mlVAR`; `psychonetrics` (`panelvar`) | random coefficients, three networks; random-intercept VAR | `mlVAR`, `lavaan`, exact normal density; `test_mlvar` |

Left out: `BGVAR` and other global VAR programs (decision of Merwan Roudane), every model for a single time series, the Mplus engine of `mlVAR` (needs a commercial program), and latent-variable versions of `psychonetrics` (measurement models, not a VAR of observed variables).
