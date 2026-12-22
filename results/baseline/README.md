# Early exposure and later levels

[Table S28 inputs](common_contrasts.csv) · [Model comparisons](common_model_comparison.csv) · [Interactive comparison](https://bilgekobas.github.io/SL2201_PMV05/#baseline) · [Code](../../analysis/baseline.py)

These exploratory comparisons condition on signals already measured during exposure. An early value can include a response to the configuration. The full-session estimates address the total observed difference.

## Matched windows

Use inclusive minute indices 2–9 and 2–19, with at least three eligible readings in the shorter window. Each outcome uses the same sessions and later median from minutes 20–178 across windows (84 wrist, 83 EDA and 84 HR sessions from 11 people). The centred mean stops at the early cut and restarts at minute 20 for the common later outcome. At the outer edges, the summary selects smoothed minutes 2 through 178, so a centred value can include neighbouring minutes 0, 1 or 179. No early value uses a later outcome minute.

The three specifications use later medians, later medians with one common slope for the early median, or later minus early medians. Log EDA enters both sides of the calculation. EDA contrasts are exponentiated. The change model compares later-to-early ratios. Period compares afternoon with morning, sex compares men with women, and the interaction compares the period effect in men with that in women.

The REML fits include configuration, sex and period with all interactions, categorical visit order and intercepts for person and nested visit. Contrasts weight factor levels equally. CIs are pointwise with 10 df for period and 9 for sex and the interaction. Holm adjustment covers three signals for each effect, window, specification and pairing rule. Window selection and alternative models remain exploratory.

## Alternative analyses

- [Immediate follow-up](contrasts.csv) starts at cut and ends at end, inclusive. The early median runs from start to cut minus one with at least min valid minutes. Complete pairs require both periods of a visit. Additional checks start at minute 0.
- [Continuous smoothing](continuous_contrasts.csv) permits a centred average to cross the early cut. [Unsmoothed values](raw_contrasts.csv) omit the moving average. Both retain gaps and use immediate follow-up.
- In the model_comparison files each set of five ML fits shares configuration and categorical visit order, the two intercepts, and the early covariate for the adjusted specification. M0 uses those terms alone. M1 adds period, M2 adds sex, M3 adds both and M4 adds both and their interaction. These simpler models omit all configuration interactions. A0–A4 and B0–B4 give differences from minimum AIC and BIC within each row. BIC uses the session count. Tests compare M4 with M3 on one df, with Holm correction across signals.
- [Prediction](prediction.csv) uses the adjusted immediate-follow-up models, with all sessions of one person held out. Fixed effects predict the held-out observations. RMSE is the square root of the average of participant mean squared errors, in °C, log µS or bpm. Compare models within an outcome and window. Changing the cut also changes the predicted interval.

Run python analysis/baseline.py from the repository root for immediate follow-up and prediction. Repeat separately with --common, --continuous and --raw for the other analyses. The full pipeline runs all four.
