# Results: Quantiles Under Ambiguity and Risk Sharing

Paper: *Quantiles Under Ambiguity and Risk Sharing*, Liu, Mao, Wang (arXiv:2412.19546).

All numbers below come from the files saved in this directory by the final run of `python -m exp.exp1 --full`,
`exp2` ... `exp7` (full paper configuration, 100 replications for Tables C.1/C.3; no reduction was necessary).
Verdict rule: *reproduced* = within 10% of the paper's value (same sign, qualitative result holds);
*partially reproduced* = 10-50% difference; *not reproduced* = more than 50% difference or opposite sign.

## Experiment 1 — MILP optimal risk sharing, finite ambiguity sets, atomless setting (Sec. 7.1, Example 3, Table 1, Table C.1)
Files: `table1_exp1.csv`, `tableC1_exp1.csv`, `figC2_C3_alloc_*.png`.
Density vectors: `np.random.RandomState(42).dirichlet(ones(20), size=15)` reshaped to (agent, measure, cell), scaled by m=20;
this order reproduces the paper's Table 1 exactly. DP loss on cell j (ordered by loss) is m/(m-j+1).

| n | alphas | model | initial (paper -> ours) | post (paper -> ours) | reduction (paper -> ours) | verdict |
|---|---|---|---|---|---|---|
| 2 | (0.05,0.1) | DU | 0.95 -> 0.9500 | 0.85 -> 0.8500 | 11% -> 10.5% | reproduced |
| 2 | (0.05,0.1) | DP | 10.00 -> 10.00 | 5.00 -> 5.00 | 50% -> 50.0% | reproduced |
| 2 | (0.1,0.1) | DU | 0.95 -> 0.9500 | 0.80 -> 0.8000 | 16% -> 15.8% | reproduced |
| 2 | (0.1,0.1) | DP | 10.00 -> 10.00 | 4.00 -> 4.00 | 60% -> 60.0% | reproduced |
| 2 | (0.3,0.1) | DU | 0.85 -> 0.8500 | 0.70 -> 0.7000 | 18% -> 17.6% | reproduced |
| 2 | (0.3,0.1) | DP | 6.67 -> 6.667 | 2.86 -> 2.857 | 57% -> 57.1% | reproduced |
| 5 | (0.1,0.1,0.05,0.05,0.05) | DU | 0.98 -> 0.9800 | 0.40 -> 0.4000 | 59% -> 59.2% | reproduced |
| 5 | (0.1,0.1,0.05,0.05,0.05) | DP | 16.00 -> 16.00 | 1.54 -> 1.538 | 90% -> 90.4% | reproduced |
| 5 | (0.05,0.05,0.025,0.025,0.025) | DU | 0.98 -> 0.9800 | 0.75 -> 0.7500 | 23% -> 23.5% | reproduced |
| 5 | (0.05,0.05,0.025,0.025,0.025) | DP | 16.00 -> 16.00 | 3.33 -> 3.333 | 79% -> 79.2% | reproduced |

Qualitative findings: the reduction is larger for DP than for DU in every row, and larger for n=5 than n=2: holds (reproduced).
Table C.1 (100 replications, mean [std] of ours): n=2 (0.05,0.1) DU initial 0.974 [0.021], post 0.889 [0.058], reduction 8.8% [0.053]
(paper 0.97 [0.021], 0.89 [0.058], 9% [0.052]: reproduced); n=5 (0.1,0.1,0.05,0.05,0.05) DP initial 15.64 [2.23], post 1.59 [0.19],
reduction 89.6% [0.019] (paper 15.64 [2.23], 1.59 [0.19], 90% [0.019]: reproduced). The remaining rows of Table C.1 are in
`tableC1_exp1.csv`; the paper's text of those rows was not compared.
Allocations: the MILP allocation attains the optimum (sum of X_i* equals X, total risk equals x*), checked in the run; allocation pictures are in `figC2_C3_alloc_*.png`.

## Experiment 2 — Optimal allocation under monotone likelihood ratio (Example C.1, Prop. B.1, Fig. C.4)
Files: `figC4_exp2.csv`, `figC4_alloc_*.png`.

| alphas | x* DU (paper -> ours) | A_1* (paper -> ours) | verdict |
|---|---|---|---|
| (0.1,0.1,0.05) | 0.40 -> 0.40 | [0.58,1.00] -> [0.5731,1.0000] | reproduced (tail event, x*); boundary 0.573 vs 0.58 read from a plot: reproduced |
| (0.05,0.05,0.025) | 0.65 -> 0.65 | [0.70,1.00] -> [0.6872,1.0000] | reproduced |

A_1* is an upper tail interval in both configurations, and the same composition holds for DU and DP (x* for DP: 1.5385 and 2.5000).
Agents 2-3 receive fractional intervals as in the paper's figure; the exact split points depend on the independent U used for within-cell splits (not specified).

## Experiment 3 — KL-ambiguity worst-case quantiles, closed-form inf-convolution (Sec. 7.2, Prop. 15, Table 2, Fig. 1)
Files: `table2_exp3.csv`, `fig1_exp3.csv`, `fig1_exp3.png`.
All 20 cells of Table 2 (initial / post / reduction, SAA and eps=0.02, DU and DP) agree with the paper to the printed 4 decimals
(e.g. n=2 (0.05,0.1) DU eps=0.02: 0.9750 / 0.9500 / 2.56%; n=5 (0.1,0.1,0.05,0.05,0.05) DP SAA: 8.6667 / 2.5000 / 71.15%): reproduced.
Qualitative claims (risk sharing reduces risk in all cases; reduction larger for DP than DU; KL reductions smaller than SAA reductions in every row): hold.
Figure 1 (DU, alpha=0.1): SAA initial 0.90, post 1-0.1n (0.80 at n=2 to 0.10 at n=9), reduction 11% -> 89%; eps=0.02 initial 0.95, post 0.90 (n=2) to 0.55 (n=9),
reduction 5.3% -> 42.1%; eps=0.05 initial 1.00, post 0.95 -> 0.75, reduction 5% -> 25%: reproduced. For eps=0.01 the initial risk is 0.95 (beta=0.063), consistent with the paper's reduction table.

## Experiment 4 — Choquet ES risk sharing under KL ambiguity (Prop. 16, Table C.4, Fig. C.7)
Files: `tableC4_exp4.csv`, `figC7_exp4.csv`, `figC7_exp4.png`.
All 20 cells of Table C.4 agree with the paper to the printed 4 decimals (e.g. n=2 (0.3,0.1) DP eps=0.02: 15.6240 / 11.3361 / 27.4%; n=5 DP SAA 18.0000 / 15.0000 / 16.7%): reproduced.
Figure C.7: reduction is 0 for all n=2..9 and eps in {0,0.01,0.02,0.05}; common ES = 0.9750, 0.9918, 0.9996, 1.0000: reproduced.

## Experiment 5 — Worst-case VaR and Choquet ES under KL, Wasserstein and moment sets (Sec. 7.3, Prop. 17, Fig. 2, Fig. C.8)
Files: `fig2_exp5.csv/png`, `figC8_exp5.csv/png`, `fig2_exp5_sensitivity.csv`.
The loss coefficients are drawn as standard normal and the paper gives neither their distribution nor a seed, so only the qualitative pattern is comparable.
Main run (seed 0, alpha=0.1, p=2):

| N | empirical VaR (paper) | moment (paper) | KL plateau (paper) | Wasserstein at eps=1 (paper) |
|---|---|---|---|---|
| 50 | 6.27 (4.1) | 10.10 (7.4) | 8.72 (7.3) | 19.42 (14.6) |
| 100 | 6.38 (4.1) | 10.45 (7.4) | 9.67 (8.3) | 19.10 (14.6) |
| 500 | 5.80 (4.5) | 9.66 (7.0) | 10.63 (7.3-8.3) | 18.54 (13.9) |
| 1000 | 5.62 (4.5) | 9.43 (7.0) | 11.20 (7.3-8.3) | 18.36 (13.9) |

Qualitative results (reproduced): at eps=0 KL, Wasserstein and empirical coincide; Wasserstein grows linearly in eps; KL is nondecreasing and levels off at the
sample maximum (e.g. 8.72 for N=50); the moment value does not depend on eps. The paper's remark that the moment value exceeds the others at small eps holds only partly: at eps=0.2 the moment value exceeds KL for N=50 and N=100 but not for N=500 and N=1000 (9.66 vs 10.41, 9.43 vs 9.89), and exceeds Wasserstein for N=100, 500 and 1000 but not for N=50 (10.10 vs 10.26): partially reproduced.
Numbers: not reproduced for the single seed-0 draw (differences of 30-55% in the level), because the paper's random loss function is unknown. Over 20 independent draws
(`fig2_exp5_sensitivity.csv`) the means are: empirical 5.04-5.22 (std 0.8-0.9), moment 7.8-8.0 (std 1.1-1.6), Wasserstein at eps=1 15.4-15.6 (std 2.3-2.8), KL plateau 7.5-10.3.
The paper's values (4.1-4.5, 7.0-7.4, 13.9-14.6, 7.3-8.3) lie within about one standard deviation of these means, so the level difference is a draw-to-draw
difference of the unspecified random loss, not an implementation difference. Verdict for the levels: partially reproduced.
Figure C.8 (Choquet ES): at eps=0 KL, Wasserstein and empirical values coincide, KL and Wasserstein values are nondecreasing in eps, and the moment-based value is constant (reproduced qualitatively).
The paper's N=50 values (empirical 6.2, KL 6.6, W 6.5, moment 12.7) are for a different random loss; ours are 8.03, 8.03, 8.03 and 18.06 (not reproduced numerically, same reason as above).
Paper statement "Wasserstein ES exceeds the moment-based value for eps >= 0.4": in our N=50 draw the Wasserstein ES (17.55) is still below the moment value (18.06) at eps=0.4 and exceeds it from eps=0.6 (22.15): partially reproduced.

## Experiment 6 — Discrete-state optimal risk sharing (Appendix C.2, Example C.2, Tables C.2-C.3, Figs. C.5-C.6)
Files: `tableC2_exp6.csv`, `tableC3_exp6.csv`, `figC5_C6_alloc_*.png`.
Table C.2 (the Example 3 draws, cell probabilities divided by m): all six rows (initial / post / reduction) agree with the paper:
n=2 (0.1,0.1) DU 0.95 / 0.80 / 15.79%, DP 10.00 / 4.00 / 60.00%; (0.3,0.1) DU 0.85 / 0.70 / 17.65%, DP 6.67 / 2.86 / 57.14%;
n=5 DU 0.98 / 0.65 / 33.67%, DP 16.00 / 2.50 / 84.38%: reproduced.
Table C.3 (100 replications, ours vs paper): n=2 (0.1,0.1) DU 0.958/0.886/7.6% vs 0.96/0.89/8%; DP 12.92/8.27/38.7% vs 12.9/8.3/39%;
(0.3,0.1) DU 0.877/0.653/25.7% vs 0.88/0.65/26%; DP 8.85/2.79/66.4% vs 8.9/2.8/67%; n=5 DU 0.975/0.729/25.3% vs 0.97/0.73/25%; DP 15.64/4.68/71.3% vs 15.6/4.7/71%: reproduced.
The discrete post-sharing risk is at least the atomless one in the n=5 DU case (0.65 vs 0.40), as the paper states.

## Experiment 7 — S&P 500 risk sharing among four agents (Sec. 8, Tables 3-4, Appendix C.5)
Files: `table3_exp7.csv`, `table4_exp7.csv`, `figC13_alloc_alpha0.05.png`.
Table 3 (initial / post / reduction):

| alphas | paper | ours | verdict |
|---|---|---|---|
| 0.01 x4 | 0.0573 / 0.0214 / 63% | 0.0573 / 0.0214 / 62.6% | reproduced |
| 0.05 x4 | 0.0275 / 0.0066 / 76% | 0.0271 / 0.0066 / 75.5% | reproduced |
| 0.10 x4 | 0.0182 / 0.0006 / 96% | 0.0181 / 0.0002 / 98.8% | initial and reduction reproduced; post-sharing risk not reproduced (0.0002 vs 0.0006); cause not identified: the paper's 700-point grid convention was ruled out (a cell-centre grid gives the same 0.0002 and 98.8%) |

Table 4 (Choquet quantile Q and Choquet ES; ours, paper in brackets; reduction):
(0.01,0.01,0.05,0.05) eps=0: Q 62.7% [62.45%], ES 26.4% [26.27%]; eps=0.01: Q 55.9% [56.69%], ES 36.2% [37.45%]; eps=0.02: Q 67.8% [68.27%], ES 33.4% [35.52%].
(0.05,0.05,0.1,0.1) eps=0: Q 82.3% [81.37%], ES 14.3% [14.36%]; eps=0.01: Q 65.3% [65.51%], ES 17.6% [17.89%]; eps=0.02: Q 61.7% [62.23%], ES 18.3% [18.70%].
(0.05,0.05,0.05,0.05): Q 67.1% [65.61%], 52.7% [53.39%], 46.8% [48.74%]; ES exactly 0% for all eps [0%].
Initial and post-sharing risk levels are within 7% of the paper in every row (e.g. 0.0244/0.0091 vs 0.0246/0.0092; the largest difference is ES initial 0.0812 vs 0.0869 at eps=0.02). All reductions are within 10% of the paper: reproduced.
Qualitative claims (Choquet ES reductions smaller than Choquet quantile reductions; zero ES reduction for identical agents; non-monotone effect of eps): hold.

## Deviations from the paper
- **Data source (Sec. 8):** the paper's series is the S&P 500 index (provider not specified); the index symbol is not available through the data provider, so SPY (dividend-adjusted daily closes from the QuantX Dataloader, `data_source` massive, 2516 bars from 2014-01-02 to 2023-12-29) is used. The last trading day of 2023 is 2023-12-29. No series came from another source.
- **Discretization (Sec. 8):** the paper does not specify the binning on the 700-point grid; observations are assigned to the cell around each grid point (cell edges at midpoints between neighbouring grid points, outliers to the boundary cells), fitted normal/t densities are integrated over the cells, t is fitted with free degrees of freedom, calendar windows start in 2014 (5-year: 2014-18, 2019-23; 2-year: 2014-15, ...; 1-year). The grid is placed on the log loss L; the states are ordered by X = 1 - exp(-L).
- **Randomization (Table 4):** the paper's "potential randomization" is realized as additive uniform noise of half-width 1e-4 on the log losses (seed 42); not specified in the paper.
- **MILP solver for Sec. 8:** the 700-state feasibility problems use HiGHS through PuLP; CBC through PuLP is used in all other experiments, as in the paper. The values are optimal for both.
- **Exp. 5 randomness:** the paper gives no distribution or seed for a_j, b_j; they are drawn N(0,1) and the sample is drawn once (seed 0). Sensitivity over 20 draws is in `fig2_exp5_sensitivity.csv`.
- **Exp. 5, Figure C.8:** the moment-set sup-probability capacity is not specified in the paper; the Choquet ES for the moment set is the integral (1/alpha) int_0^alpha [mu + sigma sqrt((1-t)/t)] dt, evaluated in closed form. The Wasserstein capacity follows the fractional-knapsack description of Appendix C.4 (integral over t by quadrature).
- **Within-cell splitting variable U (Exp. 1-2):** U is realized deterministically as the uniform position within the cell; this affects only the plotted intervals, not risk values.
- **DP realization:** X = sum_j (m/j) 1_{B_j} with cells ordered by increasing loss (cell j has loss m/(m-j+1)); the paper specifies only the distribution of X (same composition for DU and DP by Prop. 7).
- **Third-party dependency:** PuLP is pinned to 2.9.0 because later versions do not bundle CBC.

## Not reproduced
- Figure C.1 (the realized probability vectors): not reproduced as a separate figure. The vectors drawn with `RandomState(42)` reproduce the values of Table 1 exactly, but the figure itself is not drawn.
- Exact numbers of Figure 2 and Figure C.8: depend on the unspecified random loss function (see Experiment 5).
- Remaining rows of Table C.1 and C.3 beyond those compared above are saved but their paper values were not compared.
