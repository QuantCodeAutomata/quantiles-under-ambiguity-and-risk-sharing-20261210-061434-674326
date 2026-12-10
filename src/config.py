"""All experiment parameters (module-level constants)."""

# ---------------------------------------------------------------- common
CELLS_M = 20  # number of cells / atoms m of the state space, Sec. 7.1 Example 3
N_MEASURES_PER_AGENT = 3  # N_i, number of probability measures per ambiguity set, Sec. 7.1
BIG_M = 1000.0  # big-M constant M_j of the MILP (C.1), Appendix C.1
SEED = 42  # random seed for density vectors, Appendix C.1 "Details related to Example 3"
NEGLIGIBLE_PROB = 1e-12  # cell probability treated as zero when pre-assigning null states in the discrete MILP; not specified in the paper
DISCRETE_SOLVER = "cbc"  # MILP solver of the discrete feasibility problems: 'cbc' (Appendix C.1) or 'highs'; the paper uses CBC
MILP_FEASIBILITY_TOL = 1e-6  # constraint violation tolerated when re-evaluating MILP allocations (CBC primal tolerance); not specified in the paper
ATOL = 1e-9  # numerical tolerance for comparisons of probabilities; not specified in the paper

# ------------------------------------------- exp 1: atomless MILP (Table 1)
EXP1_CONFIGS_N2 = [(0.05, 0.1), (0.1, 0.1), (0.3, 0.1)]  # VaR levels, n = 2, Table 1
EXP1_CONFIGS_N5 = [
    (0.1, 0.1, 0.05, 0.05, 0.05),
    (0.05, 0.05, 0.025, 0.025, 0.025),
]  # VaR levels, n = 5, Table 1
EXP1_N_SIMULATIONS = 100  # repetitions for Table C.1, Table C.1 notes

# ---------------------------------- exp 2: monotone likelihood ratio (Fig. C.4)
EXP2_CONFIGS = [(0.1, 0.1, 0.05), (0.05, 0.05, 0.025)]  # VaR levels, n = 3, Example C.1

# ------------------------------- exp 3 / exp 4: KL ambiguity (Tables 2, C.4)
KL_EPS = 0.02  # KL radius of the phi-divergence columns, Sec. 7.2
HOMOGENEOUS_ALPHA = 0.1  # common VaR / ES level in Figures 1 and C.7, Sec. 7.2
HOMOGENEOUS_EPS_GRID = [0.0, 0.01, 0.02, 0.05]  # radii in Figures 1 and C.7, Sec. 7.2
HOMOGENEOUS_N_RANGE = list(range(2, 10))  # number of agents n = 2..9, Sec. 7.2
BETA_BRACKET_LOW = 1e-300  # lower bracket for the root of h(beta); numerical choice

# ------------------------------- exp 5: KL / Wasserstein / moment (Figure 2)
EXP5_DIM = 5  # dimension d of the state x ~ N(0, I_5), Sec. 7.3
EXP5_N_PIECES = 6  # number of affine pieces of the loss, Sec. 7.3
EXP5_ALPHA = 0.1  # VaR / ES level, Sec. 7.3
EXP5_SAMPLE_SIZES = [50, 100, 500, 1000]  # N, Sec. 7.3
EXP5_EPS_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # radii of Figure 2, Sec. 7.3
EXP5_EPS_GRID_ES = [0.0, 0.1]  # radii listed for Figure C.8, Appendix C.4
EXP5_SEED = 0  # seed of coefficients and samples; not specified in the paper
EXP5_SENSITIVITY_SEEDS = list(range(1, 21))  # seeds of independent loss-function/sample draws for the sensitivity table; not specified in the paper

# ------------------------------------- exp 6: discrete states (Tables C.2-C.3)
EXP6_CONFIGS = [(0.1, 0.1), (0.3, 0.1), (0.1, 0.1, 0.05, 0.05, 0.05)]  # Table C.2
EXP6_N_SIMULATIONS = 100  # repetitions for Table C.3, Table C.3 notes

# ------------------------------------------- exp 7: S&P 500 (Tables 3-4)
SP_TICKER = "SPY"  # S&P 500 ETF; index symbol I:SPX is not entitled; Sec. 8 uses the index
SP_START = "2014-01-01"  # sample start, Sec. 8
SP_END = "2023-12-31"  # sample end, Sec. 8
SP_GRID_POINTS = 700  # equally spaced grid points, Sec. 8
SP_GRID_LOW = -0.15  # grid lower end of log-loss L, Sec. 8
SP_GRID_HIGH = 0.15  # grid upper end of log-loss L, Sec. 8
SP_SOLVER = "highs"  # MILP solver of the 700-state feasibility problems (HiGHS via PuLP; CBC is used elsewhere)
SP_N_AGENTS = 4  # number of agents, Sec. 8
SP_TABLE3_CONFIGS = [(0.01,) * 4, (0.05,) * 4, (0.1,) * 4]  # Table 3
SP_TABLE4_CONFIGS = [
    (0.01, 0.01, 0.05, 0.05),
    (0.05, 0.05, 0.1, 0.1),
    (0.05, 0.05, 0.05, 0.05),
]  # Table 4
SP_TABLE4_EPS = [0.0, 0.01, 0.02]  # KL radii, Table 4
SP_RANDOMIZATION_WIDTH = 1e-4  # half-width of uniform jitter making losses atomless; not specified
SP_AGENT_WINDOWS_YEARS = [5, 2, 1]  # window lengths of agents 1-3, Sec. 8
SP_SEED = 42  # seed of the randomisation; not specified in the paper
