# Quantiles Under Ambiguity and Risk Sharing — replication

Paper: *Quantiles Under Ambiguity and Risk Sharing* (Liu, Mao, Wang; arXiv:2412.19546).

The repository computes optimal risk sharing among agents who evaluate risk with worst-case quantiles
(or Choquet Expected Shortfall) over ambiguity sets, and reproduces the paper's numerical results:

| Experiment | Content | Paper reference |
|---|---|---|
| `exp1` | big-M MILP risk sharing, finite ambiguity sets, atomless setting | Sec. 7.1, Example 3, Table 1, Table C.1, Fig. C.2-C.3 |
| `exp2` | tail-event structure under monotone likelihood ratio | Example C.1, Prop. B.1, Fig. C.4 |
| `exp3` | KL-ambiguity worst-case quantiles, closed-form inf-convolution | Sec. 7.2, Prop. 15, Table 2, Fig. 1 |
| `exp4` | Choquet ES under KL ambiguity | Prop. 16, Table C.4, Fig. C.7 |
| `exp5` | worst-case VaR / Choquet ES under KL, Wasserstein, moment sets | Sec. 7.3, Prop. 17, Fig. 2, Fig. C.8 |
| `exp6` | discrete-state risk sharing (threshold enumeration + binary feasibility) | Appendix C.2, Tables C.2-C.3, Fig. C.5-C.6 |
| `exp7` | S&P 500 losses shared among four agents | Sec. 8, Tables 3-4, Fig. C.13 |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY (only exp7 and the market_data tests need them)
```

## Usage (from the repository root)

```bash
python -m pytest -m "not market_data"   # unit tests (synthetic inputs)
python -m pytest                         # also the market-data tests (need API keys)
python -m exp.exp1 --full                # Table 1 and Table C.1 (100 replications)
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
python -m exp.exp6                       # Table C.2 and Table C.3 (100 replications)
python -m exp.exp7                       # downloads SPY daily bars via data/data_loader.py
./reproduce.sh                           # tests and all experiments
```

Tables and static figures are written to `results/`; findings, paper comparison, deviations and
unreproduced items are in `results/RESULTS.md`. Approximate run times: exp1 40 s, exp6 65 s, exp5 100 s,
the others a few seconds each; no experiment needs a reduced configuration.

## Layout

- `src/` library modules (`config.py` holds all parameters; `quantiles.py` worst-case VaR;
  `milp_sharing.py` MILP (C.1) and discrete problem (C.2); `kl_sharing.py` Props. 15-16;
  `ambiguity_var.py` Sec. 7.3; `sp500_sharing.py` Sec. 8 data preparation; `reporting.py` output helpers)
- `exp/` experiment scripts, `tests/` pytest tests, `results/` aggregate tables and static plots
- `data/data_loader.py` market-data loader (QuantX Dataloader), `data/generate_synthetic.py` synthetic inputs
