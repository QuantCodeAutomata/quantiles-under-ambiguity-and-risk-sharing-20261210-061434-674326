# Guide for coding agents

Implements the numerical experiments of *Quantiles Under Ambiguity and Risk Sharing* (Liu, Mao, Wang;
arXiv:2412.19546): risk sharing with worst-case quantiles and Choquet ES (Secs. 7-8, Appendix C).

## Layout
- `src/` flat library modules; `src/config.py` is the only place for parameters (module-level constants with source comments).
- `exp/exp1.py ... exp7.py` experiments; run as `python -m exp.<name>` from the repository root.
- `data/data_loader.py` (market data, QuantX Dataloader; cache in `data/cache/`, git-ignored) and
  `data/generate_synthetic.py` (synthetic inputs). No loaders/generators elsewhere.
- `tests/` all pytest tests; `results/` aggregate tables (.csv) and static plots (.png) plus `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt` (PuLP is pinned to 2.9.0, which bundles CBC).
- Tests: `python -m pytest -m "not market_data"` (market-data tests need API keys and are skipped without them).
- Experiments: `python -m exp.exp1 --full`, `exp2` ... `exp7`; `./reproduce.sh` runs everything. The full
  paper configuration is the default (100 replications in exp1/exp6).

## Conventions
- Parameters only in `src/config.py`; market data only via `data/`; API keys only in an uncommitted `.env`.
- Never commit raw/derived time series, caches or `.html` files; `results/` holds aggregate tables and images only.
- Experiment commands overwrite files in `results/`; after a rerun, check the numbers and verdicts in
  `results/RESULTS.md` against the new files and update them by hand.
