# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-12-11

### Added

- `Sphere` benchmark function: convex quadratic whose gradients stay below the
  runner's clip bound, so quantization experiments are not confounded by clipping
- `Comparison.p_value_raw` and `Comparison.p_value_holm` carry both the
  uncorrected and Holm-adjusted p-values on the same object
- `Comparison.p_effective` and `Comparison.significant_after_correction` expose
  the value verdicts should be read from
- `research/` layer: objective, method, claims and the experiment scripts behind them
- `results/` recorded artifacts that the research prose cites
- Documentation site config (`docs/`, `.readthedocs.yml`)

### Changed

- Benchmark tables in the README were withdrawn and replaced with a pointer to
  `research/CLAIMS.md`; the old tables reported bare means without uncertainty
  and gave ask/tell optimizers twice the evaluation budget
- Distribution renamed to `poise-bit` on PyPI (the `pbit` name is owned by an
  unrelated project); the import name remains `pbit`
- Project URLs point at the real repository instead of placeholder domains
- README assets and cross-document links use absolute URLs so they render on PyPI

### Fixed

- `test_holm_can_withdraw_a_raw_significant_result` used a two-comparison
  family, where Holm's multiplier for the largest raw p is 1, so no verdict
  could ever be withdrawn; it now builds the multi-comparison family the
  test describes
- `test_sign_flip_treats_exact_zero_differences_as_no_effect` used a relative
  shift of `1e-16`, which rounds to exactly zero in float64 and left no residue
  to test

## [0.4.0] - 2026-12-10

### Added

- Parameter validation in `PBitOptimizer` (lr, tau, beta0, beta_cap, floor)
- Gradient sanitization - raises on NaN/Inf inputs
- `lr_schedule` parameter for adaptive learning rates
- `configure_lr_schedule()` method
- `Report.rows` public API for plot access
- tqdm progress bar in `Experiment.run()`
- Vectorized `_fd_grad` fallback
- Noise validation (bits >= 1, sigma >= 0, p in [0,1], max_norm > 0)
- Experiment config validation (non-empty optimizers, positive max_iter/n_runs)
- `iter_to_threshold` now raises on empty input
- PyPI publishing workflow (`.github/workflows/publish.yml`)
- CI workflow with multi-OS, multi-Python testing
- Issue and PR templates
- CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md

### Changed

- Bumped version from 0.3.0 to 0.4.0
- Development status: Alpha -> Beta
- Updated README with badges and improved documentation
- All em-dashes replaced with simple dashes
- `.gitignore` no longer ignores `examples/` directory
- `PBitOptimizer.params()` now includes `lr_schedule` flag
- `params()` docstring updated

### Fixed

- `QuantizeNoise(bits=0)` no longer produces NaN
- `PBitOptimizer` no longer accepts negative lr/tau/beta0
- `PBitOptimizer` no longer accepts beta_cap < beta0
- Empty optimizer list no longer silently produces 0 cells
- `iter_to_threshold([])` no longer returns 0
- NaN/Inf gradients no longer silently propagate

### Removed

- SMIL animations from SVGs (GitHub rendering compatibility)
- Purple gradients from documentation assets

## [0.3.0] - 2026-09-07

### Added

- Initial release
- PBitOptimizer with proportional, constant, and floor step-size modes
- Baseline optimizers (SGD, Momentum, Adam, AdamW, RMSProp, SignSGD, Lion, Langevin)
- Ask/tell optimizers (SimulatedAnnealing, EvolutionStrategy)
- Benchmark harness (Experiment, Report, metrics, noise suite)
- PyTorch optimizer wrapper
- Reproducible benchmarking with SHA256-derived RNG streams
- Honest benchmarking (measured wall-time vs declared proxy FLOPs)
- Best-so-far reporting and success-rate metrics
- Noise suite (GaussianNoise, CorruptionNoise, QuantizeNoise, SignNoise, ClipNoise)
- Benchmark functions (Rastrigin, Ackley, Rosenbrock)
- Report export (CSV, JSON, summary)
- Report comparison (compare_reports)
- Plotting utilities (matplotlib)
- 65+ tests

### License

Apache-2.0
