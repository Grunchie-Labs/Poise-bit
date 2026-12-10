# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
