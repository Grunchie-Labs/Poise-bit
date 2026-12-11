# Pbit Documentation

## Overview

Pbit is a NumPy-first library for probabilistic p-bit optimization. It provides:

- A probabilistic binary-direction optimizer (`PBitOptimizer`)
- Standard baseline optimizers (SGD, Adam, AdamW, RMSProp, SignSGD, Lion, Langevin)
- Ask/tell optimizers (SimulatedAnnealing, EvolutionStrategy)
- A reproducible benchmark harness with noise injection
- Optional PyTorch integration

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [API Reference](#api-reference)
4. [Benchmarking](#benchmarking)
5. [Noise Suite](#noise-suite)
6. [Metrics](#metrics)
7. [PyTorch Integration](#pytorch-integration)
8. [Reproducibility](#reproducibility)

## Installation

```bash
pip install poise-bit            # NumPy core
pip install "poise-bit[bench]"   # + matplotlib / pandas / tqdm
pip install "poise-bit[torch]"   # + PyTorch optimizer wrapper
```

## Quick Start

### Basic Optimization

```python
from pbit.optim import PBitOptimizer
import numpy as np

opt = PBitOptimizer(lr=0.01, beta0=2.0, tau=150.0, seed=42)
x = np.array([1.0, -1.0])

for t in range(500):
    g = gradient(x)  # your gradient function
    x = opt.step(x, g, t)
```

### Benchmarking

```python
from pbit.bench import Experiment, Rastrigin, QuantizeNoise
from pbit.bench.specs import OptimizerSpec
from pbit.optim import Adam, PBitOptimizer, SGD

report = Experiment({
    "functions": [Rastrigin(dim=2)],
    "noises": [None, QuantizeNoise(bits=4, stochastic=True)],
    "optimizers": [
        OptimizerSpec("pbit", lambda: PBitOptimizer(lr=0.05, tau=300)),
        OptimizerSpec("adam", lambda: Adam(lr=0.05)),
        OptimizerSpec("sgd", lambda: SGD(lr=0.05)),
    ],
    "max_iter": 500, "n_runs": 10, "seed": 42,
}).run()

print(report.summary())
report.to_csv("results.csv")
report.to_json("results.json")
```

## API Reference

### Optimizers

#### PBitOptimizer

```python
from pbit.optim import PBitOptimizer

opt = PBitOptimizer(
    lr=0.01,                # Base learning rate
    beta0=2.0,              # Initial inverse temperature
    tau=150.0,              # Cooling timescale
    beta_cap=50.0,          # Maximum inverse temperature
    step_size="proportional",  # "proportional", "constant", or "floor"
    floor=0.0,              # Magnitude floor (for "floor" mode)
    convention="legacy",     # Probability convention
    seed=None,              # Random seed
    lr_schedule=None,       # Optional callable(t) -> lr
)
```

**Methods:**

- `step(x, grad, t)` - Take one optimization step
- `beta(t)` - Get inverse temperature at step t
- `params()` - Get hyperparameter snapshot
- `state_dict()` - Get JSON-serializable diagnostics
- `reset(rng)` - Reset state with new RNG
- `configure_schedule(schedule)` - Override temperature schedule
- `configure_lr_schedule(schedule)` - Override learning rate schedule

**Step-size modes:**

- `proportional`: `step = lr * (|grad| + eps) * sigma`
- `constant`: `step = lr * sigma`
- `floor`: `step = lr * (|grad| + floor + eps) * sigma`

#### Baselines

All baselines implement `GradientOptimizer` protocol:

```python
from pbit.optim import SGD, Momentum, Adam, AdamW, RMSProp, SignSGD, Lion, Langevin

# Example
opt = Adam(lr=0.01, b1=0.9, b2=0.999, eps=1e-8)
x_next = opt.step(x, grad, t)
```

#### Ask/Tell Optimizers

```python
from pbit.optim import SimulatedAnnealing, EvolutionStrategy

sa = SimulatedAnnealing(x0=np.array([1.0, -1.0]), step_scale=0.1, t0=1.0, seed=0)
sa.reset(np.random.default_rng(0))

for _ in range(100):
    cand = sa.ask()
    sa.tell(float(np.sum(cand**2)))

result = sa.done(100)
```

### Benchmarking

#### Experiment

```python
from pbit.bench import Experiment

ex = Experiment({
    "functions": [Rastrigin(dim=2)],
    "noises": [None, QuantizeNoise(bits=4, stochastic=True)],
    "optimizers": [OptimizerSpec("pbit", lambda: PBitOptimizer())],
    "max_iter": 500,
    "n_runs": 10,
    "seed": 42,
    "clip": 5.0,
})

report = ex.run()
```

#### Report

```python
report.summary()              # ASCII table
report.to_csv("results.csv")  # Tidy CSV
report.to_json("results.json")  # Full JSON with metadata
report.cells()                # List of aggregated cells
report.get_cell(func, noise, opt)  # Get specific cell
report.rows                   # Raw run rows
```

#### Noise Suite

```python
from pbit.bench import (
    NoNoise, GaussianNoise, CorruptionNoise,
    QuantizeNoise, SignNoise, ClipNoise,
)

# Usage
noise = QuantizeNoise(bits=4, stochastic=True)
noisy_grad = noise.apply(grad, rng)
```

#### Metrics

```python
from pbit.bench import metrics

metrics.success_rate(best_histories, threshold)
metrics.median_hit_time_successes(best_histories, threshold)
metrics.iter_to_threshold(best_history, threshold)
metrics.auc_loss(history)
metrics.robustness_ratio(noisy_final, clean_final)
metrics.escape_count_current(mean_current)
```

### PyTorch Integration

```python
from pbit.torch import PBitTorchOptimizer

optimizer = PBitTorchOptimizer(
    model.parameters(),
    lr=1e-3,
    tau=1000,
    step_size="proportional",
    floor=0.0,
    seed=None,
)

# Standard PyTorch training loop
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

### Reproducibility

Pbit uses three independent SHA256-derived RNG streams per experiment cell:

- `rng_init` - shared across optimizers (paired starts)
- `rng_noise` - shared across optimizers (comparable noisy gradients)
- `rng_opt` - private per-optimizer randomness

This ensures:
- Common random numbers for fair comparison
- No state leakage between runs
- Deterministic results given the same seed

```python
from pbit.core import derive_rng, derive_seed

rng = derive_rng(42, "opt", "pbit")
seed = derive_seed(42, "opt", "pbit")
```

## Contributing

See [CONTRIBUTING.md](../CONTRIBUTING.md) for guidelines.

## License

Apache-2.0. See [LICENSE](../LICENSE) for details.
