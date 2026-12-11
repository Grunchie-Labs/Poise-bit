# Contributing to Pbit

Thank you for your interest in contributing to Pbit! This document provides guidelines and instructions for contributing.

## Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code. Please report unacceptable behavior to the maintainers.

## Getting Started

### Prerequisites

- Python >= 3.11
- Git

### Development Setup

```bash
# Clone the repository
git clone https://github.com/Grunchie-Labs/Poise-bit.git
cd Poise-bit

# Create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run linter
ruff check pbit tests
```

## Project Structure

```
pbit/
├── pbit/                    # Main library package
│   ├── __init__.py
│   ├── _version.py
│   ├── config.py
│   ├── core/                # Core mathematical primitives
│   ├── optim/               # Optimizers (PBit + baselines)
│   ├── bench/               # Benchmarking harness
│   ├── torch/               # Optional PyTorch integration
│   └── utils/               # IO and timing utilities
├── tests/                   # Test suite (65+ tests)
├── examples/                # Demo scripts
├── assets/                  # SVG assets for documentation
├── docs/                    # Additional documentation
└── results_and_conclusion.md
```

## How to Contribute

### 1. Find an Issue

- Check the [issue tracker](https://github.com/Grunchie-Labs/Poise-bit/issues) for open issues
- Look for issues labeled `good first issue` or `help wanted`
- Comment on the issue to let maintainers know you're working on it

### 2. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/issue-description
```

### 3. Make Changes

- Follow the existing code style (ruff enforced, line length 100)
- Add tests for new functionality
- Update documentation if needed
- Keep commits atomic and focused

### 4. Run Tests and Linting

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=pbit --cov-report=term-missing

# Run linter
ruff check pbit tests

# Run type checker (optional)
mypy pbit --ignore-missing-imports
```

### 5. Submit a Pull Request

- Push your branch to your fork
- Open a PR against `main`
- Fill in the PR template
- Ensure all CI checks pass
- Respond to review feedback

## Code Style

### Python

- **Line length**: 100 characters
- **Formatter**: ruff (configured in `pyproject.toml`)
- **Type hints**: Use type hints for all public APIs
- **Docstrings**: Google-style docstrings for public functions

### Imports

- Standard library first
- Third-party packages second
- Local imports last
- Use `from __future__ import annotations` for forward references

### Naming Conventions

- `snake_case` for functions, variables, and modules
- `PascalCase` for classes
- `UPPER_SNAKE_CASE` for constants
- Private methods prefixed with `_`

### Immutability

- Always create new objects, never mutate existing ones
- Use dataclasses for configuration objects
- Prefer functional style where appropriate

## Testing

### Running Tests

```bash
# All tests
pytest tests/ -v

# Specific module
pytest tests/test_pbit.py -v

# With coverage
pytest tests/ --cov=pbit --cov-report=html

# Skip torch tests
pytest tests/ -m "not torch"
```

### Writing Tests

- Place tests in the `tests/` directory
- Name test files `test_<module>.py`
- Name test functions `test_<description>`
- Use parametrize for multiple test cases
- Aim for 80%+ coverage

### Test Markers

- `@pytest.mark.torch` — requires torch installed
- `@pytest.mark.perf` — performance smoke tests

## Adding New Optimizers

1. Implement the `GradientOptimizer` protocol:
   ```python
   class MyOptimizer:
       def reset(self, rng: np.random.Generator) -> None: ...
       def step(self, x: np.ndarray, grad: np.ndarray, t: int) -> np.ndarray: ...
       def params(self) -> dict: ...
   ```

2. Add to `pbit.optim.__init__.py`
3. Add tests in `tests/test_baselines.py`
4. Add to `examples/run_benchmark.py` if applicable

## Adding New Benchmark Functions

1. Add function in `pbit/bench/functions.py`:
   ```python
   def my_function(x: np.ndarray) -> float:
       ...

   def MyFunction(dim: int = 2) -> FunctionSpec:
       return FunctionSpec(
           name="MyFunction",
           dim=dim,
           init_bounds=(-5.0, 5.0),
           clip_bounds=(-5.0, 5.0),
           evaluate=my_function,
           grad=my_gradient,
           minimum=0.0,
           argmin=np.zeros(dim),
       )
   ```

2. Add to `pbit.bench.__init__.py` exports
3. Add tests in `tests/test_bench_functions.py`

## Adding New Noise Types

1. Add noise function in `pbit/bench/noise.py`
2. Add to `pbit.bench.__init__.py` exports
3. Add tests in `tests/test_noise.py`

## Documentation

- Update `README.md` for major API changes
- Add docstrings to all public functions
- Update `results_and_conclusion.md` for new benchmarks
- Keep examples up to date

## Pull Request Guidelines

### PR Title Format

Use conventional commits:
- `feat:` — new feature
- `fix:` — bug fix
- `docs:` — documentation changes
- `test:` — test additions/changes
- `refactor:` — code refactoring
- `perf:` — performance improvements
- `chore:` — maintenance tasks

### PR Description

Include:
- What changed and why
- How to test the changes
- Any breaking changes
- Related issues (if any)

### Review Process

1. Maintainers will review within 7 days
2. Address feedback by pushing new commits
3. Once approved, maintainers will merge

## Release Process

Releases are managed by maintainers:

1. Update version in `pbit/_version.py` and `pyproject.toml`
2. Update `CHANGELOG.md`
3. Create a git tag: `git tag v0.5.0`
4. Build and publish: `python -m build && twine upload dist/*`

## Questions?

- Open an issue with the `question` label
- Check existing issues for similar questions
- Read the documentation in `docs/`

Thank you for contributing!
