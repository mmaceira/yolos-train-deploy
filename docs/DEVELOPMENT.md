# Development Guide

## Code Structure

The package is organized into logical modules:

- **`datasets.py`**: Contains dataset classes that handle data loading and preprocessing
- **`training.py`**: Contains all training-related functions (data loaders, model setup, training loop, evaluation)
- **`inference.py`**: Contains model loading and inference functions
- **`visualization.py`**: Contains utilities for visualizing annotations and predictions

## Linting, Formatting, and Pre-commit Hooks

This project uses **Ruff + Mypy + pre-commit** for code quality, following modern Python best practices.

### Setup

After installing dev dependencies, set up pre-commit hooks:

```bash
# Install pre-commit hooks (run once)
pre-commit install
pre-commit install --hook-type commit-msg  # For commit message validation
```

Or install all hook types at once:
```bash
pre-commit install --install-hooks
```

### Configuration

- **Ruff**: Configured in `pyproject.toml` under `[tool.ruff]`
  - Handles formatting, linting, and import sorting
  - Replaces black, flake8, isort, and most pylint rules
  - Line length: 100 characters
  - Auto-fixes issues on commit

- **Mypy**: Configured in `pyproject.toml` under `[tool.mypy]`
  - Static type checking
  - Strict mode enabled

- **pre-commit**: Configured in `.pre-commit-config.yaml`
  - Runs Ruff (format + lint) and Mypy automatically on each commit
  - Validates commit message format (Conventional Commits)
  - Blocks commits if checks fail

- **Commitizen**: Configured in `pyproject.toml` under `[tool.commitizen]`
  - Enforces Conventional Commits format for commit messages
  - Ensures consistent commit history

### Usage

**Automatic (recommended):**
- Pre-commit hooks run automatically on each `git commit`
- Code is formatted and linted automatically
- Commits are blocked if checks fail

**Manual:**
```bash
# Format code
ruff format .

# Lint and auto-fix
ruff check --fix .

# Type check
mypy .

# Run all pre-commit checks manually
pre-commit run --all-files
```

### Commit Message Format

This project uses **Conventional Commits** format. Commit messages must follow this structure:

```
<type>(<scope>): <subject>

[optional body]

[optional footer]
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks (dependencies, config, etc.)
- `perf`: Performance improvements
- `ci`: CI/CD changes

**Examples:**
```bash
git commit -m "feat: add support for YOLOS model training"
git commit -m "fix: resolve inference threshold issue"
git commit -m "docs: update README with installation instructions"
git commit -m "refactor(training): simplify model loading logic"
git commit -m "test: add unit tests for dataset class"
```

**Note:** Commit messages that don't follow this format will be rejected by the pre-commit hook.

### Workflow

1. Make your code changes
2. Stage files: `git add .`
3. Commit: `git commit -m "type: your message"`
   - Ruff formats the code automatically
   - Ruff fixes linting issues automatically
   - Mypy checks types
   - Commit message format is validated
   - Commit only succeeds if all checks pass

No manual formatting needed — **everything is automatic**.

## Adding New Features

When adding new functionality:

1. Add core logic to the appropriate module in `yolos_train_deploy/`
2. Create thin CLI wrappers in `scripts/` if needed
3. Add tests in `tests/`
4. Update documentation if the API changes

