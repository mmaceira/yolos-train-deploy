# Installation Guide

## Using uv

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver that also handles Python version management. **No `pyenv` or other Python version managers are needed.**

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repository
git clone https://github.com/mmaceira/yolos-train-deploy.git
cd yolos-train-deploy

# Install Python 3.12 if needed
uv python install 3.12

# Create a virtual environment
uv venv

# Activate the virtual environment
source .venv/bin/activate  # On Linux/macOS
# or
.venv\Scripts\activate  # On Windows

# Install the package in editable mode with dev dependencies
uv pip install -e ".[dev]"
```

**Note:** This project requires Python >= 3.12. `uv` will automatically use the correct Python version if you have it installed, or you can install it with `uv python install 3.12`. The virtual environment is required before installing packages.

## Dependencies

The project uses `pyproject.toml` for dependency management. Core dependencies include:

- `torch>=1.13,<3.0` - PyTorch deep learning framework
- `torchvision>=0.14,<1.0` - PyTorch vision utilities (for image transforms)
- `transformers>=4.26,<5.0` - Hugging Face Transformers library
- `albumentations>=1.3.0` - Image augmentation library
- `Pillow>=9.0,<11.0` - Image processing
- `numpy>=1.21.0` - Numerical computing

Optional dev dependencies (installed with `[dev]`):
- `pytest>=7.0.0` - Testing framework
- `ruff>=0.6.0` - Fast linter, formatter, and import sorter (replaces black, flake8, isort)
- `mypy>=1.11.0` - Static type checker
- `pre-commit>=3.0.0` - Git hooks for automated code quality checks
- `commitizen>=3.0.0` - Commit message format validation (Conventional Commits)

