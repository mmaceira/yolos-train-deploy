# Testing Guide

## Running Tests

Run the smoke tests to verify that datasets and inference functionality work correctly:

```bash
# Using pytest (after installing with dev dependencies)
pytest tests/

# Or using uv
uv run pytest tests/
```

## Test Suite

The test suite includes:
- **Dataset smoke tests**: Verify that `PennFudanDataset` can be instantiated and returns samples
- **Inference smoke tests**: Verify that inference can run on dummy images using pretrained models

