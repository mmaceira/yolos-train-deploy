#!/usr/bin/env python
"""
CLI script for training YOLOS object detection models.

This is a thin wrapper around yolos_train_deploy.training.main()
for backward compatibility. The main entry point is now in the package.
"""

import sys

from yolos_train_deploy.training import main, setup_logging

if __name__ == "__main__":
    try:
        # main() will parse args from sys.argv when called without arguments
        main()
    except Exception as e:
        logger = setup_logging()
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)
