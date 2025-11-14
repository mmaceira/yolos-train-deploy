#!/usr/bin/env python
"""
CLI script for running inference with YOLOS object detection models.

This is a thin wrapper around yolos_train_deploy.inference.main()
for backward compatibility. The main entry point is now in the package.
"""

from yolos_train_deploy.inference import main

if __name__ == "__main__":
    main()
