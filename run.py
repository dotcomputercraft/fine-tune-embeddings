#!/usr/bin/env python3
"""
Simple runner script for fine-tune-embeddings CLI.

This script allows you to run the CLI without installing the package.
Usage: python run.py [COMMAND] [OPTIONS]
"""

import sys
import os

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import and run the CLI
from fine_tune_embeddings.main import cli

if __name__ == '__main__':
    cli()

