
"""
Fine-tune Text Embeddings Package

A comprehensive Python package for fine-tuning text embeddings for domain-specific tasks.
Based on the methodology from Shaw Talebi's work on fine-tuning embeddings for job search.
"""

__version__ = "1.0.0"
__author__ = "Manus AI"
__email__ = "support@manus.im"

from .core import (
    EmbeddingFineTuner,
    DataProcessor,
    SyntheticQueryGenerator,
    ModelEvaluator,
)

__all__ = [
    "EmbeddingFineTuner",
    "DataProcessor", 
    "SyntheticQueryGenerator",
    "ModelEvaluator",
]

