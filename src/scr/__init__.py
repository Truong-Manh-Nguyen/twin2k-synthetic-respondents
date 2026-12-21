"""scr: Synthetic Consumer Research — small-sample purchase-intent estimation on Twin-2K-500.

Core modules depend only on numpy, pandas and pyyaml so the CPU audit path runs anywhere.
GPU/LLM code lives in scr.backends and imports torch/transformers lazily.
"""
__version__ = "0.1.0-qc1"
