"""Compatibility shim — canonical module moved to src/qwen_w8/evaluate_w8.py."""
from src.qwen_w8.evaluate_w8 import *  # noqa: F401, F403
from src.qwen_w8.evaluate_w8 import main

if __name__ == "__main__":
    main()
