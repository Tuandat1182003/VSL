"""
Đặt toàn bộ cache Hugging Face / evaluate / matplotlib / torch hub dưới O:\\VSL\\training\\cache
(tránh ghi vào %USERPROFILE%\\.cache trên ổ C).

Gọi ensure_o_drive_cache() ngay đầu script, TRƯỚC khi import datasets / transformers / evaluate / matplotlib.
"""

from __future__ import annotations

import os


def ensure_o_drive_cache(training_dir: str) -> None:
    """training_dir = thư mục chứa file này (training/)."""
    cache_root = os.path.join(training_dir, "cache")
    hf_home = os.path.join(cache_root, "huggingface")
    for d in (
        hf_home,
        os.path.join(hf_home, "hub"),
        os.path.join(hf_home, "datasets"),
        os.path.join(hf_home, "transformers"),
        os.path.join(hf_home, "modules"),
        os.path.join(hf_home, "evaluate"),
        os.path.join(hf_home, "metrics"),
        os.path.join(cache_root, "matplotlib"),
        os.path.join(cache_root, "torch"),
    ):
        os.makedirs(d, exist_ok=True)

    os.environ["HF_HOME"] = hf_home
    os.environ["HF_HUB_CACHE"] = os.path.join(hf_home, "hub")
    os.environ["HF_DATASETS_CACHE"] = os.path.join(hf_home, "datasets")
    os.environ["TRANSFORMERS_CACHE"] = os.path.join(hf_home, "transformers")
    os.environ["HF_MODULES_CACHE"] = os.path.join(hf_home, "modules")
    os.environ["HF_EVALUATE_CACHE"] = os.path.join(hf_home, "evaluate")
    os.environ["HF_METRICS_CACHE"] = os.path.join(hf_home, "metrics")
    os.environ["MPLCONFIGDIR"] = os.path.join(cache_root, "matplotlib")
    os.environ["TORCH_HOME"] = os.path.join(cache_root, "torch")
