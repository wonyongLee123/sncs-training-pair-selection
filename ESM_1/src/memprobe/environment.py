"""Record the environment, dependency lock and available conda metadata for reproducibility. Review local paths before distribution."""
from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys

from .config import Config
from .manifest import atomic_write_json, atomic_write_text, environment_brief, now_iso, sha256_file

PACKAGES = ["numpy", "scipy", "pandas", "sklearn", "pyarrow", "yaml", "pydantic", "matplotlib", "torch",
            "transformers", "peft", "safetensors", "tokenizers"]


def _run(cmd: list[str], timeout: int = 60) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def env_check(cfg: Config, log=print) -> dict:
    rep: dict = {"created": now_iso(), **environment_brief(), "executable": sys.executable,
                 "cwd_ascii": str(cfg.root).isascii(), "packages": {}, "gpu": {}, "notes": []}
    for p in PACKAGES:
        try:
            m = importlib.import_module(p)
            rep["packages"][p] = getattr(m, "__version__", "unknown")
        except ImportError:
            rep["packages"][p] = None
    try:
        import torch
        rep["gpu"] = {"cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda,
                      "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None}
        if torch.cuda.is_available():
            rep["gpu"].update({"name": torch.cuda.get_device_name(0),
                               "bf16_supported": torch.cuda.is_bf16_supported(),
                               "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)})
    except ImportError:
        rep["notes"].append('Torch unavailable. Install LM dependencies with pip install -e .[lm]')
    smi = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    rep["gpu"]["nvidia_smi"] = smi.strip() if smi else None
    du = shutil.disk_usage(cfg.root)
    rep["disk_free_gb"] = round(du.free / 1e9, 1)
    try:
        import psutil  # type: ignore
        rep["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        rep["ram_gb"] = None
    if not str(cfg.root).isascii():
        rep["notes"].append('Workspace contains non-ASCII characters. Consider an ASCII path such as C:\\research\\memprobe')
    if any(k in str(cfg.root) for k in ("OneDrive", "Dropbox", "Google Drive")):
        rep["notes"].append('Avoid large writes in live synchronization folders (SRS §6.1)')
    if rep["disk_free_gb"] < 50:
        rep["notes"].append(f"Free disk space {rep['disk_free_gb']}GB below initial 50GB recommendation")
    rep["model_profile"] = cfg.active_model
    rep["model_dtype"] = cfg.model.dtype
    rep["pythonhashseed"] = os.environ.get("PYTHONHASHSEED")
    rep["platform_release"] = platform.release()
    env_dir = cfg.root / "env"
    freeze = _run([sys.executable, "-m", "pip", "freeze"], timeout=120) or ""
    atomic_write_text(env_dir / "requirements.lock.txt", freeze)
    conda = _run(["conda", "list", "--explicit"], timeout=120)
    if conda:
        atomic_write_text(env_dir / "conda-explicit.txt", conda)
    rep["requirements_lock_sha256"] = sha256_file(env_dir / "requirements.lock.txt")
    atomic_write_json(env_dir / "environment_report.json", rep)
    log(f"env-check: GPU={rep['gpu'].get('name')} cuda={rep['gpu'].get('cuda_available')} "
        f"bf16={rep['gpu'].get('bf16_supported')} disk_free={rep['disk_free_gb']}GB")
    for n in rep["notes"]:
        log("  NOTE: " + n)
    log(f"requirements.lock sha256 = {rep['requirements_lock_sha256']}")
    return rep
