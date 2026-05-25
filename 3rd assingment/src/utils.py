"""
src/utils.py
------------
Shared utilities: logging setup, config loader, file discovery.
"""

import os
import logging
import yaml
import colorlog


# ── Logger ────────────────────────────────────────────────────────────────────
def get_logger(name: str = "pipeline") -> logging.Logger:
    """Return a coloured, file+console logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.DEBUG)

    # Console handler (coloured)
    ch = colorlog.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(levelname)-8s%(reset)s %(blue)s%(name)s%(reset)s → %(message)s",
        log_colors={
            "DEBUG":    "cyan",
            "INFO":     "green",
            "WARNING":  "yellow",
            "ERROR":    "red",
            "CRITICAL": "bold_red",
        }
    ))

    # File handler (plain)
    os.makedirs("logs", exist_ok=True)
    fh = logging.FileHandler(os.path.join("logs", "pipeline.log"), encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s → %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


# ── Config Loader ─────────────────────────────────────────────────────────────
def load_config(path: str = "config.yaml") -> dict:
    """Load and return the YAML configuration file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


# ── File Discovery ────────────────────────────────────────────────────────────
def discover_input_files(directory: str, extensions: tuple = (".csv", ".xlsx", ".xls")) -> list:
    """Return all data files in a directory with supported extensions."""
    if not os.path.isdir(directory):
        return []
    files = []
    for fname in os.listdir(directory):
        if fname.lower().endswith(extensions):
            files.append(os.path.join(directory, fname))
    return sorted(files)


# ── Directory helpers ─────────────────────────────────────────────────────────
def ensure_dirs(*paths: str) -> None:
    """Create directories if they don't already exist."""
    for p in paths:
        os.makedirs(p, exist_ok=True)


# ── Formatting helpers ────────────────────────────────────────────────────────
def human_size(num_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


def pct(part: float, total: float, decimals: int = 1) -> str:
    if total == 0:
        return "0%"
    return f"{100 * part / total:.{decimals}f}%"
