"""
utils/logger.py
───────────────
Configures the root logger once for the whole project.
Call `setup_logging()` at the top of main.py before importing other modules.
"""

import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    """
    Set up console logging with a clean, timestamped format.

    Args:
        level: Logging level (e.g. logging.DEBUG, logging.INFO).
    """
    fmt = "%(asctime)s  [%(levelname)-8s]  %(name)s — %(message)s"
    date_fmt = "%H:%M:%S"

    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt=date_fmt,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    # Silence noisy third-party loggers
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("absl").setLevel(logging.ERROR)
