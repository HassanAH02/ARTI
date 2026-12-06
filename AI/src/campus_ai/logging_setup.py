"""Logging: one place that configures console + file logging for the whole project."""
from __future__ import annotations

import logging
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str = "campus_ai", log_file: str | Path | None = None,
               level: int = logging.INFO) -> logging.Logger:
    """Return a logger that writes to the console and, optionally, to ``log_file``.

    Calling it twice never adds duplicate handlers.
    """
    root = logging.getLogger("campus_ai")
    if not root.handlers:
        root.setLevel(level)
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(console)
    if log_file is not None:
        log_file = Path(log_file)
        already = any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve()
                      for h in root.handlers)
        if not already:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(logging.Formatter(_FORMAT))
            root.addHandler(fh)
    return logging.getLogger(name if name.startswith("campus_ai") else f"campus_ai.{name}")
