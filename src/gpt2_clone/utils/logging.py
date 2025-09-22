from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a basic logger for the project.

    This utility does not implement any model logic.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    return logger
