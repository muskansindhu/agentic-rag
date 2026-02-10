from __future__ import annotations

import logging
import os
import sys

LOGGER_NAME = "agentic_rag"
RESET = "\x1b[0m"
COLORS = {
    "DEBUG": "\x1b[36m",    # cyan
    "INFO": "\x1b[32m",     # green
    "WARNING": "\x1b[33m",  # yellow
    "ERROR": "\x1b[31m",    # red
    "CRITICAL": "\x1b[35m", # magenta
}


class ColorFormatter(logging.Formatter):
    def __init__(self, use_color: bool):
        super().__init__(datefmt="%Y-%m-%d %H:%M:%S")
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt)
        message = record.getMessage()
        rendered = f"[{record.levelname}] {timestamp} : {message}"
        if not self.use_color:
            return rendered
        color = COLORS.get(record.levelname, "")
        if not color:
            return rendered
        return f"{color}{rendered}{RESET}"


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    level = logging.DEBUG if os.getenv("RAG_DEBUG") == "1" else logging.INFO
    logger.setLevel(level)

    handler = logging.StreamHandler()
    wants_color = os.getenv("RAG_LOG_COLOR", "1") == "1" and sys.stdout.isatty()
    formatter = ColorFormatter(use_color=wants_color)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = _configure_logger()
