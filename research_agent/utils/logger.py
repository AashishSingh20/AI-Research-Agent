import logging

def configure_logging(level: str = "INFO") -> None:
    """Configure logging for the research agent."""

    logging.basicConfig(
        level=level.upper(),
        format=(
            "%(asctime)s | "
            "%(levelname)-8s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger for a module."""

    return logging.getLogger(name)