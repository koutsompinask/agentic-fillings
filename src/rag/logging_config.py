"""One place to configure logging for every command-line entry point."""

import logging

_NOISY_LIBRARIES = ("elastic_transport", "httpx", "httpx2", "openai")


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in _NOISY_LIBRARIES:  # per-request lines from client libraries are not useful here
        logging.getLogger(name).setLevel(logging.WARNING)
