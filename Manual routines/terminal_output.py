from __future__ import annotations

import contextlib
import os
import sys
from typing import Iterator


@contextlib.contextmanager
def suppress_native_output(enabled: bool = True) -> Iterator[None]:
    """
    Suppress noisy C/C++ stdout/stderr output emitted by Habitat, Magnum,
    PyBullet, and URDF loading. Python-level redirection is not enough for those
    libraries, so this temporarily redirects file descriptors 1 and 2.
    """

    if not enabled:
        yield
        return

    sys.stdout.flush()
    sys.stderr.flush()

    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)


def section(title: str) -> None:
    print()
    print(f"== {title} ==")


def item(label: str, value: object) -> None:
    print(f"{label}: {value}")

