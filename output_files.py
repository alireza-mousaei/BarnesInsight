"""Commit individual exports only after their writers finish successfully."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


def same_file(first, second):
    first, second = Path(first), Path(second)
    return (first.resolve() == second.resolve()
            or (first.exists() and second.exists() and first.samefile(second)))


@contextmanager
def atomic_output(destination):
    """Keep an existing destination intact on failure, using a sibling temp file."""
    destination = Path(destination)
    with tempfile.NamedTemporaryFile(prefix=f".{destination.stem}.",
                                     suffix=destination.suffix,
                                     dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(table, destination, **kwargs):
    with atomic_output(destination) as temporary:
        table.to_csv(temporary, **kwargs)
