"""Keep archived inputs immutable while supporting explicit rerun directories."""
from contextlib import contextmanager
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from fedfe.paths import RESULTS


@contextmanager
def analysis_dir(directory, suite):
    """Run in place on custom outputs and in a disposable copy on published data."""
    path = (directory or RESULTS / suite).resolve()
    if not path.is_relative_to(RESULTS.resolve()):
        yield path
        return
    with TemporaryDirectory(prefix="fedfe-") as tmp:
        yield copytree(path, Path(tmp) / suite)
