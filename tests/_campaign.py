"""Fresh campaign folders for tests that build a Wheel without `tmp_path`."""

import atexit
import itertools
import shutil
import tempfile
from pathlib import Path

_ROOT = Path(tempfile.mkdtemp(prefix="enchilada-campaigns-"))
atexit.register(shutil.rmtree, _ROOT, ignore_errors=True)
_COUNTER = itertools.count()


def fresh_output_path() -> Path:
    """A path for a new campaign folder; it does not exist yet."""
    return _ROOT / f"campaign-{next(_COUNTER)}"
