"""Runtime executable discovery shared by the web health check and pipeline."""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ngspice_executable():
    """Return a usable Ngspice executable, honoring an explicit Windows path."""
    configured = os.environ.get('NGSPICE_EXE')
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        return None
    found = shutil.which('ngspice') or shutil.which('ngspice.exe')
    if found:
        return found
    # Common Windows locations used by the official binary package and local installs.
    folders = [
        Path('C:/Spice64/bin'),
        Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'ngspice/bin',
        ROOT / 'third_party/ngspice/Spice64/bin',
        ROOT / 'diagnosis_module/runtime/ngspice-47/Spice64/bin',
        ROOT / 'third_party/ngspice/bin',
    ]
    for folder in folders:
        for name in ('ngspice_con.exe', 'ngspice.exe'):
            path = folder / name
            if path.is_file():
                return str(path.resolve())
    return None
