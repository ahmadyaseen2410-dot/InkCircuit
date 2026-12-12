"""Bootstrap the isolated Command copy despite the portable Python path config."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inkcircuit_web.server import main

if __name__ == '__main__':
    main()
