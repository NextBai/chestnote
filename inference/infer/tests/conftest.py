"""pytest config for infer/tests — make infer/ root importable."""
import sys
from pathlib import Path

_INFER_ROOT = Path(__file__).resolve().parent.parent
if str(_INFER_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFER_ROOT))
