"""Punto de entrada único: ``python main.py <comando>`` (funciona con o sin instalación del paquete)."""

import sys
from pathlib import Path

try:
    import sis_mlops  # noqa: F401
except ImportError:  # sin `pip install -e .`: se agrega src/ al path
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sis_mlops.cli import app

if __name__ == "__main__":
    app()
