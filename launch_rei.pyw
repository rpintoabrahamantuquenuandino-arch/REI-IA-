"""Inicia Rei desde esta copia del proyecto, sin depender de una ruta fija."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
PYTHONW = ROOT / ".venv" / "Scripts" / "pythonw.exe"


def main() -> int:
    if not PYTHONW.is_file():
        raise SystemExit(f"No se encontró el entorno virtual: {PYTHONW}")

    command = [str(PYTHONW), "-m", "ultron.ultron_desktop"]
    if "--open" in sys.argv[1:]:
        command.append("--open")

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(command, cwd=ROOT, creationflags=flags, close_fds=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
