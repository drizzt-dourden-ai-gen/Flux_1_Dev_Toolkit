"""Create Windows desktop shortcuts for ComfyUI desktop tools.

Run this from the project root to create working shortcuts for:
- ComfyUI Batch UI
- ComfyUI Block Sweep

The shortcuts launch the Python scripts with pythonw.exe so the GUI opens without a console window.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import messagebox
except ImportError:
    tk = None  # type: ignore[assignment]
    messagebox = None  # type: ignore[assignment]


def is_windows() -> bool:
    return sys.platform.startswith("win")


def quote_ps(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def get_pythonw_path() -> Path:
    python = Path(sys.executable)
    if python.name.lower() == "python.exe":
        pythonw = python.with_name("pythonw.exe")
        if pythonw.exists():
            return pythonw
    return python


def create_shortcut(shortcut_path: Path, target: Path, arguments: str, working_dir: Path, icon: Path | None = None) -> None:
    ps_script = f"""
$wsh = New-Object -ComObject WScript.Shell
$sc = $wsh.CreateShortcut({quote_ps(str(shortcut_path))})
$sc.TargetPath = {quote_ps(str(target))}
$sc.Arguments = {quote_ps(arguments)}
$sc.WorkingDirectory = {quote_ps(str(working_dir))}
$sc.IconLocation = {quote_ps(str(icon or target))}
$sc.Save()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True, text=True)


def _confirm_shortcut_creation() -> bool:
    prompt = "Create desktop shortcuts for ComfyUI tools now?"
    if tk and messagebox:
        root = tk.Tk()
        root.withdraw()
        try:
            return messagebox.askyesno("Create shortcuts", prompt)
        finally:
            root.destroy()
    answer = input(prompt + " [y/N]: ").strip().lower()
    return answer in ("y", "yes")


def main() -> int:
    if not is_windows():
        print("Desktop shortcut creation is only supported on Windows.")
        return 1

    if not _confirm_shortcut_creation():
        print("Shortcut creation canceled.")
        return 0

    project_root = Path(__file__).resolve().parent
    desktop = Path.home() / "Desktop"
    pythonw = get_pythonw_path()

    if not pythonw.exists():
        print("Could not find pythonw.exe for the current Python interpreter.")
        return 1

    targets = [
        ("ComfyUI Batch UI.lnk", project_root / "comfy_batch_ui.py"),
        ("ComfyUI Block Sweep.lnk", project_root / "comfy_block_sweep.py"),
    ]

    for name, script_path in targets:
        if not script_path.exists():
            print(f"Skipping {name}: missing script {script_path}")
            continue

        shortcut_path = desktop / name
        arguments = quote_ps(str(script_path))
        create_shortcut(shortcut_path, pythonw, arguments, project_root, pythonw)
        print(f"Created shortcut: {shortcut_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
