"""One-command launcher for ClassVoice on Windows 11 / local Python 3.11."""
import os
import subprocess
import sys
import webbrowser
from pathlib import Path
from threading import Timer

ROOT = Path(__file__).resolve().parent


def main():
    dist_dir = ROOT / "dist"
    if not dist_dir.exists():
        print("Building frontend UI (first time only)...")
        npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
        subprocess.run([npm_cmd, "run", "build"], cwd=str(ROOT), check=True)

    url = "http://127.0.0.1:8000"
    print(f"\nStarting ClassVoice locally at {url}")
    print("Keep this window open while using the app. Press Ctrl+C to stop.\n")
    Timer(1.8, lambda: webbrowser.open(url)).start()

    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
