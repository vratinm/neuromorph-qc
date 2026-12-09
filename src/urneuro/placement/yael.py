"""Open YAEL (RAVE's electrode localization app) on this computer, for shafts that need placing by hand.

YAEL runs as a local web app started by ``rave::start_yael()`` in R. Urneuro only starts it (on the user's click) and
links to it; it never drives YAEL. Everything stays on 127.0.0.1.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
from pathlib import Path

YAEL_PORT = 17284


def running(port: int = YAEL_PORT, host: str = "127.0.0.1") -> bool:
    """True when something answers on ``host:port`` (YAEL started earlier, here or by hand)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def command(port: int = YAEL_PORT) -> list[str] | None:
    """The command that starts YAEL, or None when R is not installed."""
    rscript = shutil.which("Rscript") or ("/usr/local/bin/Rscript" if Path("/usr/local/bin/Rscript").exists() else None)
    if rscript is None:
        return None
    return [rscript, "-e", f"rave::start_yael(host = '127.0.0.1', port = {int(port)}L, launch.browser = FALSE)"]


def start(log_path: str | Path, port: int = YAEL_PORT) -> subprocess.Popen:
    """Start YAEL in the background (it keeps running after Urneuro stops). Output goes to ``log_path``."""
    cmd = command(port)
    if cmd is None:
        raise FileNotFoundError("Rscript not found: install R and the rave package to use YAEL")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True)


def url(port: int = YAEL_PORT) -> str:
    return f"http://127.0.0.1:{int(port)}/"


def where(meta_dir: str | Path | None) -> tuple[str, str] | None:
    """(RAVE project, subject) from YAEL's ``<data_dir>/<project>/<subject>/rave/meta`` folder, if it has that shape."""
    if meta_dir is None:
        return None
    p = Path(meta_dir)
    if p.name == "meta" and p.parent.name == "rave":
        return p.parents[2].name, p.parents[1].name
    return None


def open_in_browser(address: str, browser: str | None = None) -> None:
    """Open ``address`` on this computer: in the named macOS app (e.g. "Aside") when given, else the default browser."""
    import platform
    import webbrowser
    if browser and platform.system() == "Darwin":
        subprocess.run(["open", "-a", browser, address], check=True, timeout=15)
    else:
        webbrowser.open(address)


def ensure_running(log_path: str | Path, port: int = YAEL_PORT, wait_s: int = 90) -> bool:
    """Start YAEL if nothing answers on ``port`` and wait until it does. True when it is up."""
    import time
    if running(port):
        return True
    start(log_path, port)
    for _ in range(wait_s):
        time.sleep(1)
        if running(port):
            return True
    return False
