"""Recover from stale modules after a deploy, without a manual reboot.

Streamlit re-executes app.py on every rerun, but Python keeps already-imported modules (data, ai, views.stock, ...)
in sys.modules. If the host pulls new code into a running process (Streamlit Cloud after a push) and those modules
aren't reloaded, the new app.py runs against OLD modules, e.g.
    ImportError: cannot import name 'load_recommendations' from 'data'

app.py calls purge_stale_local_modules() before importing our modules: if any of OUR files changed on disk since it
was loaded, ALL our modules are dropped from sys.modules (a mix of old and new modules is what breaks), so the
imports that follow load the current code. Then stamp_local_modules() records when they were loaded.

Only files in the app directory itself and in views/ count as "ours": never the virtualenv, site-packages or tests.
Everything is wrapped so this can never break the app: on any error it simply does nothing.
"""

from __future__ import annotations

import os
import sys
import time

STAMP = "__stocklens_loaded_at__"
LOCAL_PACKAGES = ("views",)


def process_start_time() -> float | None:
    """When this process started (Linux, e.g. Streamlit Cloud). None elsewhere, then only stamps are used."""
    try:
        with open("/proc/self/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        start_ticks = int(fields[19])  # field 22 of /proc/<pid>/stat: start time in clock ticks after boot
        with open("/proc/stat") as f:
            boot = next(int(line.split()[1]) for line in f if line.startswith("btime"))
        return boot + start_ticks / os.sysconf("SC_CLK_TCK")
    except Exception:  # noqa: BLE001 - not Linux / no /proc
        return None


def _is_local(path: str | None, app_dir: str) -> bool:
    if not path:
        return False
    rel = os.path.relpath(os.path.abspath(path), app_dir)
    parts = rel.split(os.sep)
    if parts[0] == ".." or not rel.endswith(".py"):
        return False
    return len(parts) == 1 or (len(parts) == 2 and parts[0] in LOCAL_PACKAGES)


def local_modules(app_dir: str, modules: dict | None = None) -> dict:
    """Our own loaded modules (name -> module), excluding the main script itself."""
    modules = sys.modules if modules is None else modules
    app_dir = os.path.abspath(app_dir)
    return {
        name: m for name, m in list(modules.items())
        if name != "__main__" and name != __name__ and _is_local(getattr(m, "__file__", None), app_dir)
    }


def purge_stale_local_modules(app_dir: str, modules: dict | None = None,
                              process_start: float | None = None) -> list[str]:
    """Drop all our modules from sys.modules if any of their files changed since it was loaded.

    A module's load time is its stamp, or (for modules loaded before this guard existed) the process start.
    Returns the purged module names ([] if nothing was stale). Never raises.
    """
    modules = sys.modules if modules is None else modules
    try:
        ours = local_modules(app_dir, modules)
        if process_start is None:
            process_start = process_start_time()
        stale = False
        for m in ours.values():
            loaded_at = getattr(m, STAMP, process_start)
            if loaded_at is not None and os.stat(m.__file__).st_mtime > loaded_at:
                stale = True
                break
        if not stale:
            return []
        for name in ours:
            modules.pop(name, None)
        return sorted(ours)
    except Exception:  # noqa: BLE001 - never break the app over this
        return []


def stamp_local_modules(app_dir: str, modules: dict | None = None, now: float | None = None) -> None:
    """Record the load time on our modules that don't have one yet (i.e. were just (re)imported)."""
    try:
        now = time.time() if now is None else now
        for m in local_modules(app_dir, modules).values():
            if getattr(m, STAMP, None) is None:
                setattr(m, STAMP, now)
    except Exception:  # noqa: BLE001
        pass
