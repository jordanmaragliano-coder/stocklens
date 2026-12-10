"""reload_guard: recover from stale modules after a deploy (old data.py still in sys.modules)."""

import os
import sys
import types

import pytest
from streamlit.testing.v1 import AppTest

import reload_guard as rg
from conftest import APP_PATH, ROOT


@pytest.fixture
def app_dir(tmp_path):
    for rel in ["data.py", "ai.py", "views/__init__.py", "views/stock.py", "tests/test_x.py",
                ".venv/lib/site-packages/pandas/__init__.py", "views/deep/nested.py", "notes.txt"]:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n")
    return tmp_path


def mod(name, path):
    m = types.ModuleType(name)
    m.__file__ = str(path)
    return m


def fake_modules(app_dir):
    return {
        "data": mod("data", app_dir / "data.py"),
        "ai": mod("ai", app_dir / "ai.py"),
        "views": mod("views", app_dir / "views/__init__.py"),
        "views.stock": mod("views.stock", app_dir / "views/stock.py"),
        "test_x": mod("test_x", app_dir / "tests/test_x.py"),                       # tests: never ours
        "pandas": mod("pandas", app_dir / ".venv/lib/site-packages/pandas/__init__.py"),  # venv inside app dir
        "views.deep.nested": mod("views.deep.nested", app_dir / "views/deep/nested.py"),
        "__main__": mod("__main__", app_dir / "data.py"),                            # the main script itself
        "os": os,
        "builtin_like": types.ModuleType("builtin_like"),                            # no __file__
    }


def set_mtime(path, t):
    os.utime(path, (t, t))


def test_local_modules_only_app_files_and_views(app_dir):
    ours = rg.local_modules(str(app_dir), fake_modules(app_dir))
    assert sorted(ours) == ["ai", "data", "views", "views.stock"]


def test_stale_module_loaded_before_the_guard_existed_purges_all_ours(app_dir):
    """The Cloud case: old modules (no stamp) loaded at process start, then a push rewrote data.py."""
    modules = fake_modules(app_dir)
    for f in ["data.py", "ai.py", "views/__init__.py", "views/stock.py"]:
        set_mtime(app_dir / f, 1000)
    set_mtime(app_dir / "data.py", 3000)                      # pulled after the process started at 2000
    purged = rg.purge_stale_local_modules(str(app_dir), modules, process_start=2000)
    assert purged == ["ai", "data", "views", "views.stock"]   # all ours, so old and new never mix
    assert {"test_x", "pandas", "os", "__main__", "views.deep.nested"} <= set(modules)
    assert not {"data", "ai", "views", "views.stock"} & set(modules)


def test_nothing_changed_since_process_start_purges_nothing(app_dir):
    modules = fake_modules(app_dir)
    for f in ["data.py", "ai.py", "views/__init__.py", "views/stock.py"]:
        set_mtime(app_dir / f, 1000)
    assert rg.purge_stale_local_modules(str(app_dir), modules, process_start=2000) == []
    assert "data" in modules


def test_stamp_prevents_repeated_purges_and_detects_later_changes(app_dir):
    modules = fake_modules(app_dir)
    for f in ["data.py", "ai.py", "views/__init__.py", "views/stock.py"]:
        set_mtime(app_dir / f, 3000)                          # all newer than process start...
    rg.stamp_local_modules(str(app_dir), modules, now=4000)   # ...but (re)loaded at 4000
    assert all(getattr(modules[n], rg.STAMP) == 4000 for n in ["data", "ai", "views", "views.stock"])
    assert not hasattr(modules["pandas"], rg.STAMP) and not hasattr(modules["test_x"], rg.STAMP)
    assert rg.purge_stale_local_modules(str(app_dir), modules, process_start=2000) == []   # no purge loop
    set_mtime(app_dir / "views/stock.py", 5000)               # the next push
    assert "views.stock" in rg.purge_stale_local_modules(str(app_dir), modules, process_start=2000)


def test_stamp_does_not_overwrite_existing_stamp(app_dir):
    modules = fake_modules(app_dir)
    setattr(modules["data"], rg.STAMP, 123)
    rg.stamp_local_modules(str(app_dir), modules, now=999)
    assert getattr(modules["data"], rg.STAMP) == 123 and getattr(modules["ai"], rg.STAMP) == 999


def test_unknown_process_start_and_no_stamp_is_left_alone(app_dir, monkeypatch):
    """macOS/Windows (no /proc): without a stamp we can't tell, so do nothing (local dev reloads on its own)."""
    monkeypatch.setattr(rg, "process_start_time", lambda: None)
    modules = fake_modules(app_dir)
    set_mtime(app_dir / "data.py", 9e9)
    assert rg.purge_stale_local_modules(str(app_dir), modules) == []
    assert "data" in modules


def test_errors_never_raise(app_dir):
    modules = fake_modules(app_dir)
    os.remove(app_dir / "data.py")                            # stat() fails
    assert rg.purge_stale_local_modules(str(app_dir), modules, process_start=2000) == []
    rg.stamp_local_modules(str(app_dir), None)                # real sys.modules, harmless


def test_process_start_time_is_in_the_past():
    start = rg.process_start_time()
    if start is None:
        pytest.skip("no /proc on this platform")
    import time
    assert start <= time.time() and start > time.time() - 30 * 24 * 3600


def test_normal_app_run_does_not_purge_patched_modules(no_key):
    """Under the test suite nothing is stale, so the monkeypatched modules (fake yfinance) must survive."""
    import data
    before = sys.modules["data"]
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["ticker"] = "AAPL"
    at.run()
    assert not at.exception
    assert sys.modules["data"] is before is data
    assert getattr(data, rg.STAMP, None) is not None          # stamped after the run
    assert {"data", "ai", "views.stock"} <= set(rg.local_modules(str(ROOT)))
