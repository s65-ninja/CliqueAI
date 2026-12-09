"""Build the C++ max-clique shared library.

Uses zig c++ when available (works without MSVC on Windows):

    python -m CliqueAI.clique_algorithms.native.build_native
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "max_clique_capi.cpp"
REPO = HERE.parents[2]
# Optional repo-local toolchain: pip install --target .tools/zig ziglang
LOCAL_TOOLS = REPO / ".tools"


def _zig_cxx() -> list[str] | None:
    local = LOCAL_TOOLS / "zig" / "ziglang" / ("zig.exe" if os.name == "nt" else "zig")
    if local.exists():
        return [str(local), "c++"]
    try:
        import ziglang  # type: ignore
    except ImportError:
        zig = shutil.which("zig")
        if not zig:
            return None
        return [zig, "c++"]
    zig_exe = Path(ziglang.__file__).resolve().parent / ("zig.exe" if os.name == "nt" else "zig")
    if not zig_exe.exists():
        return None
    return [str(zig_exe), "c++"]


def _system_cxx() -> list[str] | None:
    for name in ("g++", "clang++", "c++"):
        path = shutil.which(name)
        if path:
            return [path]
    return None


def library_name() -> str:
    if sys.platform == "win32":
        return "cliqueai_max_clique.dll"
    if sys.platform == "darwin":
        return "libcliqueai_max_clique.dylib"
    return "libcliqueai_max_clique.so"


def library_path() -> Path:
    return HERE / library_name()


def build() -> Path:
    cxx = _zig_cxx() or _system_cxx()
    if cxx is None:
        raise SystemExit(
            "No C++ compiler found. Install one of: pip install ziglang, or g++/clang++/MSVC."
        )
    out = library_path()
    cmd = [
        *cxx,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        str(SRC),
        "-o",
        str(out),
    ]
    if sys.platform == "win32" and cxx[0].endswith("zig.exe"):
        # zig c++ on windows
        cmd = [
            cxx[0],
            "c++",
            "-O3",
            "-DNDEBUG",
            "-std=c++17",
            "-shared",
            str(SRC),
            "-o",
            str(out),
        ]
    env = dict(os.environ)
    if "zig" in Path(cxx[0]).name:
        # Keep zig's caches inside the repo instead of the user profile.
        cache = LOCAL_TOOLS / "zig-cache"
        env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(cache / "global"))
        env.setdefault("ZIG_LOCAL_CACHE_DIR", str(cache / "local"))
    print("running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(HERE), env=env)
    print("built", out)
    return out


def main() -> None:
    build()


if __name__ == "__main__":
    main()
