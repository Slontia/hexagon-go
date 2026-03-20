"""
Build the optional hexgo_native extension (C++20 MCTS).

  pip install pybind11
  python setup.py build_ext --inplace

Produces hexgo_native*.so in the project root (importable when cwd is on sys.path).
"""

from __future__ import annotations

from setuptools import setup

try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "pybind11 is required to build the native module. Install with: pip install pybind11"
    ) from e

ext_modules = [
    Pybind11Extension(
        "hexgo_native",
        ["native/hexgo_native.cpp"],
        cxx_std=20,
        include_dirs=[],
    ),
]

setup(
    name="hexagon_go_native",
    version="0.1.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
