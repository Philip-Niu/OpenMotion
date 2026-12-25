"""Optional external-benchmark adapters.

Importing this package must not import gymnasium, MuJoCo, Torch or any external
benchmark. Each adapter imports its dependencies lazily inside the backend.
"""
from . import base, humanoidbench, locomujoco

__all__ = ['base', 'humanoidbench', 'locomujoco']
