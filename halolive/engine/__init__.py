# SPDX-License-Identifier: Apache-2.0
"""Engine backends. `mock` and `cpu` synthesize media. `rocm` is an untested skeleton."""

from halolive.engine.backends import CpuBackend, MockBackend, RocmBackend, open_backend
from halolive.engine.interface import (
    FRAME_BYTES,
    FRAME_H,
    FRAME_W,
    BackendNotReady,
    EngineError,
    pack_sal1,
    unpack_sal1,
)

__all__ = [
    "FRAME_BYTES",
    "FRAME_H",
    "FRAME_W",
    "BackendNotReady",
    "CpuBackend",
    "EngineError",
    "MockBackend",
    "RocmBackend",
    "open_backend",
    "pack_sal1",
    "unpack_sal1",
]
