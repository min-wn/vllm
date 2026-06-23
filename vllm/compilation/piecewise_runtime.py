# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx


@dataclass
class PiecewiseRuntimeHandle:
    split_gm: fx.GraphModule
    piecewise_graphs: list[Any]
    optimized_call: Callable[..., Any]
    sym_tensor_indices: list[int] = field(default_factory=list)
    input_buffers: list[torch.Tensor] = field(default_factory=list)
    cudagraph_copy_inputs: bool = False


@dataclass
class PiecewiseRuntimeCall:
    handle: PiecewiseRuntimeHandle
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


class PiecewiseRuntimeArgsCaptured(RuntimeError):
    """Raised to stop an OptimizedModule after its compiled args are captured."""


class PiecewiseRuntimeArgCapture:

    def __init__(self) -> None:
        self.calls: list[PiecewiseRuntimeCall] = []

    def record(self, fn: Any, args: tuple[Any, ...],
               kwargs: dict[str, Any]) -> None:
        handle = get_piecewise_runtime_handle(fn)
        if handle is None:
            raise RuntimeError(
                "Cannot capture piecewise runtime args: compiled callable "
                "does not carry a PiecewiseRuntimeHandle")
        self.calls.append(PiecewiseRuntimeCall(handle, args, dict(kwargs)))


_capture_local = threading.local()


def _get_active_capture() -> PiecewiseRuntimeArgCapture | None:
    return getattr(_capture_local, "value", None)


@contextmanager
def capture_piecewise_runtime_args():
    prev_capture = _get_active_capture()
    capture = PiecewiseRuntimeArgCapture()
    _capture_local.value = capture
    try:
        yield capture
    finally:
        _capture_local.value = prev_capture


def maybe_capture_piecewise_runtime_args(fn: Any, args: tuple[Any, ...],
                                         kwargs: dict[str, Any]) -> None:
    capture = _get_active_capture()
    if capture is None:
        return
    capture.record(fn, args, kwargs)
    raise PiecewiseRuntimeArgsCaptured()


def attach_piecewise_runtime_handle(obj: Any,
                                    handle: PiecewiseRuntimeHandle) -> None:
    try:
        setattr(obj, "piecewise_runtime_handle", handle)
    except Exception:
        pass


def get_piecewise_runtime_handle(obj: Any,
                                 *,
                                 _seen: set[int] | None = None
                                 ) -> PiecewiseRuntimeHandle | None:
    if obj is None:
        return None
    if _seen is None:
        _seen = set()
    obj_id = id(obj)
    if obj_id in _seen:
        return None
    _seen.add(obj_id)

    handle = getattr(obj, "piecewise_runtime_handle", None)
    if isinstance(handle, PiecewiseRuntimeHandle):
        return handle

    for attr in (
            "optimized_call",
            "runnable",
            "_orig_mod",
            "_torchdynamo_orig_callable",
            "module",
            "model",
    ):
        try:
            child = getattr(obj, attr)
        except Exception:
            continue
        handle = get_piecewise_runtime_handle(child, _seen=_seen)
        if handle is not None:
            return handle

    return None
