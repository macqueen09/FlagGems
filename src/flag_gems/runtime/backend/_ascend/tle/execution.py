# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Explicit device launch and per-process specialization cache for Ascend TLE."""

import hashlib
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import RLock

import torch

_CACHE = {}
_LOCK = RLock()
_ACTIVE = ContextVar("flaggems_tle", default=None)
_OBSERVATIONS = ContextVar("flaggems_tle_observations", default=None)
_COUNTERS = Counter()
_ROOTS = {}


def mode():
    value = _ACTIVE.get()
    if value is None:
        value = os.environ.get("FLAGGEMS_TLE_ROUTE", "off")
    if value not in ("off", "tle", "agent"):
        raise ValueError("FLAGGEMS_TLE_ROUTE must be off, tle or agent")
    return value


@contextmanager
def use(route):
    """Select an implementation within one calling context."""
    token = _ACTIVE.set(route)
    try:
        mode()
        yield
    finally:
        _ACTIVE.reset(token)


@contextmanager
def observe_launches():
    """Collect successful Agent launches in this context, including cache hits."""
    events = []
    token = _OBSERVATIONS.set(events)
    try:
        yield events
    finally:
        _OBSERVATIONS.reset(token)


def stats():
    with _LOCK:
        return dict(_COUNTERS)


def _count(event):
    with _LOCK:
        _COUNTERS[event] += 1


def triton_type(dtype):
    mapping = {
        torch.float64: "fp64",
        torch.float32: "fp32",
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
        torch.int32: "i32",
        torch.int64: "i64",
        torch.int16: "i16",
        torch.int8: "i8",
        torch.uint8: "u8",
    }
    for attr, ty in (("float8_e4m3fn", "fp8e4nv"), ("float8_e5m2", "fp8e5")):
        if hasattr(torch, attr):
            mapping[getattr(torch, attr)] = ty
    if dtype not in mapping:
        raise TypeError(f"the Agent IR pointer ABI does not support {dtype}")
    return mapping[dtype]


def _cache_dir():
    requested = os.environ.get("FLAGGEMS_TLE_CACHE")
    if requested is not None:
        Path(requested).mkdir(parents=True, exist_ok=True)
    key = (os.getpid(), requested)
    if key not in _ROOTS:
        # Never load a user-supplied .so or a stale library from an old process.
        _ROOTS[key] = Path(tempfile.mkdtemp(prefix="gems-tle-", dir=requested))
    return _ROOTS[key]


def _key(value):
    if isinstance(value, dict):
        return tuple((k, _key(v)) for k, v in value.items())
    if hasattr(value, "cache_key"):
        return str(value.cache_key)
    return repr(value)


def check_device(tensors):
    if not tensors:
        raise ValueError("missing tensor operands")
    device = tensors[0].device
    if device.type != "npu" or device.index != torch.npu.current_device():
        raise ValueError("an active Ascend NPU is required")
    if any(v.device != device for v in tensors):
        raise ValueError("all operands must share a device")
    return device.index


def bind(compiled, tensors):
    # TTIR integers are signless. Keep uint8 throughout the Triton frontend
    # so extui/cmpui/divui are selected, then bind identical byte storage.
    invoke = compiled.bind(
        [v.view(torch.int8) if v.dtype == torch.uint8 else v for v in tensors]
    )
    if _OBSERVATIONS.get() is None:
        return invoke

    def record():
        invoke()
        events = _OBSERVATIONS.get()
        if events is not None:
            events.append(compiled._flag_gems_origin)

    return record


def launch(spec, tensors, blocks, *, partial=False):
    """Run exactly the requested route; unsupported schedules are errors."""
    kernel, signature, constants = spec
    route = mode()
    check_device(tensors)
    if len(tensors) != len(signature):
        raise ValueError("kernel ABI argument count mismatch")
    if route == "tle":
        bound = dict(zip(signature, tensors))
        kernel[(blocks,)](**bound, **constants, tle_precise_math=True)
        _count("tle_launch")
        return
    if route != "agent":
        raise ValueError("a direct TLE launch requires an explicit route")
    compiled = specialization(
        kernel, signature, constants, tensors, blocks, scalars={} if partial else None
    )
    if partial:
        tensors = [tensors[i] for i in compiled.argument_indices]
    bind(compiled, tensors)()
    _count("agent_launch")


def specialization(
    kernel,
    signature,
    constants,
    tensors,
    blocks,
    *,
    scalars=None,
    options=None,
    descriptor=None,
    storage_offsets=None,
):
    """Each compiled program owns one exact shape, grid and scalar binding."""
    current = check_device(tensors)
    shapes = tuple(tuple(x.shape) for x in tensors)
    aliases = None
    if scalars is not None:
        # The cache key depends on the alias pattern, never the addresses.
        owners = {}
        # Empty metadata arrays may share a null data pointer. They are
        # independent arguments until specialization removes them.
        layout = [
            (v.data_ptr(), v.dtype, shape) if v.numel() else (i,)
            for i, (v, shape) in enumerate(zip(tensors, shapes))
        ]
        indices = tuple(owners.setdefault(k, i) for i, k in enumerate(layout))
        if len(owners) != len(tensors):
            aliases = indices
    with _LOCK:
        root = _cache_dir()
        key = (
            root,
            current,
            torch.npu.get_device_name(current),
            _key(kernel),
            _key(signature),
            _key(constants),
            shapes,
            blocks,
            _key(scalars),
            _key(options),
            _key(descriptor),
            aliases,
            storage_offsets,
        )
        if key not in _CACHE:
            if getattr(torch.npu, "is_current_stream_capturing", lambda: False)():
                raise RuntimeError("warm up this specialization before graph capture")
            from triton.experimental.tle.agent.front import compile_agent

            digest = hashlib.sha256(repr(key).encode("utf8")).hexdigest()
            folder = Path(tempfile.mkdtemp(prefix=digest[:16] + "-", dir=root))
            _CACHE[key] = compile_agent(
                kernel,
                signature,
                constants,
                shapes=shapes,
                blocks=blocks,
                folder=folder,
                scalars=scalars,
                aliases=aliases,
                options=options,
                stage_memory=scalars is not None,
                checked_indices=scalars is not None,
                descriptor=descriptor,
                storage_offsets=storage_offsets,
            )
            _CACHE[key]._flag_gems_origin = (folder, kernel, constants.get("BODY"))
            _count("agent_build")
        else:
            _count("agent_cache_hit")
        return _CACHE[key]


def chunks(n, block, limit=48):
    """Aligned slices keep the physical AIV launch in the supported range."""
    if n < 0 or block <= 0 or block % 32 or not 1 <= limit <= 48:
        raise ValueError("invalid chunk geometry")
    step = block * limit
    for offset in range(0, n, step):
        count = min(step, n - offset)
        yield offset, count, (count + block - 1) // block
