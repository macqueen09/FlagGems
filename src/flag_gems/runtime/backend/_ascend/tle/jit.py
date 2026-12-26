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

"""Route existing FlagGems JIT entries through the Ascend typed front end."""

import torch

from flag_gems.utils.tensor_wrapper import StridedBuffer

from .execution import _count, bind, mode, specialization
from .generated import is_generated
from .launch_policy import physical_parameters, specialize_tiles, word_window


class Replay:
    """LibEntry may reuse a launch plan for different scalar values and shapes.

    Retain only the original kernel and compiler options. Re-bind all operands
    on every invocation, including the cached positional binding fast path.
    """

    def __init__(self, fn, options):
        self.fn = fn
        self.options = dict(options)

    def __getitem__(self, grid):
        def launch(*args, stream=None):
            # Some direct launchers pass the current stream explicitly. The
            # Agent runtime binds to the active stream on each invocation.
            if stream is not None:
                from triton.runtime import driver

                active = driver.active
                if stream != active.get_current_stream(active.get_current_device()):
                    raise ValueError("the cached launch requires the active NPU stream")
            return self.fn.run(*args, grid=grid, warmup=False, **self.options)

        return launch


def _tensor(raw):
    if isinstance(raw, torch.Tensor):
        view = StridedBuffer(raw)
    elif isinstance(raw, StridedBuffer):
        view = raw
    else:
        raise TypeError("Agent IR requires bounded tensor storage for each pointer")
    tensor = view.unwrap()
    size = view.element_size()
    offset = tensor.storage_offset() * tensor.element_size()
    capacity = tensor.untyped_storage().nbytes()
    if offset % size or capacity % size:
        raise ValueError("storage is not aligned to the requested element type")
    first, end, origin = word_window(
        view.shape, view.stride(), offset // size + view.offset, capacity // size
    )
    if view.dtype != tensor.dtype:
        if tensor.is_conj() or tensor.is_neg():
            raise ValueError("cannot reinterpret a lazy conjugate or negative view")
        # StridedBuffer offsets are in target words. Reinterpret only after
        # exposing a flat base so Torch need not infer new multidimensional
        # strides or copy any bytes.
        tensor = tensor.as_strided(
            (capacity // tensor.element_size(),), (1,), storage_offset=0
        ).view(view.dtype)
    physical = tensor.as_strided((end - first,), (1,), storage_offset=first)
    if end > first and physical.data_ptr() + origin * size != view.data_ptr():
        raise ValueError("view origin changed")
    return physical, origin


def _leaves(ty, value):
    # Match the depth-first argument order of Triton's ASTSource. Keep
    # the original nested signature and constexpr paths for compilation.
    if isinstance(ty, (list, tuple)):
        if not isinstance(value, (list, tuple)) or len(ty) != len(value):
            raise TypeError("nested JIT argument differs from its signature")
        for child, item in zip(ty, value):
            yield from _leaves(child, item)
    elif not isinstance(ty, str):
        raise TypeError("unsupported JIT parameter type")
    elif ty != "constexpr":
        yield ty, value


def _storage_view(tensor, preserve):
    """Bind aligned physical storage and retain the logical origin in elements."""
    if not tensor.numel():
        return tensor, 0
    base = tensor.storage_offset()
    if preserve:
        # Storage-preserving kernels copy padding and both unused ends too.
        first = 0
        n = tensor.untyped_storage().nbytes() // tensor.element_size()
    else:
        # Limit staging to the minimum aligned prefix and the accessed span.
        misalignment = tensor.data_ptr() % 32
        if not misalignment:
            return tensor, 0
        first = base - misalignment // tensor.element_size()
        n = base - first + tensor.numel()
    if first < 0:
        raise ValueError("view has no aligned origin within its storage")
    backing = tensor.as_strided((n,), (1,), storage_offset=first)
    if backing.data_ptr() % 32:
        raise ValueError("unaligned storage base")
    return backing, base - first


def _arguments(signature, bound, physical):
    leaves = (
        (name, *pair)
        for name, ty in signature.items()
        for pair in _leaves(ty, bound[name])
    )
    scalars, tensors, offsets = {}, [], []
    for raw_index, (name, ty, value) in enumerate(leaves):
        if ty.startswith("*"):
            span, origin = _tensor(value)
            data, start = _storage_view(span, name in physical)
            tensors.append(data)
            offsets.append(start + origin)
        else:
            scalars[raw_index] = value
    return scalars, tensors, tuple(offsets) if any(offsets) else None


def adapt(fn, grid, warmup, args, kwargs, backend, binder):
    """Use the stock JIT binder. Never intercept other packages or TLE's own kernels."""
    module = fn.module or ""
    route = mode()
    if route == "off" or module.startswith(
        ("flag_gems.runtime.backend._ascend.tle.", "_ascend.tle.")
    ):
        return NotImplemented
    generated = not module.startswith(("flag_gems.", "_ascend."))
    if generated and not is_generated(fn):
        return NotImplemented
    if route == "tle":
        kwargs.update(tle_stage_memory=True, tle_precise_math=True)
        _count("tle_jit_requested")
        return NotImplemented
    bound, spec, options = binder(*args, **kwargs)
    symbol = fn.fn.__name__
    dims = tuple(grid(bound) if callable(grid) else grid)
    if not 1 <= len(dims) <= 3:
        raise ValueError("expected a 1-D, 2-D or 3-D launch")
    dims += (1,) * (3 - len(dims))
    dims = specialize_tiles(module, symbol, bound, dims, generated)
    _, signature, constants, _ = fn._pack_args(backend, kwargs, bound, spec, options)
    physical = physical_parameters(module, symbol, bound)
    scalars, tensors, offsets = _arguments(signature, bound, physical)
    compiled = specialization(
        fn,
        signature,
        constants,
        tensors,
        dims,
        scalars=scalars,
        options=options,
        storage_offsets=offsets,
    )
    missing = object()
    for (name, _), (value, namespace) in fn.used_global_vals.items():
        if namespace.get(name, missing) != value:
            raise RuntimeError(f"global {name} changed after JIT specialization")
    if not warmup:
        bind(compiled, [tensors[i] for i in compiled.argument_indices])()
        _count("agent_launch")
    return Replay(fn, options)
