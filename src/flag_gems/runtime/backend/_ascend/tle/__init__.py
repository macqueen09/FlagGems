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

"""Opt-in Ascend TLE specialization. Imported only when explicitly requested."""

from functools import wraps

from .execution import mode, stats, use

__all__ = ["install", "mode", "stats", "use"]


def _route(default, implementation):
    @wraps(default)
    def dispatch(*args, **kwargs):
        fn = default if mode() == "off" else implementation
        return fn(*args, **kwargs)

    dispatch._tle_implementation = implementation
    return dispatch


def install(registry, generic):
    """Select TLE before constructing the actual ATen registration table."""
    from importlib import import_module

    from triton.runtime import JITFunction

    from flag_gems.ops import div as division
    from flag_gems.utils.libentry import LibEntry
    from flag_gems.utils.pointwise_dynamic import PointwiseDynamicFunction

    from . import (
        arithmetic,
        backward,
        composite,
        contraction,
        descriptors,
        diagonal,
        foreach,
        fractional,
        histogram,
        indexed,
        metadata,
        norms,
        numeric_ops,
        pooling,
        rows,
        scaled,
        selection,
        sobol,
        spatial,
        special,
        unary,
    )
    from .jit import adapt
    from .optimizer import step
    from .pointwise import execute

    if mode() == "off":
        return
    if PointwiseDynamicFunction.backend_executor not in (None, execute):
        raise RuntimeError("another pointwise backend is already active")
    if not hasattr(JITFunction, "launch_adapter"):
        raise RuntimeError("Ascend TLE requires a matching FlagTree Ascend JIT runtime")
    if JITFunction.launch_adapter not in (
        None,
        adapt,
    ) or LibEntry.backend_cache_token not in (None, mode):
        raise RuntimeError("another kernel launch adapter is already active")
    JITFunction.launch_adapter = adapt
    LibEntry.backend_cache_token = mode
    PointwiseDynamicFunction.backend_executor = execute
    import_module("flag_gems.ops._fused_sgd_").backend_step = step
    # The Ascend fast paths for these operations bypass the generic scalar
    # bodies. Reuse the public generic wrappers and their promotion rules.
    names = (
        "add",
        "add_",
        "sub",
        "sub_",
        "abs",
        "log",
        "exp",
        "neg",
        "relu",
        "sigmoid",
        "sqrt",
        "rsqrt",
        "silu",
        "tanh",
        "sin",
        "cos",
        "addcmul",
        "addcdiv",
        "addcdiv_",
        "masked_fill",
        "masked_fill_",
        "erf",
        "gelu",
        "floor",
        "ceil",
        "bitwise_or_scalar_",
        "bitwise_or_tensor_",
        "eq_scalar_",
        "ge_scalar",
        "le_scalar",
        "floor_divide",
        "floor_divide_",
        "logaddexp_out",
        "nan_to_num_",
        "rad2deg_",
        "cosh_out",
        "erfinv_",
        "trunc",
        "trunc_",
    )
    for name in names:
        fn = getattr(generic, name, None)
        if fn is not None and name in registry and fn is not registry[name]:
            registry[name] = _route(registry[name], fn)
    replacements = dict(
        rows.implementations(),
        set_default=metadata.set_default,
        resize_as_=metadata.resize_as_,
        _indices=metadata._indices,
        _nested_view_from_buffer=metadata._nested_view_from_buffer,
        _nested_view_from_buffer_copy=metadata._nested_view_from_buffer_copy,
        block_diag=descriptors.block_diag,
        diagflat=diagonal.diagflat,
        cat=composite.cat,
        cat_out=composite.cat,
        vstack=composite.vstack,
        linalg_matrix_norm=norms.linalg_matrix_norm,
        linalg_matrix_norm_out=norms.linalg_matrix_norm,
        linalg_norm=norms.linalg_norm,
        bernoulli_=composite.bernoulli_,
        _sobol_engine_scramble_=sobol._sobol_engine_scramble_,
        binary_cross_entropy_with_logits=composite.binary_cross_entropy_with_logits,
        _fused_rms_norm=composite.fused_rms_norm,
        soft_margin_loss_backward=composite.soft_margin_loss_backward,
        normed_cumsum=composite.normed_cumsum,
        euclidean_dist_backward=composite.euclidean_dist_backward,
        scaled_grouped_mm=scaled.scaled_grouped_mm,
        mode=histogram.mode,
        igamma_=special.igamma_,
        igammac_=special.igammac_,
        igammac_out=special.igammac_out,
        special_gammaincc=special.special_gammaincc,
        mul=arithmetic.mul,
        mul_=arithmetic.mul_,
        polar=arithmetic.polar,
        true_divide=division.true_divide,
        true_divide_=division.true_divide_,
        true_divide_out=division.true_divide_out,
    )
    replacements.update(numeric_ops.implementations())
    replacements.update(selection.implementations())
    replacements.update(contraction.implementations())
    replacements.update(spatial.implementations())
    replacements.update(pooling.implementations())
    replacements.update(fractional.implementations())
    replacements.update(arithmetic.integer_ops())
    replacements.update(unary.implementations())
    replacements["atan2_"] = generic.arctan2_
    replacements.update(indexed.implementations())
    replacements.update(backward.implementations())
    replacements.update(foreach.implementations(registry, unary.implementations()))
    # This version of FlagGems has a catalog record but no default implementation.
    if "einsum" not in registry:
        registry["einsum"] = contraction.einsum
    else:
        replacements["einsum"] = contraction.einsum
    for name, fn in replacements.items():
        if name in registry:
            registry[name] = _route(registry[name], fn)
