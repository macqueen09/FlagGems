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

"""FP32 accumulation and per-group scale epilogues for scaled grouped GEMM."""

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.ops.scaled_grouped_mm import (
    BIAS_GROUPED,
    _check_dims,
    _decode_e4m3,
    _default_out_dtype,
    _is_float8_dtype,
    _normalize_bias,
    _normalize_scale,
    _resolve_shapes,
)

from .contraction import _FLOATS, _batch, _ends
from .execution import check_device, chunks, launch, triton_type
from .rows import independent, output_copy, packed


@triton.jit
def _unpack(
    src, dst, N: tl.constexpr, B: tl.constexpr, E4: tl.constexpr, FNUZ: tl.constexpr
):
    lane = tl.program_id(0) * B + tl.arange(0, B)
    bits = tle.dsa.load(src + lane, lane < N, 0)
    if E4:
        value = _decode_e4m3(bits, FNUZ)
        if not FNUZ:
            # Triton's subtraction from +0 can erase the sign of -0.
            payload = value.to(tl.int16, bitcast=True)
            signed = tl.where(bits == 128, -32768, payload)
            value = signed.to(tl.int16).to(tl.float16, bitcast=True)
    else:
        word = bits.to(tl.int32)
        if FNUZ:
            # E5M2FNUZ uses a bias of 16 and 0x80 as the only NaN.
            exponent = (word >> 2) & 31
            mantissa = (word & 3).to(tl.float32)
            power = ((exponent + 111) << 23).to(tl.float32, bitcast=True)
            magnitude = tl.where(
                exponent == 0, mantissa / 131072.0, power * (1.0 + mantissa * 0.25)
            )
            data = tl.where((word & 128) != 0, -magnitude, magnitude)
            value = tl.where(word == 128, float("nan"), data).to(tl.float16)
        else:
            # The high byte of IEEE binary16 has the same exponent bias,
            # zero, NaN and infinity encodings as E5M2.
            value = (word << 8).to(tl.int16).to(tl.float16, bitcast=True)
    tle.dsa.store(dst + lane, value, lane < N)


def _widen(tensor):
    if tensor.dtype in _FLOATS:
        return tensor
    if not _is_float8_dtype(tensor.dtype):
        raise TypeError("expected FP8, FP16, BF16 or FP32 matrices")
    data = packed(tensor.view(torch.uint8))
    out = torch.empty(data.numel(), dtype=torch.float16, device=tensor.device)
    for start, length, blocks in chunks(data.numel(), 32):
        cfg = dict(
            N=length,
            B=32,
            E4="e4m3" in str(tensor.dtype),
            FNUZ=str(tensor.dtype).endswith("fnuz"),
        )
        args = [v.narrow(0, start, length) for v in (data, out)]
        launch((_unpack, dict(src="*u8", dst="*fp16"), cfg), args, blocks)
    return out.view(tensor.shape)


@triton.jit
def _scale_product(
    x,
    rows,
    cols,
    bias,
    out,
    OFFSET: tl.constexpr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    B: tl.constexpr,
):
    lane = tl.program_id(0) * B + tl.arange(0, B)
    at = OFFSET + lane
    valid = lane < N
    value = tle.dsa.load(x + lane, valid, 0.0)
    sr = tle.dsa.load(rows + at // WIDTH, valid, 0.0)
    sc = tle.dsa.load(cols + at % WIDTH, valid, 0.0)
    result = value * sr * sc
    if bias is not None:
        result += tle.dsa.load(bias + at % WIDTH, valid, 0.0).to(tl.float32)
    tle.dsa.store(out + lane, result, valid)


def _finish(product, rows, cols, bias, dtype):
    # Broadcast the two scale vectors in the device epilogue. No expanded
    # M x N copies or intermediate rounding of the FP32 product are needed.
    x = packed(product)
    sr = independent(packed(rows), [x])
    sc = independent(packed(cols), [x, sr])
    result = torch.empty(x.numel(), device=x.device, dtype=dtype)
    args = [sr, sc]
    signature = dict(x="*fp32", rows="*fp32", cols="*fp32")
    config = dict(WIDTH=product.shape[1], B=32)
    if bias is None:
        config["bias"] = None
    else:
        args.append(independent(packed(bias), [x, sr, sc]))
        signature["bias"] = "*" + triton_type(bias.dtype)
    signature["out"] = "*" + triton_type(dtype)
    for start, length, blocks in chunks(x.numel(), 32):
        cfg = dict(config, OFFSET=start, N=length)
        tensors = [x.narrow(0, start, length), *args, result.narrow(0, start, length)]
        launch((_scale_product, signature, cfg), tensors, blocks, partial=True)
    return result.view(product.shape)


def scaled_grouped_mm(
    self,
    mat2,
    scale_a,
    scale_b,
    offs=None,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
):
    """Partition by validated cumulative ends. Round only after adding bias."""
    if scale_result is not None:
        raise RuntimeError("scale_result is not supported for scaled_grouped_mm")
    check_device(
        [v for v in (self, mat2, scale_a, scale_b, offs, bias) if v is not None]
    )
    _check_dims(self, mat2)
    a2, b2, groups, m, n, k, shape, offs = _resolve_shapes(self, mat2, offs)
    dtype = out_dtype or _default_out_dtype(self.dtype)
    if dtype not in _FLOATS or (bias is not None and bias.dtype not in _FLOATS):
        raise TypeError("expected FP16, BF16 or FP32 outputs and biases")
    factors = dict(num_groups=groups, scale_multiplier=groups if a2 and b2 else 1)
    sa = _normalize_scale(scale_a, self, dim=0, name="scale_a", **factors)
    sb = _normalize_scale(scale_b, mat2, dim=1, name="scale_b", **factors)
    bias, mode = _normalize_bias(bias, a_is_2d=a2, b_is_2d=b2, num_groups=groups, N=n)
    if a2 and b2:
        sa, sb = sa.view(groups, m), sb.view(groups, n)
    if offs is None:
        spans = [(0, 0)] * groups
    else:
        spans = _ends(offs, k if a2 and b2 else m if a2 else n, groups)
    a, b = _widen(self), _widen(mat2)
    result = torch.empty(shape, dtype=dtype, device=self.device)
    for i, (lo, hi) in enumerate(spans):
        extra = bias[i] if mode == BIAS_GROUPED else bias
        if a2 != b2 and lo == hi:
            continue
        if a2 and b2:
            x, y, z = a[:, lo:hi], b[lo:hi], result[i]
            rows, columns = sa[i], sb[i]
        elif a2:
            x, y, z = a[lo:hi], b[i], result[lo:hi]
            rows, columns = sa[lo:hi], sb[i]
        elif b2:
            x, y, z = a[i], b[:, lo:hi], result[:, lo:hi]
            rows, columns = sa[i], sb[lo:hi]
            if extra is not None:
                extra = extra[lo:hi]
        else:
            x, y, z = a[i], b[i], result[i]
            rows, columns = sa[i], sb[i]
        product = _batch(x, y, accumulate=True)
        output_copy(_finish(product, rows, columns, extra, dtype), z)
    return result
