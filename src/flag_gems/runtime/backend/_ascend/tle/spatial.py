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

"""Convolution, its adjoints and im2col for the opt-in Ascend TLE path.

The regular and transposed operators use the same extraction geometry.
Weights and activations never leave the device. Each group owns disjoint
output storage. Cast accumulated gradients only once after the batch loop.
"""

import torch

from .contraction import _FLOATS, _combine, _multiply, _zeros
from .execution import check_device
from .geometry import windows
from .patches import col2im, im2col, patches
from .rows import _run, output_copy, packed


def _plan(x, weight, bias, stride, pad, dilation, transpose, extra, groups):
    check_device([v for v in (x, weight, bias) if v is not None])
    if x.dtype not in _FLOATS or any(
        v is not None and v.dtype != x.dtype for v in (weight, bias)
    ):
        raise TypeError("convolution needs matching floating-point tensors")
    rank = weight.ndim - 2
    if rank not in (1, 2, 3) or x.ndim not in (rank + 1, rank + 2):
        raise ValueError("inconsistent input or filter rank")
    image = x.shape[-rank:]
    kernel = weight.shape[2:]
    geom = windows(
        image, kernel, stride, pad, dilation, transpose=transpose, output_padding=extra
    )
    if groups < 1 or weight.size(0) % groups or not min(weight.shape[:2]):
        raise ValueError("invalid convolution groups or channels")
    rows, cols = weight.size(0) // groups, weight.size(1)
    ci, co = (rows, cols) if transpose else (cols, rows)
    if x.size(-rank - 1) != groups * ci:
        raise ValueError("input channels do not match filter groups")
    if bias is not None and bias.shape != (groups * co,):
        raise ValueError("expected one bias per output channel")
    return geom, ci, co, rows, x.ndim == rank + 1


def _channels(x, batch, group, width):
    return x[batch].narrow(0, group * width, width)


def _weights(weight, group, rows):
    view = weight.narrow(0, group * rows, rows)
    return packed(view).view(rows, -1)


def convolution(
    input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    g, ci, co, rows, single = _plan(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    )
    x = input.unsqueeze(0) if single else input
    spatial = g.image if transposed else g.output
    result = torch.empty(
        (x.size(0), groups * co, *spatial), dtype=x.dtype, device=x.device
    )
    for group in range(groups):
        w = _weights(weight, group, rows)
        b = (
            None
            if bias is None
            else bias.narrow(0, group * co, co).view(co, *([1] * len(spatial)))
        )
        for batch in range(x.size(0)):
            src = _channels(x, batch, group, ci)
            if transposed:
                cols = _multiply(w.t(), packed(src).view(ci, -1), torch.float32)
                y = patches(cols, g, reverse=True)
            else:
                cols = patches(src, g)
                y = _multiply(w, cols, torch.float32).view(co, *spatial)
            value = _combine(y, b, dtype=x.dtype)
            if x.size(0) == groups == 1:
                return value if single else value.unsqueeze(0)
            output_copy(value, _channels(result, batch, group, co))
    return result.squeeze(0) if single else result


def convolution_backward(
    grad_output,
    input,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    g, ci, co, rows, single = _plan(
        input,
        weight,
        None,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    )
    check_device([grad_output, input])
    x = input.unsqueeze(0) if single else input
    dy = grad_output.unsqueeze(0) if single else grad_output
    spatial = g.image if transposed else g.output
    if dy.shape != (x.size(0), groups * co, *spatial) or dy.dtype != x.dtype:
        raise ValueError("invalid output gradient")
    if len(output_mask) != 3:
        raise ValueError("expected three gradient mask entries")
    gx, gw, gb = output_mask
    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype) if gx else None
    dw = torch.empty(weight.shape, device=x.device, dtype=x.dtype) if gw else None
    db = None
    if gb:
        if bias_sizes is not None and tuple(bias_sizes) != (co * groups,):
            raise ValueError("inconsistent bias size")
        axes = (0,) + tuple(range(2, dy.ndim))
        db = _run(dy, "sum", axes) if dy.size(0) else _zeros((groups * co,), dy)
    if gx or gw:
        for group in range(groups):
            w = _weights(weight, group, rows)
            accumulated = None
            for batch in range(x.size(0)):
                src = _channels(x, batch, group, ci)
                grad = _channels(dy, batch, group, co)
                matrix = patches(grad, g) if transposed else packed(grad).view(co, -1)
                if gx:
                    if transposed:
                        value = _multiply(w, matrix, x.dtype).view(src.shape)
                    else:
                        cols = _multiply(w.t(), matrix, torch.float32)
                        value = patches(cols, g, reverse=True, dtype=x.dtype)
                    output_copy(value, _channels(dx, batch, group, ci))
                if gw:
                    left, right = (
                        (packed(src).view(ci, -1), matrix)
                        if transposed
                        else (matrix, patches(src, g))
                    )
                    value = _multiply(left, right.t(), torch.float32)
                    accumulated = (
                        value if accumulated is None else _combine(accumulated, value)
                    )
            if gw:
                value = (
                    _zeros(w.shape, x)
                    if accumulated is None
                    else _combine(accumulated, dtype=x.dtype)
                )
                target = dw.narrow(0, group * rows, rows)
                output_copy(value.view(target.shape), target)
    return dx.squeeze(0) if single and gx else dx, dw, db


def _convolution_double_backward(
    ggI,
    ggW,
    ggb,
    gO,
    weight,
    input,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    settings = (stride, padding, dilation, transposed, output_padding, groups)
    doutput = dx = dw = None
    if output_mask[0]:
        # d/d(gO) is the bilinear differential plus broadcast bias.
        if ggI is not None:
            doutput = convolution(ggI, weight, ggb, *settings)
        if ggW is not None:
            add = convolution(input, ggW, ggb if ggI is None else None, *settings)
            doutput = add if doutput is None else _combine(doutput, add)
        if doutput is None:
            doutput = _zeros(gO.shape, gO)
            if ggb is not None:
                doutput = _combine(doutput, ggb.view(-1, *([1] * (weight.ndim - 2))))
    if output_mask[1] and ggW is not None:
        dx = convolution_backward(
            gO, input, ggW, None, *settings, (True, False, False)
        )[0]
    if output_mask[2] and ggI is not None:
        dw = convolution_backward(
            gO, ggI, weight, None, *settings, (False, True, False)
        )[1]
    return doutput, dx, dw


def _forward(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    return convolution(input, weight, bias, stride, padding, dilation, False, 0, groups)


def _transpose(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    return convolution(
        input, weight, bias, stride, padding, dilation, True, output_padding, groups
    )


class _Depthwise(torch.autograd.Function):
    """The depthwise ATen schema has no explicit groups parameter."""

    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation):
        ctx.save_for_backward(x, weight)
        groups = x.size(1)
        ctx.settings = (
            None if bias is None else tuple(bias.shape),
            tuple(stride),
            tuple(padding),
            tuple(dilation),
            False,
            (0,) * (weight.ndim - 2),
            groups,
        )
        return _forward(x, weight, bias, stride, padding, dilation, groups)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        # Use ATen's differentiable formula for create_graph=True.
        op = (
            torch.ops.aten.convolution_backward.default
            if torch.is_grad_enabled()
            else convolution_backward
        )
        dx, dw, db = op(grad_output, x, weight, *ctx.settings, ctx.needs_input_grad[:3])
        return dx, dw, db, None, None, None


def _depthwise(x, weight, kernel_size, bias, stride, padding, dilation):
    if tuple(kernel_size) != tuple(weight.shape[2:]):
        raise ValueError("depthwise kernel size mismatch")
    if x.ndim != weight.ndim or x.ndim not in (4, 5) or weight.size(1) != 1:
        raise ValueError("expected batched depthwise input and a grouped filter")
    if torch.is_grad_enabled() and any(
        v is not None and v.requires_grad for v in (x, weight, bias)
    ):
        return _Depthwise.apply(x, weight, bias, stride, padding, dilation)
    return _forward(x, weight, bias, stride, padding, dilation, x.size(1))


def conv_tbc(x, weight, bias, pad=0):
    return _forward(
        x.permute(1, 2, 0), weight.permute(2, 1, 0), bias, padding=pad
    ).permute(2, 0, 1)


def conv_tbc_out(x, weight, bias, pad=0, *, out):
    return output_copy(conv_tbc(x, weight, bias, pad), out)


def conv_tbc_backward(grad, input, weight, bias, pad):
    apply = convolution_backward
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (grad, input, weight, bias)
    ):
        # The AutogradPrivateUse1 kernel must keep the derivative graph
        # for double backward. ATen owns that formula above the device key.
        apply = torch.ops.aten.convolution_backward.default
    dx, dw, db = apply(
        grad.permute(1, 2, 0),
        input.permute(1, 2, 0),
        weight.permute(2, 1, 0),
        bias.shape,
        [1],
        [pad],
        [1],
        False,
        [0],
        1,
        (True, True, True),
    )
    return dx.permute(2, 0, 1), dw.permute(2, 1, 0), db


def convolution_backward_overrideable(
    grad_output,
    input,
    weight,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    return convolution_backward(
        grad_output,
        input,
        weight,
        None,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
    )


def convolution_overrideable_out(*args, out, **kwargs):
    return output_copy(convolution(*args, **kwargs), out)


def _copy_grads(values, outputs):
    return tuple(
        output_copy(src, dst) if src is not None else dst
        for src, dst in zip(values, outputs, strict=True)
    )


def convolution_backward_overrideable_out(*args, out0, out1, out2, **kwargs):
    return _copy_grads(
        convolution_backward_overrideable(*args, **kwargs), (out0, out1, out2)
    )


def convolution_backward_out(*args, out0, out1, out2, **kwargs):
    return _copy_grads(convolution_backward(*args, **kwargs), (out0, out1, out2))


def _slow_weights(weight, kernel_size, transposed=False):
    if weight.ndim == 2 and not transposed:
        width = 1
        for k in kernel_size:
            width *= k
        if width <= 0 or weight.size(1) % width:
            raise ValueError("invalid flattened kernel dimensions")
        weight = packed(weight).view(
            weight.size(0), weight.size(1) // width, *kernel_size
        )
    if tuple(weight.shape[2:]) != tuple(kernel_size):
        raise ValueError("kernel dimensions disagree with weights")
    return weight


def _slow(
    x, weight, kernel_size, bias=None, stride=1, padding=0, dilation=1, *, out=None
):
    w = _slow_weights(weight, kernel_size)
    return output_copy(_forward(x, w, bias, stride, padding, dilation), out)


def _slow_transpose(
    x, weight, kernel_size, bias=None, stride=1, padding=0, output_padding=0, dilation=1
):
    w = _slow_weights(weight, kernel_size, transposed=True)
    return _transpose(x, w, bias, stride, padding, output_padding, 1, dilation)


def _slow_backward(grad_output, x, weight, kernel_size, stride, padding, output_mask):
    w = _slow_weights(weight, kernel_size)
    dx, dw, db = convolution_backward(
        grad_output, x, w, None, stride, padding, 1, False, 0, 1, output_mask
    )
    return dx, dw.view_as(weight) if dw is not None else None, db


def _nnpack(x, weight, bias, padding, stride=1, *, out=None):
    return output_copy(_forward(x, weight, bias, stride, padding), out)


def implementations():
    table = {
        f.__name__: f
        for f in (
            convolution,
            convolution_backward,
            convolution_backward_out,
            _convolution_double_backward,
            convolution_overrideable_out,
            convolution_backward_overrideable,
            convolution_backward_overrideable_out,
            conv_tbc,
            conv_tbc_out,
            conv_tbc_backward,
            im2col,
            col2im,
        )
    }
    table.update(
        conv1d=_forward,
        conv2d=_forward,
        conv3d=_forward,
        _convolution_mode=_forward,
        conv_transpose1d=_transpose,
        conv_transpose2d=_transpose,
        conv_transpose3d=_transpose,
        _conv_depthwise2d=_depthwise,
        conv_depthwise3d=_depthwise,
        convolution_overrideable=convolution,
    )
    table.update(
        _slow_conv2d_forward=_slow,
        thnn_conv2d=_slow,
        _slow_conv2d_backward=_slow_backward,
        slow_conv2d_forward_backward=_slow_backward,
        slow_conv_dilated2d=_slow,
        slow_conv_dilated3d=_slow,
        slow_conv_dilated2d_out=_slow,
        slow_conv_dilated3d_out=_slow,
        slow_conv_transpose2d=_slow_transpose,
        slow_conv_transpose3d=_slow_transpose,
        nnpack_spatial_convolution=_nnpack,
    )
    return table
