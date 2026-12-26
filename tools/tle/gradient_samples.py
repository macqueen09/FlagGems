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

"""CPU autograd oracles for Python adjoints linked to forward ATen keys.

Each case supplies the saved tensors explicitly. A forward registration by
itself cannot be used as evidence that a named adjoint was called.
"""

import torch
import torch.nn.functional as F

_UNARY = (
    "abs",
    "asin",
    "clamp",
    "clamp_min",
    "clamp_max",
    "cos",
    "cosh",
    "log",
    "log10",
    "log1p",
    "log_sigmoid_forward",
    "rad2deg",
    "relu",
    "round",
    "rsqrt",
    "sign",
    "sin",
    "sinh",
    "sqrt",
    "tril",
    "triu",
    "trunc",
    "zero",
)
_BINARY = (
    "add",
    "fmin",
    "logaddexp",
    "logaddexp2",
    "maximum",
    "minimum",
    "mul",
    "rsub",
    "where",
    "xlogy",
)
_ROWS = (
    "amax",
    "amin",
    "kthvalue",
    "linalg_vector_norm",
    "log_softmax",
    "logcumsumexp",
    "logsumexp",
    "max",
    "mean",
    "median",
    "min",
    "mode",
    "sort",
    "var_mean",
)
_INDEX = (
    "index_add",
    "index_copy",
    "index_put",
    "scatter",
    "scatter_add",
    "select_scatter",
    "slice_scatter",
    "unsafe_index",
    "unsafe_index_put",
)
_OTHER = (
    "addcdiv",
    "addcmul",
    "addmv",
    "addr",
    "constant_pad_nd",
    "linalg_cross",
    "mm",
    "mv",
    "repeat",
    "roll",
)
GRADIENTS = tuple(k + "_backward" for k in _UNARY + _BINARY + _ROWS + _INDEX + _OTHER)


def _vjp(output, inputs, dy):
    gradients = torch.autograd.grad(output, inputs, dy)
    return gradients[0] if len(gradients) == 1 else gradients


def _unary(name, x, dy):
    if name in ("rsqrt", "sqrt", "log", "log10"):
        x = x.abs() + 0.25
    x.requires_grad_()
    extra = ()
    if name == "log_sigmoid_forward":
        result = F.logsigmoid(x)
    elif name == "zero":
        result = torch.zeros_like(x) + x * 0
    elif name in ("tril", "triu", "clamp", "clamp_min", "clamp_max"):
        extra = {
            "clamp": (-0.15, 0.25),
            "clamp_min": (-0.15,),
            "clamp_max": (0.25,),
        }.get(name, (1,))
        result = getattr(torch, name)(x, *extra)
    else:
        result = getattr(torch, name)(x)
    saved = result if name in ("relu", "sqrt", "rsqrt") else x
    args = (dy,) if name == "round" else (dy, saved.detach(), *extra)
    return args, _vjp(result, x, dy)


def _binary(name, x, y, dy):
    if name == "xlogy":
        y = y.abs() + 0.25
    x.requires_grad_()
    y.requires_grad_()
    if name in ("add", "rsub"):
        result = getattr(torch, name)(x, y, alpha=-0.5)
        args = dy, -0.5
    elif name == "where":
        mask = x > y
        result = torch.where(mask, x, y)
        args = dy, mask, x.detach(), y.detach()
    else:
        result = getattr(torch, name)(x, y)
        args = dy, x.detach(), y.detach()
    return args, _vjp(result, (x, y), dy)


def _row(name, x, dy):
    axis = 1
    if name == "mode":
        x = x.round()
        x[:, :4] = 0
    x.requires_grad_()
    saved = x.detach()
    if name in ("max", "min", "median", "mode", "sort", "kthvalue"):
        results = (
            torch.kthvalue(x, 3, dim=axis)
            if name == "kthvalue"
            else getattr(torch, name)(x, dim=axis)
        )
        result, index = results
        if name != "sort":
            dy = dy[:, 0].contiguous()
        if name == "mode":
            args = dy, axis, index, list(x.shape), False
        elif name == "sort":
            args = dy, index, axis
        elif name == "kthvalue":
            args = dy, index, list(x.shape), axis, False
        else:
            args = dy, saved, result.detach(), index, axis
    elif name == "var_mean":
        grads = (dy[:, 0].contiguous(), dy[:, 1].contiguous())
        args = (*grads, saved, [axis], 1, False)
        return args, _vjp(torch.var_mean(x, dim=axis, correction=1), x, grads)
    elif name in ("log_softmax", "logcumsumexp"):
        result = getattr(torch, name)(x, dim=axis)
        if name == "log_softmax":
            args = dy, result.detach(), axis, x.dtype
        else:
            args = dy, saved, result.detach(), axis
    else:
        dy = dy[:, 0].contiguous()
        if name == "linalg_vector_norm":
            result = torch.linalg.vector_norm(x, dim=axis)
            args = dy, saved, result.detach(), 2, [axis], False
        else:
            result = getattr(torch, name)(x, dim=axis)
            if name == "mean":
                args = dy, list(x.shape), x.dtype, [axis]
            else:
                args = dy, saved, result.detach(), [axis], False
    return args, _vjp(result, x, dy)


def _index(name, x, y, dy, seed):
    index = torch.tensor([1] if seed == 23 else [1, 0])
    if name == "unsafe_index":
        x.requires_grad_()
        grad = dy[: index.numel()]
        return (grad, x.detach(), [index]), _vjp(x[index], x, grad)
    source = y[: index.numel()].clone()
    x.requires_grad_()
    if name in ("scatter", "scatter_add"):
        src = y[:, :2].contiguous().requires_grad_()
        idx = torch.tensor([[2, 9], [11, 0]])
        result = getattr(torch, name)(x, 1, idx, src)
        args = dy, x.detach(), 1, idx, src.detach()
    elif name in ("select_scatter", "slice_scatter"):
        src = y[0] if name == "select_scatter" else y[:1]
        src.requires_grad_()
        options = (0, 1) if name == "select_scatter" else (0, 1, 2, 1)
        result = getattr(torch, name)(x, src, *options)
        args = dy, x.detach(), src.detach(), *options
    else:
        src = source.requires_grad_()
        if name == "index_add":
            result = x.index_add(0, index, src, alpha=0.5)
            return (dy, 0, index, 0.5), _vjp(result, src, dy)
        if name == "index_copy":
            result = x.index_copy(0, index, src)
            args = dy, 0, index
        else:
            accumulate = seed != 23
            result = x.index_put((index,), src, accumulate=accumulate)
            if name == "index_put":
                args = dy, [index], list(x.shape), accumulate
            else:
                args = dy, x.detach(), [index], src.detach(), accumulate
    return args, _vjp(result, (x, src), dy)


def gradient_case(key, seed):
    if key not in GRADIENTS:
        raise KeyError(key)
    name = key.removesuffix("_backward")
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.rand(shape, generator=rng) - 0.5

    x, y, dy = (draw(2, 16) for _ in range(3))
    if name in _UNARY:
        x[0, 0] = 0
        return _unary(name, x, dy)
    if name in _BINARY:
        return _binary(name, x, y, dy)
    if name in _ROWS:
        return _row(name, x, dy)
    if name in _INDEX:
        return _index(name, x, y, dy, seed)
    if name in ("addcmul", "addcdiv"):
        a, b, c = [v.requires_grad_() for v in (draw(2, 16), x, y.abs() + 0.5)]
        result = getattr(torch, name)(a, b, c, value=0.5)
        return (dy, b.detach(), c.detach(), 0.5), _vjp(result, (a, b, c), dy)
    if name == "linalg_cross":
        u, v = draw(3, 3).requires_grad_(), draw(3, 3).requires_grad_()
        result = torch.linalg.cross(u, v)
        dy = draw(*result.shape)
        return (dy, u.detach(), v.detach()), _vjp(result, (u, v), dy)
    if name == "mm":
        a = draw(16, 4).T.requires_grad_()
        b = draw(16, 8).requires_grad_()
        dy = draw(4, 8)
        return (dy, a.detach(), b.detach()), _vjp(a @ b, (a, b), dy)
    if name in ("addmv", "mv", "addr"):
        a = (x[:, 0].contiguous() if name == "addr" else x).requires_grad_()
        b = y[0].requires_grad_()
        if name != "addr":
            dy = dy[:, 0].contiguous()
        if name == "mv":
            return (dy, a.detach(), b.detach()), _vjp(a @ b, (a, b), dy)
        bias = draw(*dy.shape).requires_grad_()
        result = getattr(torch, name)(bias, a, b, beta=0.5, alpha=2)
        return (dy, a.detach(), b.detach(), 0.5, 2), _vjp(result, (bias, a, b), dy)
    x.requires_grad_()
    if name == "roll":
        result = torch.roll(x, shifts=(3,), dims=(1,))
        return (dy, [3], [1]), _vjp(result, x, dy)
    if name == "repeat":
        grad = draw(4, 32)
        return (grad, [2, 2], list(x.shape)), _vjp(x.repeat(2, 2), x, grad)
    if name == "constant_pad_nd":
        grad = draw(2, 19)
        return (grad, x.detach(), [1, 2]), _vjp(F.pad(x, [1, 2]), x, grad)
    raise KeyError(key)
