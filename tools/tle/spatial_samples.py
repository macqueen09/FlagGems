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

"""Small reproducible CPU inputs and independent convolution references."""

import torch


def is_conv(name):
    return (
        name.startswith(
            (
                "conv",
                "_conv",
                "_slow_conv",
                "slow_conv",
                "thnn_conv",
                "_nnpack_spatial_conv",
            )
        )
        and not name.lstrip("_").startswith("convert")
    ) or name in ("im2col", "col2im")


def convolution_case(name, kind, rand):
    if name in ("im2col", "col2im"):
        config = [[2, 2], [1, 1], [0, 1], [1, 2]]
        if name == "im2col":
            return [rand(1, 2, 4, 5), *config]
        return [rand(1, 8, 9), [4, 5], *config]
    if name.startswith("conv_tbc"):
        args = [rand(5, 1, 2), rand(3, 2, 3), rand(3), 1]
        return [rand(5, 1, 3), *args] if name.endswith("backward") else args
    rank = 1 if "1d" in name else 3 if "3d" in name else 2
    image = (4,) * rank
    kernel = (2,) * rank
    a, w, b = rand(1, 2, *image), rand(3, 2, *kernel), rand(3)
    stride, pad, dilation = [1] * rank, [0] * rank, [1] * rank
    if name.startswith("_nnpack_spatial_conv"):
        return [a, w, b, pad, stride]
    if name.startswith("slow_conv_transpose"):
        return [a, rand(2, 3, *kernel), list(kernel), b, stride, pad, pad, dilation]
    if name == "_slow_conv2d_backward":
        return [rand(1, 3, 3, 3), a, w, list(kernel), stride, pad, [True] * 3]
    if name in ("thnn_conv2d", "_slow_conv2d_forward"):
        return [a, w, list(kernel), b, stride, pad]
    if name.startswith("slow_conv_dilated"):
        return [a, w, list(kernel), b, stride, pad, [2] * rank]
    if "depthwise" in name:
        return [a, rand(2, 1, *kernel), list(kernel), rand(2), stride, pad, dilation]
    if name.startswith("conv_transpose"):
        return [a, rand(2, 3, *kernel), b, stride, pad, pad, 1, dilation]
    if kind == "padding" or name == "_convolution_mode":
        return [a, w, b, stride, "same", dilation, 1]
    if name in ("conv1d", "conv2d", "conv3d"):
        return [a, w, b, stride, pad, dilation, 1]
    settings = [stride, pad, dilation, False, pad, 1]
    if "backward" in name:
        dy, mask = rand(1, 3, 3, 3), [True, True, True]
        if name == "_convolution_double_backward":
            return [rand(*a.shape), rand(*w.shape), rand(3), dy, w, a, *settings, mask]
        sizes = [] if "overrideable" in name else [[3]]
        return [dy, a, w, *sizes, *settings, mask]
    return [a, w, b, *settings]


def spatial_reference(name, args):
    """CPU references for entries without a functional CPU implementation."""
    if name == "adaptive_avg_pool3d_backward":
        return torch.ops.aten._adaptive_avg_pool3d_backward(*args)
    if name == "max_pool2d_backward":
        grad, x, *config = args
        with torch.enable_grad():
            value = x.detach().requires_grad_()
            y = torch.nn.functional.max_pool2d(value, *config)
            return torch.autograd.grad(y, value, grad)[0]
    if name == "_nnpack_spatial_convolution":
        x, w, bias, pad, step = args
        return torch.nn.functional.conv2d(x, w, bias, step, pad)
    if name == "convolution_overrideable":
        return torch.ops.aten.convolution(*args)
    if name == "convolution_backward_overrideable":
        return torch.ops.aten.convolution_backward(
            *args[:3], [args[2].size(0)], *args[3:]
        )
    if "depthwise" in name:
        x, w, kernel, b, stride, pad, dilation = args
        return torch.ops.aten.convolution(
            x, w, b, stride, pad, dilation, False, [0] * len(kernel), x.size(1)
        )
    if name == "conv_tbc_backward":
        grad, x, w, b, p = args
        with torch.enable_grad():
            params = [v.detach().requires_grad_() for v in (x, w, b)]
            result = torch.conv_tbc(*params, p)
            return torch.autograd.grad(result, params, grad)
    if name == "_convolution_double_backward":
        ggi, ggw, ggb, grad, weight, x, *cfg = args
        with torch.enable_grad():
            q, w, dy = [v.detach().requires_grad_() for v in (x, weight, grad)]
            bias = torch.zeros_like(ggb, requires_grad=True)
            y = torch.ops.aten.convolution(q, w, bias, *cfg[:-1])
            grads = torch.autograd.grad(y, (q, w, bias), dy, create_graph=True)
            return torch.autograd.grad(grads, (dy, q, w), (ggi, ggw, ggb))
    return None


def pooling_case(name, rand, seed):
    rank = 1 if "1d" in name else 3 if "3d" in name else 2
    maximum = "max" in name
    back = name.endswith("_backward")
    x = rand(1, 1, *(4, 5, 3)[:rank])
    if maximum:
        x.flatten()[:2] = float("nan")
        x.flatten()[-3:] = 4.0
    if "adaptive" in name:
        output = [2, 3, 2][:rank]
        if not back:
            return [x, output]
        args = [rand(1, 1, *output), x]
        if maximum:
            args.append(
                getattr(torch.ops.aten, name.removesuffix("_backward"))(x, output)[1]
            )
        return args
    kernel, stride, pad = [2] * rank, [1, 2, 2][:rank], [1, 0, 0][:rank]
    options = [x, kernel, stride, pad]
    if maximum:
        options += [[1] * rank, True]
    else:
        options += [True, bool(seed % 3)]
        if rank != 1:
            options += [3 if rank == 3 else None]
    if not back:
        return options
    if maximum:
        ref, indices = getattr(torch.ops.aten, f"max_pool{rank}d_with_indices")(
            *options
        )
        args = [rand(*ref.shape), *options]
        if "with_indices" in name:
            args.append(indices)
        return args
    ref = getattr(torch.ops.aten, f"avg_pool{rank}d")(*options)
    return [rand(*ref.shape), *options]


def fractional_case(name, rand, seed):
    rank = 3 if "3d" in name else 2
    if "unpool" in name:
        size = [4] * rank
        x = rand(1, 1, *size)
        res = getattr(torch.ops.aten, f"max_pool{rank}d_with_indices")(
            x, [2] * rank, [2] * rank
        )
        args = [*res, size]
        return args if rank == 2 else [*args, [2] * rank, [0] * rank]
    image = [5, 7] if rank == 2 else [5, 4, 5]
    output = [3, 3] if rank == 2 else [3, 2, 2]
    x = rand(1, 1, *image)
    x.flatten()[-2:] = 5.0
    if seed % 3:
        x.flatten()[:2] = float("nan")
    r = [0.01, 0.35, 0.67] if seed % 3 else [0.33, 0.10, 0.88]
    samples = torch.tensor(r[:rank]).view(1, 1, rank)
    args = [x, [2] * rank, output, samples]
    if name.endswith("_backward"):
        values, indices = getattr(torch.ops.aten, name.removesuffix("_backward"))(*args)
        return [rand(*values.shape), *args[:3], indices]
    return args
