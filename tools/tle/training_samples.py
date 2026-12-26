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

"""Short forward and backward training cases with CPU-derived saved state."""

import torch


def training_case(name, seed, rand, x, y):
    eps = 1e-5
    width = x.size(-1)
    if name == "native_layer_norm_backward":
        norm = [width]
        w, bias = rand(width), rand(width)
        _, mean, rstd = torch.native_layer_norm(x, norm, w, bias, eps)
        return [rand(*x.shape), x, norm, mean, rstd, w, bias, [True] * 3]
    if name in ("_fused_rms_norm", "_fused_rms_norm_backward"):
        norm = [width]
        w = rand(width)
        if name.endswith("_backward"):
            rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
            return [rand(*x.shape), x, norm, rstd, w, [True] * 2]
        return [x, norm, w, eps]
    if name in ("native_group_norm", "native_group_norm_backward"):
        n, c, hw, groups = 2, 4, 7, 2
        data, w, b = rand(n, c, hw), rand(c), rand(c)
        args = [data, w, b, n, c, hw, groups, eps]
        if name.endswith("_backward"):
            _, m, r = torch.native_group_norm(*args)
            return [rand(*data.shape), data, m, r, w, n, c, hw, groups, [True] * 3]
        return args
    if name in ("native_batch_norm", "native_batch_norm_backward"):
        data, w, b = rand(2, 4, 7), rand(4), rand(4)
        args = [data, w, b, None, None, True, 0.125, eps]
        if name.endswith("_backward"):
            _, m, r = torch.native_batch_norm(*args)
            return [rand(*data.shape), data, w, None, None, m, r, True, eps, [True] * 3]
        return args
    if name == "native_dropout_backward":
        return [x, y < 1, 1.25]
    if name.startswith("nll_loss"):
        shape = (2, 3, 2, 2) if "2d" in name else (8, 3)
        scores = rand(*shape).log_softmax(1)
        indices = torch.tensor([1, 2, 0, -100, 1, 1, 0, 2]).view(shape[0], *shape[2:])
        weights = torch.tensor([0.5, 1.25, 1.75])
        args = [scores, indices, weights, 1, -100]
        if name.endswith("_backward"):
            total = weights[indices[indices != -100]].sum()
            return [rand(1).squeeze(), *args, total]
        return args
    if name in ("embedding_backward", "embedding_dense_backward"):
        index = torch.tensor([[2, 1, 0, 3], [1, 2, 4, 2]], dtype=torch.int64)
        args = [rand(2, 4, width), index, 6, 0, False]
        if name == "embedding_backward":
            args.append(False)
        return args
    if name in ("special_softmax", "special_log_softmax"):
        return [x, -1]
    if name == "softplus_backward":
        return [rand(*x.shape), x, 1.25, 1.5]
    if name == "_scaled_dot_product_attention_math":
        return [
            rand(1, 1, 7, 16),
            rand(1, 1, 11, 16),
            rand(1, 1, 11, 16),
            None,
            0.0,
            seed == 819,
        ]
    if name == "binary_cross_entropy":
        return [x.sigmoid(), y.sigmoid(), y, 0]
    if name == "binary_cross_entropy_with_logits":
        return [x, y.sigmoid(), None, None, 1]
    if name == "kl_div":
        return [x.log_softmax(-1), y.softmax(-1), 1]
    if name.removesuffix("_backward") in (
        "mse_loss",
        "l1_loss",
        "huber_loss",
        "smooth_l1_loss",
        "soft_margin_loss",
    ):
        target = x.sign() if name.startswith("soft_margin") else y
        args = [x, target, 0 if name == "smooth_l1_loss" else 1]
        if name.startswith(("smooth_l1", "huber")):
            args.append(0.75)
        if name.endswith("_backward"):
            args.insert(0, rand(1).squeeze())
        return args
    return None
