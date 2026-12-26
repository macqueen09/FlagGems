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

"""CPU reference for short, seeded FlagGems Ascend probability kernels.

ATen host and device generators assign different words to the same seed.
Use scalar integer counters for the device draw and Torch CPU autograd for
the derivative. Only the first word is stored when N fits in one block.
"""

import math
import struct

_U32 = (1 << 32) - 1


def _float(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def first_word(seed, counter):
    """Philox4x32-10 lane zero, including the high 32 bits of a counter."""
    a, b, c, d = counter & _U32, counter >> 32, 0, 0
    for index in range(10):
        lo = (seed + index * 0x9E3779B9) & _U32
        hi = ((seed >> 32) + index * 0xBB67AE85) & _U32
        u, v = a * 0xD2511F53, c * 0xCD9E8D57
        a, b, c, d = (v >> 32) ^ b ^ lo, v & _U32, (u >> 32) ^ d ^ hi, u & _U32
    return a


def midpoint(seed, offset, lane):
    """The Ascend Bernoulli implementation draws from a 32-bit midpoint."""
    mask = (1 << 64) - 1
    key = (seed + (offset + 1) * 0x9E3779B97F4A7C15) & mask
    for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        key = ((key ^ (key >> shift)) * factor) & mask
    key ^= key >> 31
    word = ((key + lane) * 0x7FEB352D) & _U32
    word = ((word ^ (word >> 16)) * 0x846CA68B + (key >> 32)) & _U32
    return (word + 0.5) / (1 << 32)


def draws(key, seed, offset, values):
    if key == "bernoulli_.Tensor":
        return [float(midpoint(seed, offset, i) < p) for i, p in enumerate(values)], 12
    if key not in ("geometric_", "exponential_"):
        raise ValueError("unknown distribution")
    period = 256 if key == "geometric_" else 512
    if len(values) > period:
        raise ValueError("the reference only covers the first word")
    data = []
    for i, p in enumerate(values):
        r = first_word(seed, offset + i)
        if key == "geometric_":
            u = ((r >> 9) + 0.5) / (1 << 23)
            data.append(
                math.floor(_float(_float(math.log(u)) * _float(1 / math.log1p(-p)))) + 1
            )
        else:
            folded = r if r < 1 << 31 else _U32 - r
            u = _float(_float(folded) * _float(4.6566127342e-10))
            data.append(-math.log(u) / p)
    return data, period
