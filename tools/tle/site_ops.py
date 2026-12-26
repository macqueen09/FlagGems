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

"""Conservative opcode checks for the call-site audit.

This is a display filter, never a compiler allowlist. Composite helpers,
compile-time expressions and optimized-away calls can have no recognizable
opcode. A match says nothing about the operation's shape or runtime coverage.
"""

_OPS = {
    "abs": "math.absf math.absi",
    "advance": "tt.advance",
    "arange": "tt.make_range",
    "argmax": "tt.reduce",
    "argmin": "tt.reduce",
    "assume": "llvm.intr.assume",
    "associative_scan": "tt.scan",
    "atomic_cas": "tt.atomic_cas",
    "broadcast": "tt.broadcast",
    "broadcast_to": "tt.broadcast",
    "cast": "tt.bitcast tt.fp_to_fp arith.extf arith.truncf arith.sitofp arith.uitofp "
    "arith.fptosi arith.fptoui arith.extui arith.extsi arith.trunci",
    "cat": "tt.cat",
    "clamp": "tt.clampf",
    "cumprod": "tt.scan",
    "cumsum": "tt.scan",
    "debug_barrier": "gpu.barrier",
    "device_assert": "tt.assert agent.trap_if",
    "div_rn": "tt.precise_divf",
    "dot": "tt.dot",
    "expand_dims": "tt.expand_dims",
    "extra.cann.extension.extract_slice": "tensor.extract_slice",
    "extra.cann.extension.get_element": "tensor.extract",
    "extra.cann.extension.compile_hint": "annotation.mark",
    "extra.cann.extension.index_select_simd": "ascend.index_select_simd",
    "extra.cann.extension.insert_slice": "tensor.insert_slice",
    "extra.cann.extension.sort": "ascend.sort",
    "extra.cann.extension.sync_block_all": "hivm.hir.sync_block",
    "fdiv": "arith.divf tt.precise_divf",
    "gather": "tt.gather",
    "histogram": "tt.histogram",
    "inline_asm_elementwise": "tt.elementwise_inline_asm agent.trap_if",
    "join": "tt.join",
    "load": "tt.load agent.local_load",
    "make_block_ptr": "tt.make_tensor_ptr",
    "map_elementwise": "tt.map_elementwise tt.map_elementwise.return",
    "max": "tt.reduce",
    "maximum": "arith.maxnumf arith.maximumf arith.maxsi arith.maxui",
    "min": "tt.reduce",
    "minimum": "arith.minnumf arith.minimumf arith.minsi arith.minui",
    "num_programs": "tt.get_num_programs",
    "permute": "tt.trans",
    "program_id": "tt.get_program_id",
    "range": "scf.for",
    "ravel": "tt.reshape",
    "reduce": "tt.reduce",
    "reshape": "tt.reshape",
    "split": "tt.split",
    "sqrt_rn": "tt.precise_sqrt",
    "store": "tt.store agent.local_store",
    "sum": "tt.reduce",
    "tle.dsa.alloc": "tile.alloc",
    "tle.dsa.ascend.multibuffer": "annotation.mark",
    "tle.dsa.ascend.raw": "hivm.hir.custom",
    "tle.dsa.copy": "tile.copy",
    "tle.dsa.extract_element": "tensor.extract",
    "tle.dsa.extract_slice": "tensor.extract_slice",
    "tle.dsa.insert_slice": "tensor.insert_slice",
    "tle.dsa.load": "tt.load",
    "tle.dsa.store": "tt.store",
    "tle.dsa.subview": "tile.subview",
    "tle.dsa.to_buffer": "tile.store_tensor",
    "tle.dsa.to_tensor": "tile.to_tensor",
    "tle.extract_tile": "tensor.extract_slice",
    "tle.gpu.alloc": "ttg.local_alloc",
    "tle.gpu.local_ptr": "tle.local_pointers",
    "tle.load": "tt.load",
    "tle.raw.call": "hivm.hir.custom",
    "tle.scope": "scope.scope",
    "tle.make_partition_view": "tv.make_partition_view",
    "tle.make_gather_scatter_view": "tv.make_gather_scatter_view",
    "tle.tile_load": "tile.load",
    "tle.tile_store": "tile.store",
    "trans": "tt.trans",
    "umulhi": "tt.mulhiui",
    "where": "arith.select",
    "xor_sum": "tt.reduce",
}
for _name in "ceil cos erf exp exp2 floor fma log log2 rsqrt sin sqrt".split():
    _OPS[_name] = "math." + _name

_RMW = {
    "atomic_add": ("add", "fadd"),
    "atomic_max": ("max", "umax"),
    "atomic_min": ("min", "umin"),
    "atomic_or": ("or",),
    "atomic_xchg": ("exch", "xchg"),
}


_EXTERNAL = {
    "__hmf_atanf": "atan",
    "__hmf_fmod_fp32": "fmod",
    "__hmf_log1pf": "log1p",
    "__hmf_powf": "pow",
    "__hmf_recipf": "reciprocal",
    "__hmf_reluf": "relu",
    "__hmf_tanf": "tan",
    "__hmf_tanhf": "tanh",
    "__tle_pow_f64": "pow",
}


def recognizable(name, op, attrs):
    if name in _RMW:
        if op == "agent.local_add":
            return name == "atomic_add"
        return op == "tt.atomic_rmw" and attrs.get("kind") in _RMW[name]
    if name.startswith("tle.language."):
        name = "tle." + name[len("tle.language.") :]
    elif name.startswith(("math.", "gems.")):
        name = name.split(".", 1)[1]
    elif ".libdevice." in name or name.startswith("libdevice."):
        name = name.rsplit(".", 1)[1]
    if name == "tle.dsa.pipeline":
        return (
            op == "scf.for"
            and type(attrs.get("num_stages")) is int
            and attrs["num_stages"] > 0
        )
    if op == "tt.extern_elementwise":
        return name == _EXTERNAL.get(attrs.get("symbol"))
    return op in _OPS.get(name, "").split()
