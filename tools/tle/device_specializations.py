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

"""Compare the reduced specializations of original kernels against independent references."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from flag_gems.runtime.backend._ascend.tle import stats, use


def load_op(module, symbol):
    package = "flag_gems.runtime.backend._ascend.ops."
    if module.startswith("ops."):
        package = "flag_gems."
    return getattr(import_module(package + module), symbol)


class Guarded:
    def __init__(self):
        self.operands = []

    def __call__(self, host):
        flat = host.reshape(-1)
        pad = torch.nn.functional.pad(flat, (64, 64), value=-91)
        device = pad.npu()
        self.operands.append((device, pad))
        return device[64:-64].view(host.shape)

    def check(self):
        for actual, ref in self.operands:
            cpu = actual.cpu()
            torch.testing.assert_close(cpu[:64], ref[:64], atol=0, rtol=0)
            torch.testing.assert_close(cpu[-64:], ref[-64:], atol=0, rtol=0)


def compare(values, expected, tol=0):
    cpu = values.cpu()
    torch.testing.assert_close(cpu, expected, atol=tol, rtol=tol)
    return (cpu.double() - expected.double()).abs().max().item()


def take_rows(seed, mem, reverse):
    kernel = load_op("take", "_take_rows_kernel")
    x = torch.randn(16, generator=torch.Generator().manual_seed(seed))
    idx = torch.tensor(
        [-16, 7, -1, 0, -7, 9, 9] if reverse else [7, -8, 9, 15, 0, 8, 12],
        dtype=torch.int32,
    )
    out = mem(torch.full((7,), -71.0))
    src = mem(x)
    selection = mem(idx)
    kernel[(1,)](src, selection, out, 7, 16, 2, 8, 4, True)
    err = compare(out, torch.take(x, idx.long()))
    compare(src, x)
    compare(selection, idx)
    for invalid in (-17, 16):
        bad = idx.clone()
        bad[-1] = invalid
        sentinels = torch.full_like(x[:7], -75.0)
        dst = mem(sentinels)
        try:
            kernel[(1,)](src, mem(bad), dst, 7, 16, 2, 8, 4, True)
        except IndexError as exc:
            if "trap" not in str(exc):
                raise
        else:
            raise AssertionError("take did not report an invalid index")
        compare(dst, sentinels)
    return dict(max_abs=err, invalid_restored=2, launches=1)


def logadd(seed, mem, reverse):
    kernel = load_op("logaddexp_out", "_lae_strided_kernel")
    rand = torch.Generator().manual_seed(seed)
    a = torch.randn(2, 2, generator=rand) * 4
    b = torch.randn(2, 2, generator=rand) * 4
    meta = [2, 2, 1, 2, 2, 1] + ([1, 2] if reverse else [2, 1])
    dst = mem(torch.full_like(a, -77.0))
    kernel[(1,)](
        mem(a), mem(b), dst, mem(torch.tensor(meta, dtype=torch.int32)), 4, 2, 4
    )
    reference = torch.logaddexp(a.T, b)
    err = compare(dst, reference.T if reverse else reference, 3e-5)
    return dict(max_abs=err, launches=1)


def lognormal(seed, mem, reverse):
    name = "ops.log_normal_" if reverse else "ops.log_normal"
    kernel = load_op(name, "log_normal_kernel_small")
    wide = mem(torch.full((1024,), -51.0))
    small = mem(torch.full((15,), -51.0))
    # Each lane consumes one Philox counter and emits four numbers. Compare
    # the same counters, accounting for the four distinct destination strides.
    with use("off"):
        kernel[(1,)](wide, 1024, 0.5, 0.5, seed, 16)
        torch.npu.synchronize()
    ref = wide.cpu().view(4, 256)[:, :4].contiguous().view(-1)[:15]
    if not (ref > 0).all():
        raise AssertionError("incomplete native reference")
    kernel[(1,)](small, 15, 0.5, 0.5, seed, 16, BLOCK=4)
    from device_distributions import reference

    oracle = torch.tensor(
        reference("log_normal", seed, 16, 15, 4, 0.5, 0.5, source=True),
        dtype=torch.float32,
    )
    exact = torch.tensor(
        reference("log_normal", seed, 16, 15, 4, 0.5, 0.5), dtype=torch.float32
    )
    err = compare(small, oracle, 3e-5)
    # The native 3.5 build can produce a different counter stream. Retain
    # its discrepancy separately from the ten-round CPU Philox assertion.
    return dict(
        max_abs=err,
        launches=1,
        counters=4,
        module=name,
        math_max_abs=float((small.cpu() - exact).abs().max()),
        native_max_abs=float((ref - oracle).abs().max()),
        native_matches=bool(torch.allclose(ref, oracle, atol=3e-5, rtol=3e-5)),
    )


def sort_single(seed, mem, reverse):
    errors = {}
    for name, dtype in (
        ("_argsort_normal_narrow_sort", torch.float16),
        ("_argsort_medium_lsd_local", torch.float32),
    ):
        x = torch.tensor([5.0, -3.0, 7.0, 5.0, -2.0, 0.0, 2.0], dtype=dtype)
        x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))]
        dst = mem(torch.full((7,), -1, dtype=torch.int64))
        kernel = load_op("argsort", name)
        kernel[(1,)](mem(x), dst, 7, (1,), (7,), 1, (7,), 1, 8, 3, reverse, 1)
        errors[name] = compare(dst, torch.argsort(x, descending=reverse, stable=True))
    return dict(max_abs=errors, launches=2)


def sort_chain(seed, mem, reverse, wide=False):
    n = 15
    x = torch.tensor(
        [9, -2, 0, 7, -2, -5, 3, 1, -2, -5, 3, 9, 11, -43, 5], dtype=torch.int64
    )
    if wide:
        x[3] += 2**53
        x[13] -= 2**47
        x[0] = 2**32 - 1
        x[5] = -(2**32)
    else:
        x = x.float()
        x[3] = 0.25
    x = x[torch.randperm(n, generator=torch.Generator().manual_seed(seed))]

    def work(size=n):
        return mem(torch.full((size,), -51, dtype=torch.int32))

    prefix = "_argsort_int64_" if wide else "_ascend_fp32_"
    tiles = load_op("argsort", prefix + "merge_tiles")
    part = load_op("argsort", prefix + "partition_batch")
    merge = load_op("argsort", prefix + "merge_pass")
    src = mem(x.view(torch.int32) if wide else x)
    keys = [work(), work()] if wide else [work()]
    idx = work()
    cuts = work(2)
    tiles[(2,)](src, *keys, idx, n, 2, (1,), (n,), 1, 8, 3, reverse, 1)
    first = torch.argsort(x[:8], descending=reverse, stable=True)
    second = torch.argsort(x[8:], descending=reverse, stable=True) + 8
    compare(idx, torch.cat((first, second)).int())
    part[(1, 1)](*keys, cuts, n, 8, 8, 2, 4, 3)
    final = torch.argsort(x, descending=reverse, stable=True)
    c = int((final[:8] < 8).sum())
    compare(cuts, torch.tensor([0, c], dtype=torch.int32))
    dst = work()
    outputs = [work() for _ in keys]
    if wide:
        merge[(2,)](*keys, idx, cuts, *outputs, dst, n, 8, 8, 3, 1, 3)
    else:
        merge[(2,)](
            *keys, idx, cuts, *outputs, dst, n, 8, 8, 3, 3, (1,), (n,), 1, False, 1
        )
    err = compare(dst, final.int())
    for k, out in zip(keys, outputs):
        compare(out, k.cpu()[torch.argsort(idx.cpu())][final])
    return dict(max_abs=err, launches=3, cut=c)


def truncate(seed, mem, reverse):
    op = load_op("_trunc_inplace", "_truncate_dma")
    ref = torch.randn(8, generator=torch.Generator().manual_seed(seed)).half() * 5
    src = mem(ref)
    dst = src if reverse else mem(torch.zeros_like(ref))
    op[(1,)](src, dst, 8, 4, 2, False)
    if not reverse:
        compare(src, ref)
    return dict(max_abs=compare(dst, ref.trunc()), launches=1)


def fill_index(seed, mem, reverse):
    op = load_op(
        "index_fill", "index_fill_contiguous_scalar_small_inner_blockptr_kernel"
    )
    idx = torch.tensor([1, -1] if reverse else [0, -2], dtype=torch.int32)
    start = torch.randn(1, 4, 2, generator=torch.Generator().manual_seed(seed)).half()
    out = mem(start)
    op[(1, 1)](out, mem(idx), 1.25, 1, 4, 2, 2, True, 1, 2)
    start[:, idx.long(), :] = 1.25
    return dict(max_abs=compare(out, start), launches=1)


def multinomial(seed, mem, reverse):
    from device_distributions import uniforms

    op = load_op("multinomial", "multinomial_with_replacement")
    cdf = torch.tensor([0.1, 0.25, 0.65, 1.0])
    samples = 2
    offset = 11 if not reverse else 2**33 + 11
    rv = torch.tensor(
        [min(uniforms(seed, offset + i)[0] + 0.0001, 0.9999) for i in range(samples)]
    )
    dst = mem(torch.full((samples,), -1, dtype=torch.int64))
    op[(1, 1)](mem(cdf), dst, 4, samples, seed, offset, samples)
    return dict(max_abs=compare(dst, torch.searchsorted(cdf, rv)), launches=1)


CASES = dict(
    truncate=truncate,
    fill=fill_index,
    multinomial=multinomial,
    take=take_rows,
    logadd=logadd,
    lognormal=lognormal,
    single=sort_single,
    fp32=sort_chain,
    i64=lambda *args: sort_chain(*args, wide=True),
)


def run(folder, cases, *, registry=CASES):
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate one NPU")
    folder.mkdir(exist_ok=False, parents=True)
    results = []
    failed = []
    with use("agent"):
        for case in cases:
            for seed, reverse in ((121, False), (397, True)):
                mem = Guarded()
                before = stats().get("agent_launch", 0)
                try:
                    record = registry[case](seed, mem, reverse)
                    torch.npu.synchronize()
                    count = stats().get("agent_launch", 0) - before
                    if record["launches"] != count:
                        raise AssertionError(
                            f"expected {record['launches']} Agent IR launches, got {count}"
                        )
                    mem.check()
                    row = dict(
                        case=case,
                        seed=seed,
                        reverse=reverse,
                        guard=64,
                        status="passed",
                        **record,
                    )
                except Exception as exc:
                    import traceback

                    traceback.print_exc()
                    row = dict(
                        case=case,
                        seed=seed,
                        reverse=reverse,
                        status="failed",
                        error=str(exc)[:1024],
                    )
                    failed.append(case)
                print(row, flush=True)
                results.append(row)
                (folder / "results.json").write_text(json.dumps(results, indent=2))
                if row["status"] == "failed":
                    break
    if failed:
        raise RuntimeError(f"failed specializations {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--select", nargs="+", choices=tuple(CASES), default=list(CASES)
    )
    args = parser.parse_args()
    run(args.output, args.select)
