# Ascend TLE integration and coverage checks

The opt-in implementation lives in [the Ascend backend](../../src/flag_gems/runtime/backend/_ascend/tle). It connects FlagGems to a FlagTree 3.5 build that exposes `JITFunction.launch_adapter`, TLE memory staging and `triton.experimental.tle.agent`. The latter translates Common IR, checks the schedule against the selected FlagEvoCompiler Ascend SDK and builds the device library. Use the SDK lock under `test/CommonIR/agent` in the matching FlagTree checkout.

## Run a small end-to-end check

Use an existing CANN environment and expose one idle Ascend card to the process. Check occupancy before the run and make sure the container maps the intended physical device. The example assumes Bash, Python 3.11 and an already built FlagTree. Set `FG` and `FT` to the repository roots and `SDK` to the directory containing `cake_ir`. A wheel installation can use the installed Triton tree instead of `$FT/python` if the extension and Python files come from the same build.

```bash
npu-smi info
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export FLAGTREE_BACKEND=ascend
TOOLS="$FG/tools/tle"
QA="$FT/test/CommonIR/agent"
RUN=$(mktemp -d)
export PYTHONPATH="$FT/python:$SDK:$FG/src:$QA:$TOOLS:$FT/python/triton/experimental/tle:${PYTHONPATH:-}"
export FLAGGEMS_TLE_CACHE="$RUN/cache"
export TRITON_CACHE_DIR="$RUN/triton"
python - <<'PY'
import torch, torch_npu, triton, triton._C.libtriton, flag_gems, cake_ir
from triton.experimental.tle import backends
from triton.runtime import JITFunction
assert triton.__version__.startswith("3.5.")
assert backends.BACKEND == "ascend" and flag_gems.vendor_name == "ascend"
assert hasattr(JITFunction, "launch_adapter") and torch.npu.device_count() == 1
for mod in (triton, triton._C.libtriton, flag_gems, cake_ir):
    print(mod.__file__)
print(torch.npu.get_device_name())
PY
FLAGGEMS_TLE_ROUTE=agent python "$TOOLS/device_public.py" "$RUN/public" \
    --select add.Tensor _softmax mm sort gather conv2d --seeds 23 819 \
    --case-timeout 600 --benchmark 3
```

[public_cases.txt](public_cases.txt) lists the exact overloads used for extended validation. Run subsets in fresh processes to limit compiler cache growth. For example, read the first 20 lines with `mapfile -t keys < <(head -n 20 "$TOOLS/public_cases.txt")` and pass `--select "${keys[@]}"`. Recheck schema availability after changing PyTorch.

The public test requires the exact ATen overload to be registered. It compares against CPU references, checks output storage and mutations when applicable, and requires a launch on the requested route. It saves source locations and digests of Common IR, schedule, C++ and shared library for Agent launches. Timing uses synchronized, warmed calls after the correctness trials. A new specialization in the timed section fails the test. The synchronized wall time includes dispatch. Treat it separately from a kernel-only measurement.

## Dispatch

Set `FLAGGEMS_TLE_ROUTE` **before** importing FlagGems. Use a new process to test the default registration table.

| Value | Behavior |
| --- | --- |
| `off` (default) | Leave the Ascend TLE registration and launch hooks disabled. |
| `tle` | Select the opt-in implementations and memory staging on the normal Ascend compiler route. |
| `agent` | Bind the JIT arguments, build the typed Common IR specialization, validate and launch the Agent artifact. |

- `__init__.py` installs the hooks before ATen registration. It also redirects operations whose vendor wrappers bypass their pointwise bodies. `use(...)` is a context-local switch after installation. LibEntry partitions cached plans by route.
- `pointwise.py` wraps the original scalar body with staged tensor loads and stores. `layout.py` and `windows.py` gather non-contiguous inputs and scatter writes back to the original storage. Unrelated bytes and explicit output aliases must be preserved.
- `jit.py` uses the native binder for ordinary JIT functions and recognized generated modules. `launch_policy.py` specializes known masked tiles with the same dimensions on cold and cached dispatches. It bounds the physical span of strided views in words of the actual signature type.
- The row, contraction, spatial, index and selection modules partition larger operations into bounded launches. Repeated writes use a defined reduction or report an error. `execution.py` owns process-local artifacts, specialization caching and the optional observation context. Capturing an event happens after a successful launch.

A caller can still perform host metadata operations or use framework components inside a composite operator. Check the receipts and the source of the selected implementation when establishing which computations ran on the device. A passing public call proves the exercised inputs and route only.

## Inventory and replay

```bash
python -m unittest discover -s "$TOOLS" -p 'test_*.py'
for route in off agent; do
    FLAGGEMS_TLE_ROUTE="$route" python "$TOOLS/census.py" "$RUN/$route.json"
    python "$TOOLS/inventory.py" --root "$FG" --census "$RUN/$route.json" \
        --output "$RUN/catalog-$route"
    python "$TOOLS/reachability.py" --root "$FG" --census "$RUN/$route.json" \
        --catalog "$RUN/catalog-$route" --output "$RUN/paths-$route"
done
python "$TOOLS/audit_launches.py" "$RUN/paths-agent/adapters.json" \
    "$RUN/launch-audit" --public "$RUN/public/results.json"
```

`inventory.py` reads the operator catalog and builds a stable index of JIT definitions for that checkout. `census.py` probes registration in its own process and records the selected Python implementation, runtime schema and platform features. `reachability.py` follows functions, nested closures, imports, dispatch tables and backend replacements. References to callbacks and guarded alternatives are conservative. Generated modules and dynamic pointwise bodies are tracked separately. A host-only path must have an explicit review in `host_paths.py`.

To exercise the original sources, select entries from `kernels.json`. The two capture paths have different units. Dynamic pointwise bodies use `capture_pointwise.py`. Ordinary kernels use `capture_kernels.py`. The latter can run without executing the operators. `--fixture typed` chooses concrete launch parameters, including small tiles, operand layouts, helper callers and indicator values. A profile changes input choices only. The kernel source must match its stored digest. The `imported` loader additionally executes the installed Python module, so use a trusted checkout and a dedicated environment.

```bash
KERNELS="$RUN/catalog-agent/kernels.json"
mapfile -t ids < <(python - "$KERNELS" <<'PY'
import json, sys
for i, row in enumerate(json.load(open(sys.argv[1]))):
    if row["file"] == "utils/triton_lang_helper.py" and row["symbol"] in ("_fallback_pow", "_fallback_asin"):
        print(i)
PY
)
test "${#ids[@]}" -eq 2
python "$TOOLS/capture_kernels.py" --root "$FG" --kernels "$KERNELS" \
    --fixture typed --loader source --select "${ids[@]}" --locations --output "$RUN/probes"
python -m agent.validate "$RUN/probes/data.json" "$RUN/check" \
    --workers 2 --timeout 600 --checked-elements 64 --through eject --emit
python -m agent.native "$RUN/check" "$RUN/native" --workers 2
```

For a larger sweep omit `--select` or specify a longer list of catalog indices. Use fresh output directories. A small synthetic extent for an indirect argument is meaningful only with bounds checks enabled. The compiler rejects unresolved addresses, unsafe writes and unverified schedules. The native build consumes the exact emitted schedule and C++ digests. A successful build alone does not exercise the device. Consult the matching FlagTree test README before launching the corpus tests. In particular, only use tensor trials with prepared inputs and references.

To compare a second FlagTree build, preserve a baseline `data.json` and its sibling artifacts. Run `compare_replay.py prepare` to split its captured profiles by loader. Replay each existing profile file under the new build with the corresponding `--loader` and `--profiles` options on `capture_kernels.py`. Use `compare_replay.py compare` with the baseline, a new output directory, all `--candidate` data files and matching validation `--proofs`. A changed graph, profile or Common IR needs fresh evidence. Keep both failed and successful cases.

### Recheck conditional implementations on the selected installation

Run these probes on an isolated device. They call the actual vendor and capability predicates and check the identities of functions selected at import. The checks are independent of the per-kernel compiler results.

```bash
for route in off agent; do
    FLAGGEMS_TLE_ROUTE="$route" python "$TOOLS/device_guards.py" "$RUN/guards-$route.json"
done
```

The recorded scope assumes the non-converged convolution paths, disabled native FP64, unavailable CUDA TMA and cluster paths, and three API bindings that replace placeholder or fallback definitions. A newer CANN, different vendor, missing language helper or modified dispatch predicate may invalidate these assumptions. Review the reported predicates against the census and repeat the affected captures. A failed check describes a scope change. It must not be used to drop an arithmetic kernel that can actually run.

### Compare TLE memory staging with the same specialization

Use a staged ordinary-JIT capture or merged dataset as the reference. Prepare controls independently of cross-version comparisons. Keep the same build, target, source tree and Agent intrinsics on both sides. The test varies only the automatic TLE staging option. The generated pointwise wrappers use explicit TLE operations and have their own validation.

```bash
python "$TOOLS/compare_replay.py" prepare "$RUN/merged/data.json" \
    "$RUN/staging-profiles" --staging-controls
batches=()
for loader in source imported; do
    file="$RUN/staging-profiles/$loader.json"
    [ -f "$file" ] || continue
    python "$TOOLS/capture_kernels.py" --root "$FG" \
        --kernels "$RUN/catalog-agent/kernels.json" --loader "$loader" \
        --profiles "$file" --no-stage-memory --output "$RUN/control-$loader"
    batches+=("$RUN/control-$loader/data.json")
done
python "$TOOLS/audit_staging.py" "$RUN/merged/data.json" "$RUN/staging" \
    --controls "${batches[@]}"
```

The merge and coverage tools reject control data. Review `staging.csv` separately. An identical result has the same Common IR digest and normalized graph. Normalization removes SSA numbering and source-line differences and recognizes a single private UB allocation, one write and one immutable read in that order in the same block with matching tensor and buffer types. A second use of the buffer, writable view, cast or mismatched shape cannot be erased as a private round trip. The comparison retains operand order, masks, values for inactive lanes, attributes, results and control-flow edges. Check all differences and control capture failures before interpreting a match rate. A match does not prove numerical correctness.

To distinguish frontend differences from changes introduced during TTIR optimization, repeat just the review rows. The callback snapshots the verified module before canonicalization. Both canonical digests, loader identities and specialization values must match the first experiment.

```bash
pairs=()
for loader in source imported; do
    profile="$RUN/staging/review-$loader.json"
    [ -f "$profile" ] || continue
    args=(--root "$FG" --kernels "$RUN/catalog-agent/kernels.json"
          --loader "$loader" --profiles "$profile" --initial)
    python "$TOOLS/capture_kernels.py" "${args[@]}" --output "$RUN/early-$loader"
    python "$TOOLS/capture_kernels.py" "${args[@]}" --no-stage-memory \
        --output "$RUN/early-control-$loader"
    pairs+=(--initial-pair "$RUN/early-$loader/data.json" "$RUN/early-control-$loader/data.json")
done
python "$TOOLS/audit_staging.py" "$RUN/merged/data.json" "$RUN/staging-final" \
    --controls "${batches[@]}" "${pairs[@]}"
```

The second report keeps the original review count. Inspect `initial.csv` to see which normalized graphs agree before optimization. The `pre_pass` finding marks an initial match. Normalization can move an exact dot padding hint back to its sole load before comparison. `unused_offsets` covers unused scalar `arith.addi` operations immediately following `tt.advance`. `bounded_copy` counts positional changes from GM/UB copies to range-masked transfers in the same blocks and directions. It checks the zero fill for an inactive read and the tile source for a write. The earlier `tile.copy` node does not retain the Python extents. Check these inputs, addresses and output guards independently on the device. All three findings leave the original review rows visible. Treat other copy changes and unprojected graphs separately.

### Trace source calls to Common IR

Both capture commands accept `--locations`. This adds a separate debug dump and digest. The canonical dump remains free of debug names. For the two probes above, use the following command.

```bash
python "$TOOLS/audit_sites.py" --root "$FG" --catalog "$RUN/catalog-agent" \
    --data "$RUN/probes" --output "$RUN/call-sites"
```

To check a replay against a completed `audit_coverage.py` run, add `--coverage <coverage-directory>`. Give `--data` all successful capture directories, with one copy of each definition. The join uses source file, definition line and symbol. The dynamic capture index is local to the pointwise loader. A changed source, mismatched SSA, stale specialization or altered debug dump invalidates the result.

`sites.csv` lists every classified call. Lines start at one, columns at zero relative to the dedented JIT source. The `direct` and `via_call` columns retain the nearest matching debug location and inlined caller respectively. The compiler may report a store at the location of its last argument. The `compatible` column uses the opcode and available intrinsic attributes to identify a unique compatible enclosing call. In a nested permute and store this distinguishes `tt.trans` from `tt.store`. Ambiguous matches are left empty. The numbered examples refer to `common.mlir` in the stated capture. The normalized names `agent.local_*` are private-memory decodings in the SSA reader. `by_primitive.csv` aggregates this evidence. Constants, eliminated branches, multi-operation formulas, metadata and other compile-time calls may lack a direct opcode. A location match does not establish runtime execution.

### Compare SDK capabilities against actual SSA uses

Run the FlagTree `agent.compat` check in the matching checkout and use its `impact.json`. Also supply the completed coverage ledger and all original captures used by that ledger. In this example `ORDINARY` is the directory produced by `merge_captures.py` and `POINTS` is the pointwise capture directory.

```bash
python "$TOOLS/migration_candidates.py" --impact "$RUN/compat/impact.json" \
    --coverage "$RUN/coverage" --data "$ORDINARY" "$POINTS" \
    --output "$RUN/migration"
```

The scanner requires a clean replay, matching inputs and an accepted candidate lock. It only proposes sites for newly added vector capabilities. For a multiply followed by an add it requires a direct operand edge. A ReLU pattern needs a positive-zero bound. A leaky ReLU suggestion must reuse the compared value in both the selection and the product. For a block gather the integer offset must depend on a loaded tensor. The scanner can follow a private tile with one write and no escaping view. These are necessary review signals. Check block granularity, aliasing, rounding, NaN behavior and mask encodings at the target before implementing any replacement.

The output records a Common IR line, SSA inputs, relevant producers, consumers, enclosing operator IDs and current proof status. `summary.json` counts covered and unknown features separately by name. A new feature without a matcher remains visible. This tool writes no compiler changes and does not assign speedups or correctness to candidates.

### Direct kernel and short-row checks

Use `audit_trials.py` to reconcile the regular JIT entries of a coverage run with their compiled libraries and every direct device trial. Supply disjoint kernel sets per file. For a rerun, select the latest checked record and corresponding build, retaining unsuccessful attempts separately. For example, for a single batch with four seeds run the following command.

```bash
python "$TOOLS/audit_trials.py" "$RUN/coverage" "$RUN/trial-audit" \
    --native "$RUN/native/results.json" --device "$RUN/checks/results.json" \
    --arch "$DEVICE_NAME" --seeds 121 122 123 124 --guard 64
```

A numerical trial must include every output port written by the reference. Preserved lanes, deliberately inactive pages and assertion-only kernels have separate counters. The independent oracle column identifies an additional mathematical check alongside SSA replay. The pointwise audit uses its own index mapping and checks.

For 16-bit mode rows of length 256 through 1024 the Agent adapter compares candidates in batches. A wide batch uses 32 queries and canonicalizes signed zeros once in the padding step. Each score packs the inverse count and an ordered key. Padding is removed from the zero count before tie-breaking. The original histogram handles longer rows, avoiding quadratic work. `device_histogram.py --output <new-path>` exercises representative lengths, ties, signs of zero, subnormal words and NaN singletons. Add `--partitioned` to exercise the reference histogram directly. Always check the reported launch count with the values and first indices.

### Verify exact overloads separately from other calls

`device_exports.py` calls public Python functions directly, including generated backward paths. `device_adapters.py` uses additional dispatch scenarios. Neither is an extra ATen registration. Use the same isolated device and cache settings as above. The audit below expects one disjoint set of successful result files. The example uses the smoke-test result from the first section.

```bash
FLAGGEMS_TLE_ROUTE=agent python "$TOOLS/device_exports.py" "$RUN/exports" \
    --select index_backward topk_backward --seeds 23 819 --benchmark 3
FLAGGEMS_TLE_ROUTE=agent python "$TOOLS/device_adapters.py" "$RUN/edges" --select mm
python "$TOOLS/audit_runs.py" "$RUN/paths-agent/adapters.json" "$RUN/runs" \
    --arch "$DEVICE_NAME" --public "$RUN/public/results.json" \
    --boundary "$RUN/edges/results.json" --exports "$RUN/exports/results.json" \
    --seeds 23 819 --minimum 3
```

For the extended run, provide all exact batches after `--public` and add `--manifest "$TOOLS/public_cases.txt"`. The checker requires the selected seeds exactly once, complete launch receipts, the expected architecture, resolvable source positions and unchanged source digests. It rejects duplicate rows and checks the medians against the synchronized samples. `runs.csv` keeps warm timing repetitions separate from numerical launch counts. `triton_median_ms` is optional and applies to the non-mutating subset. Event and wall times include the public call and can include more than one launch. Do not use an aggregate over unrelated operations as a speedup.

### Separate forward, adjoint and framework evidence

Use fresh outputs and the same devices, sources and SDK for each suite. The source of a registered callable can be shared across several overloads. A catalog entry such as `unsafe_index_put_backward` may point at a forward registration such as `_unsafe_index_put`. Look for an independently called adjoint and for gradients through a graph separately.

```bash
python "$TOOLS/device_capabilities.py" "$RUN/features.json"
python "$TOOLS/device_autograd.py" "$RUN/reference" --cpu-only
export FLAGGEMS_TLE_ROUTE=agent
python "$TOOLS/device_autograd.py" "$RUN/graph" --select mm narrow_copy _unsafe_index_put
python "$TOOLS/device_views.py" "$RUN/view"
python "$TOOLS/device_framework.py" "$RUN/framework"
```

- `device_exports.py` compares Python exports with independent array formulas or vector-Jacobian products computed by PyTorch CPU. Cache writers return no tensor, so both modified slots and untouched slots are compared. Matrix adjoints exercise the optional gradient masks. Use `--benchmark 3` to record warm calls.
- `device_autograd.py` isolates each registered forward and differentiates its result with respect to the original inputs. It records launch evidence separately in both phases. A passed gradient check may have zero Agent launches in the backward phase. `exponential_` is tested only as a Python export when vendor registration is disabled. For the short sampling cases, the draw is checked against scalar counters and a fresh generator, with an offset check. Torch CPU supplies the derivative. For `narrow_copy`, the independent differentiable reference is a clone of the corresponding view.
- `device_views.py` and `device_framework.py` check storage aliases, metadata, version changes and native composite operations without Agent launches. Their records include CPU and pinned-host paths. `device_capabilities.py` probes the prerequisite CSR tensor construction independently of a compiler run.

Run the following after creating a coverage directory from the same exact ATen result files as the run audit. Include every batch of each suite once. The first command examines the API surface, including Python exports outside the operator inventory. The second associates the resulting records with numerical evidence. Supply the complete set of paths to each flag when using multiple batches.

```bash
python "$TOOLS/audit_endpoints.py" --root "$FG" --catalog "$RUN/catalog-agent" \
    --coverage "$RUN/coverage" --census "$RUN/agent.json" "$RUN/off.json" \
    --output "$RUN/endpoints"
python "$TOOLS/audit_semantics.py" "$RUN/coverage" "$RUN/endpoints" \
    "$RUN/runs" "$RUN/semantics" --autograd "$RUN/graph/results.json" \
    --framework "$RUN/view/results.json" "$RUN/framework/results.json"
```

## Review evidence

| Evidence | What it establishes |
| --- | --- |
| `evidence.csv`, `autograd.csv` | Exact forward and adjoint calls, framework-only paths and separate graph measurements. `forward_only` does not measure a derivative. |
| `endpoints.csv`, `bindings.csv` | Registration, name binding, stock and opt-in entry points. Hardware guards and generic legacy APIs stay visible. |
| `operators.csv`, `schemas.csv` | Which catalog entries have registrations, explicit implementations, known host operations and public device trials. One key can serve several entries. |
| `aliases.csv` (when present) | A different key selects the same live Python function or the same routed implementation. Related names include forward operations used to locate gradient paths. These links never transfer passing trials between keys. |
| `jit.csv`, `primitives.csv` | Capture and strict schedule status for a concrete specialization of each enclosing function. A branch inside it can still be inactive. |
| `launches.csv` | Launch receipts tied to source, schedule, generated code and library. Repeated launches retain their count. |
| `adapters.csv` | Directly launched kernels, referenced helpers and unobserved definitions. A syntactic helper reference is weaker evidence than a launch. |

`audit_coverage.py` joins the Agent catalog, Agent census, Agent and default reachability tables, audited pointwise rows and ordinary captures. It accepts one or more validation files through `--proofs`. Use `--device` for direct kernel checks and `--public` for exact schema trials. When giving `--adapters`, every selected launch must have a valid receipt and an unmodified source. `device_adapters.py` emits additional named boundary scenarios. Include them in a separate `audit_launches.py` or `audit_runs.py` run, keeping exact ATen counts independent of shape variants.

The runtime checks apply to one platform and to the selected shapes, types and strides. An operation that only manipulates metadata, a missing schema, a compiler diagnostic and a skipped hardware-specific branch are distinct outcomes. Recheck them on any new CANN, PyTorch, SDK or SoC combination.
