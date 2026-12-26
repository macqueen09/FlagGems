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

"""Match each actual Agent device launch with its source and checked artifacts."""

import hashlib
import json
from collections import Counter
from pathlib import Path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _location(kernel):
    fn = getattr(kernel, "fn", kernel)
    symbol = getattr(fn, "__name__", type(fn).__name__)
    code = getattr(fn, "__code__", None)
    if code is None:
        return {"symbol": symbol}
    path = Path(code.co_filename)
    result = {"symbol": symbol, "line": code.co_firstlineno}
    if "flag_gems" in path.parts:
        index = len(path.parts) - 1 - path.parts[::-1].index("flag_gems")
        result["file"] = Path(*path.parts[index + 1 :]).as_posix()
        if path.is_file():
            result["sha256"] = _sha(path)
    else:
        # Generated modules live outside the source tree. Preserve their
        # actual Python text so a host audit can check both hash and symbol.
        import linecache

        from flag_gems.runtime.backend._ascend.tle.generated import is_generated

        if is_generated(kernel):
            raw = "".join(linecache.getlines(code.co_filename))
            if not raw:
                raise ValueError("generated source missing")
            result.update(
                generated=raw, sha256=hashlib.sha256(raw.encode()).hexdigest()
            )
    return result


def _inspect(folder, kernel, body):
    info = json.loads((folder / "artifact.json").read_bytes())
    verification = json.loads((folder / "verification.json").read_bytes())
    if (
        info["route"] != "agent"
        or info["returncode"] != 0
        or verification["status"] != "valid"
    ):
        raise ValueError("unverified Agent IR launch")
    record = {
        "kernel": _location(kernel),
        "soc": info["soc"],
        "symbol": info["symbol"],
        "verification": verification["status"],
    }
    if body is not None:
        record["body"] = _location(body)
    for key, name in [
        ("common", "common.mlir"),
        ("schedule", "schedule.json"),
        ("cpp", info["source"]),
        ("so", info["library"]),
    ]:
        if _sha(folder / name) != info[key]:
            raise ValueError(f"launch artifact changed: {key}")
        record[key] = info[key]
    return record


def receipts(events, launches):
    """Attribute all calls, preserving multiplicity for repeated specializations."""
    if len(events) != launches:
        raise ValueError("launch count disagrees with the context-local trace")
    counts = Counter(item[0] for item in events)
    records = {}
    for folder, kernel, body in events:
        if folder not in records:
            records[folder] = dict(_inspect(folder, kernel, body), count=counts[folder])
    return list(records.values())
