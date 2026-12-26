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

"""Load selected JIT definitions from a trusted checkout for host-only compilation.

Do not import FlagGems itself in this mode. Preserve the original filenames,
Python signatures and JIT body text. Skip autotune, device discovery, launch
wrappers and nonliteral module initialization. Missing dependencies are errors.
"""

import ast
import math
from importlib import import_module
from types import ModuleType

import triton
from inventory import name


def _resolve(path):
    try:
        return import_module(path)
    except ImportError:
        package, attr = path.rsplit(".", 1)
        return getattr(import_module(package), attr)


def _bindings(tree, extension):
    values = {}
    # Include optional TLE imports inside module-level try/except. Inspect
    # only explicit DSL imports, never execute the importer's control flow.
    nodes = []
    for statement in tree.body:
        if isinstance(statement, ast.Try):
            nodes.extend(
                x for x in statement.body if isinstance(x, (ast.Import, ast.ImportFrom))
            )
        else:
            nodes.append(statement)
    # Conditional TLE imports may also appear inside a feature test or
    # a delayed import function. Bind only this project's real DSL module.
    nodes.extend(
        s
        for s in ast.walk(tree)
        if isinstance(s, ast.Import)
        and all(p.name.startswith("triton.experimental.tle") for p in s.names)
    )
    nodes.extend(
        s
        for s in ast.walk(tree)
        if isinstance(s, ast.ImportFrom)
        and (s.module or "").startswith("triton.experimental.tle")
    )
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for part in node.names:
                path = module + "." + part.name
                key = part.asname or part.name
                if (
                    path == "flag_gems.utils.triton_lang_extension"
                    or node.level
                    and path == "utils.triton_lang_extension"
                ) and extension is not None:
                    values[key] = extension
                elif path in (
                    "flag_gems.utils.tl_extra_shim",
                    "flag_gems.utils.triton_lang_helper.tl_extra_shim",
                ):
                    values[key] = import_module("triton.language.extra.cann.libdevice")
                elif path.startswith(("triton.language.", "triton.experimental.tle.")):
                    try:
                        values[key] = _resolve(path)
                    except (ImportError, AttributeError):
                        pass
                elif path == "triton.language":
                    values[key] = triton.language
        elif isinstance(node, ast.Import):
            for part in node.names:
                if part.name == "math":
                    values[part.asname or "math"] = math
                elif part.name == "triton" or part.name.startswith(
                    ("triton.language", "triton.experimental.tle")
                ):
                    try:
                        dependency = _resolve(part.name)
                        values[part.asname or "triton"] = (
                            dependency if part.asname else triton
                        )
                    except (ImportError, AttributeError):
                        pass
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    # Deferred Ascend initializers use "global tle" and a local import
    # alias. Resolve only the exact binding to the TLE module, without
    # touching any surrounding compiler invocations or filesystem code.
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or not any(
            isinstance(x, ast.Global) and "tle" in x.names for x in fn.body
        ):
            continue
        aliases = {
            p.asname or p.name
            for x in ast.walk(fn)
            if isinstance(x, ast.ImportFrom) and x.module == "triton.experimental"
            for p in x.names
            if p.name == "tle"
        }
        if any(
            isinstance(x, ast.Assign)
            and len(x.targets) == 1
            and name(x.targets[0]) == "tle"
            and isinstance(x.value, ast.Name)
            and x.value.id in aliases
            for x in ast.walk(fn)
        ):
            values["tle"] = _resolve("triton.experimental.tle")
    return values


def _dependencies(source, tree, extension, cache):
    """Resolve explicit, local JIT imports without running the package initializer."""
    root = next((p for p in source.parents if p.name == "flag_gems"), None)
    if root is None:
        return {}
    values = {}
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (
                node.level
                or node.module.startswith(
                    (
                        "flag_gems.ops.",
                        "flag_gems.utils.",
                        "flag_gems.runtime.backend._ascend.ops.",
                    )
                )
            )
        ):
            if node.level:
                if node.level > len(source.relative_to(root).parts) - 1:
                    continue
                target = (
                    source.parents[node.level - 1]
                    .joinpath(*node.module.split("."))
                    .with_suffix(".py")
                )
            else:
                target = root.joinpath(*node.module.split(".")[1:]).with_suffix(".py")
            if not target.is_file() or not target.resolve().is_relative_to(
                root.resolve()
            ):
                continue
            try:
                mod, _ = load(target, extension, cache=cache)
            except (ImportError, AttributeError, NameError, ValueError, SyntaxError):
                continue
            for item in node.names:
                obj = getattr(mod, item.name, None)
                if isinstance(
                    obj, (triton.runtime.JITFunction, triton.language.constexpr)
                ):
                    values[item.asname or item.name] = obj
        if not isinstance(node, ast.FunctionDef) or node.name != "_prepare":
            continue
        # Lazy CANN extensions have a documented module-level global. Bind
        # their DSL registry, with no invocation of user setup or toolchains.
        for local in node.body:
            if (
                isinstance(local, ast.ImportFrom)
                and local.module == "triton.language.extra.cann"
            ):
                for imp in local.names:
                    if imp.name == "extension":
                        values[imp.asname or "extension"] = _resolve(
                            local.module + ".extension"
                        )
                        import_module(
                            "triton.experimental.tle.language.dsa.ascend.custom_ops"
                        )
    return values


def load(source, extension=None, *, cache=None):
    cache = {} if cache is None else cache
    if source in cache:
        return cache[source]
    tree = ast.parse(source.read_bytes(), filename=str(source))
    module = ModuleType(source.stem)
    module.__file__ = str(source)
    ns = vars(module)
    ns.update(_bindings(tree, extension))
    functions = {}
    cache[source] = module, functions
    ns.update(_dependencies(source, tree, extension, cache))
    for statement in tree.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        ):
            try:
                v = _constant(statement.value, ns)
                ns[statement.target.id] = (
                    triton.language.constexpr(v)
                    if name(statement.annotation).endswith("constexpr")
                    else v
                )
            except (ValueError, TypeError, KeyError, ArithmeticError):
                pass
        elif isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            key = statement.targets[0]
            val = statement.value
            if isinstance(key, ast.Name) and isinstance(
                val, (ast.BinOp, ast.UnaryOp, ast.Compare)
            ):
                try:
                    ns[key.id] = _constant(val, ns)
                except (ValueError, TypeError, KeyError, ArithmeticError):
                    pass
            if (
                isinstance(key, ast.Name)
                and isinstance(val, ast.Attribute)
                and isinstance(val.value, ast.Name)
            ):
                dep = ns.get(val.value.id)
                if isinstance(dep, ModuleType) and dep.__name__.startswith(
                    "triton.language."
                ):
                    value = getattr(dep, val.attr, None)
                    if value is not None:
                        ns[key.id] = value

    # Preserve conditional source definitions by line. This loader probes
    # library capabilities, independent of the active hardware dispatch.
    def candidates(block):
        for stmt in block:
            if isinstance(stmt, ast.If):
                yield from candidates(stmt.body)
                yield from candidates(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                yield from candidates(stmt.body)
                yield from candidates(stmt.orelse)
            elif isinstance(stmt, ast.FunctionDef):
                yield stmt

    definitions = list(candidates(tree.body))
    # Some kernels guard a module-level decorator assignment for old
    # compiler releases. Accept only the same-name single-argument form.
    wrapped_constants = {
        name(x.targets[0])
        for x in ast.walk(tree)
        if isinstance(x, ast.Assign)
        and len(x.targets) == 1
        and isinstance(x.targets[0], ast.Name)
        and isinstance(x.value, ast.Call)
        and name(x.value.func) == "triton.constexpr_function"
        and len(x.value.args) == 1
        and not x.value.keywords
        and name(x.value.args[0]) == name(x.targets[0])
        and hasattr(triton, "constexpr_function")
    }
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            key = node.targets[0].id
            if name(node.value) == "tl.exp":
                ns[key] = triton.language.exp
            if (
                isinstance(node.value, ast.Call)
                and name(node.value.func) == "tl.constexpr"
                and len(node.value.args) == 1
                and not node.value.keywords
            ):
                try:
                    ns[key] = triton.language.constexpr(
                        _constant(node.value.args[0], ns)
                    )
                except (TypeError, ValueError, KeyError, ArithmeticError):
                    pass
        if (
            isinstance(node, ast.Try)
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Assign)
        ):
            stmt = node.body[0]
            if (
                name(stmt.value) == "tl.uint_to_uniform_float"
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                if hasattr(triton.language, "uint_to_uniform_float"):
                    ns[stmt.targets[0].id] = triton.language.uint_to_uniform_float
                else:
                    definitions.extend(
                        f
                        for h in node.handlers
                        for f in h.body
                        if isinstance(f, ast.FunctionDef)
                    )
    for fn in definitions:
        if not isinstance(fn, ast.FunctionDef):
            continue
        decorators = {name(d).split(".")[-1] for d in fn.decorator_list}
        if fn.name in wrapped_constants:
            decorators.add("constexpr_function")
        literal = bool(decorators & {"constexpr", "constexpr_function"})
        unwrap = fn.name == "unwrap_if_constexpr" and not decorators
        if "jit" not in decorators and not (literal or unwrap):
            continue
        fn.decorator_list = []
        try:
            # The code object retains its original lines for inspect and MLIR
            # source locations. Never execute the module or invoke the kernel.
            item = ast.Module(body=[fn], type_ignores=[])
            exec(compile(item, str(source), "exec", dont_inherit=True), ns)
            if literal:
                decorator = (
                    triton.constexpr_function
                    if "constexpr_function" in decorators
                    else triton.language.constexpr
                )
                ns[fn.name] = decorator(ns[fn.name])
                continue
            if unwrap:
                continue
            wrapped = triton.jit(ns[fn.name])
            ns[fn.name] = wrapped
            functions[fn.lineno] = wrapped
        except (TypeError, AttributeError, NameError, ValueError, SyntaxError) as exc:
            functions[fn.lineno] = exc
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Attribute)
            and stmt.value.attr in ("fn", "jit_function")
            and isinstance(stmt.value.value, ast.Name)
        ):
            helper = ns.get(stmt.value.value.id)
            if isinstance(helper, triton.runtime.JITFunction):
                ns[stmt.targets[0].id] = helper
    return module, functions


def _constant(node, ns):
    """Resolve literal DSL constants and Ascend vendor tests only."""
    import operator

    if isinstance(node, ast.Name):
        item = ns[node.id]
        if isinstance(item, triton.language.constexpr):
            return item.value
        if isinstance(item, (str, bool, int, float, tuple)):
            return item
        raise TypeError(node.id)
    if (
        isinstance(node, ast.IfExp)
        and isinstance(node.test, ast.Call)
        and name(node.test.func) == "is_amd_radeon"
        and not node.test.args
        and not node.test.keywords
    ):
        return _constant(node.orelse, ns)
    if (
        isinstance(node, ast.Call)
        and name(node.func) == "dot_input_precision"
        and len(node.args) == 1
        and not node.keywords
    ):
        from triton.backends.ascend.compiler import NPUOptions

        preferred = _constant(node.args[0], ns)
        allowed = NPUOptions.allowed_dot_input_precisions
        if not allowed or preferred in allowed:
            return preferred
        return "ieee" if "ieee" in allowed else allowed[0]
    if isinstance(node, ast.Attribute) and name(node) in (
        "device.vendor_name",
        "runtime_device.vendor_name",
        "_runtime_device.vendor_name",
        "runtime.device.vendor_name",
        "flag_gems.vendor_name",
    ):
        return "ascend"
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Call):
        call = node.value
        if (
            name(call.func) == "torch.iinfo"
            and len(call.args) == 1
            and not call.keywords
            and node.attr in ("min", "max")
        ):
            widths = {
                "torch.int8": 8,
                "torch.int16": 16,
                "torch.int32": 32,
                "torch.int64": 64,
            }
            bound = 1 << (widths[name(call.args[0])] - 1)
            return -bound if node.attr == "min" else bound - 1
    if (
        isinstance(node, ast.Call)
        and name(node.func) == "float"
        and len(node.args) == 1
        and not node.keywords
    ):
        text = _constant(node.args[0], ns)
        if str(text) in ("inf", "-inf", "nan"):
            return float(text)
    if isinstance(node, ast.UnaryOp):
        value = _constant(node.operand, ns)
        if type(value) not in (int, float, bool):
            raise TypeError("expected numeric operand")
        return {
            ast.USub: operator.neg,
            ast.UAdd: operator.pos,
            ast.Not: operator.not_,
            ast.Invert: operator.invert,
        }[type(node.op)](value)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left = _constant(node.left, ns)
        right = _constant(node.comparators[0], ns)
        cmp = {
            ast.Eq: operator.eq,
            ast.NotEq: operator.ne,
            ast.In: lambda x, y: x in y,
            ast.NotIn: lambda x, y: x not in y,
        }
        return cmp[type(node.ops[0])](left, right)
    if isinstance(node, ast.BoolOp):
        for item in node.values:
            value = _constant(item, ns)
            if bool(value) == isinstance(node.op, ast.Or):
                break
        return value
    if isinstance(node, ast.BinOp):
        left, right = _constant(node.left, ns), _constant(node.right, ns)
        if type(left) not in (int, float) or type(right) not in (int, float):
            raise TypeError("expected numeric literal")
        if isinstance(node.op, (ast.Pow, ast.LShift, ast.RShift)):
            if not (
                type(left) is int
                and type(right) is int
                and 0 <= right <= 64
                and left.bit_length() <= 64
            ):
                raise ValueError("constant exponent or shift out of range")
            return {
                ast.Pow: operator.pow,
                ast.LShift: operator.lshift,
                ast.RShift: operator.rshift,
            }[type(node.op)](left, right)
        return {
            ast.Add: operator.add,
            ast.Mult: operator.mul,
            ast.Sub: operator.sub,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
        }[type(node.op)](left, right)
    return ast.literal_eval(node)
