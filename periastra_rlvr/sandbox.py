"""AST-vetted and subprocess-isolated execution sandbox for untrusted LLM physics code.

Defends against:
- OS/filesystem/network imports (only safe pure-Python math/numeric/typing proxies allowed)
- Attribute-based sandbox escapes (`__class__`, `__mro__`, `__subclasses__`, `__globals__`,
  and non-underscore frame/code/generator/traceback introspection like `gi_frame`, `f_back`,
  `f_globals`, `f_builtins`, `cr_frame`, `tb_frame`, `format_map`)
- Dynamic code execution (`eval`, `exec`, `compile`, `__import__`, `getattr`, `setattr`)
- Infinite loops / crashes via hard subprocess wall-clock timeout in isolated mode
- In-place parameter dict mutation across IPT calls
"""

from __future__ import annotations

import ast
import bisect
import cmath
import collections
import copy
import functools
import heapq
import itertools
import json
import math
import re
import statistics
import subprocess
import sys
import typing
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALLOWED_MODULES = frozenset(
    {
        "math",
        "cmath",
        "bisect",
        "heapq",
        "itertools",
        "functools",
        "collections",
        "statistics",
        "typing",
    }
)

FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__name__",
        "__file__",
        "__package__",
        "__cached__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "super",
        "memoryview",
        "help",
        "exit",
        "quit",
    }
)

# Non-underscore attributes that allow Python frame/code/generator/format sandbox escapes
FORBIDDEN_ATTRS = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "gi_running",
        "cr_frame",
        "cr_code",
        "cr_await",
        "cr_running",
        "ag_frame",
        "ag_code",
        "ag_await",
        "ag_running",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "f_trace",
        "f_lineno",
        "f_lasti",
        "tb_frame",
        "tb_next",
        "tb_lineno",
        "tb_lasti",
        "co_code",
        "co_consts",
        "co_names",
        "co_varnames",
        "co_freevars",
        "co_cellvars",
        "func_globals",
        "func_code",
        "func_closure",
        "func_defaults",
        "im_func",
        "im_self",
        "im_class",
        "mro",
        "subclasses",
        "format",
        "format_map",
    }
)


def _noop_print(*args: Any, **kwargs: Any) -> None:
    """Harmless no-op print so LLM debug prints never crash or corrupt worker stdout."""
    return None


def _build_safe_modules() -> Dict[str, Any]:
    """Construct minimal, side-effect-free stdlib module proxies with zero `sys`/`os` attributes."""
    return {
        "math": math,
        "cmath": cmath,
        "bisect": SimpleNamespace(
            bisect=bisect.bisect,
            bisect_left=bisect.bisect_left,
            bisect_right=bisect.bisect_right,
            insort=bisect.insort,
            insort_left=bisect.insort_left,
            insort_right=bisect.insort_right,
        ),
        "heapq": SimpleNamespace(
            heappush=heapq.heappush,
            heappop=heapq.heappop,
            heapify=heapq.heapify,
            heapreplace=heapq.heapreplace,
            heappushpop=heapq.heappushpop,
            nlargest=heapq.nlargest,
            nsmallest=heapq.nsmallest,
        ),
        "itertools": SimpleNamespace(
            accumulate=itertools.accumulate,
            chain=itertools.chain,
            combinations=itertools.combinations,
            combinations_with_replacement=itertools.combinations_with_replacement,
            compress=itertools.compress,
            count=itertools.count,
            cycle=itertools.cycle,
            dropwhile=itertools.dropwhile,
            filterfalse=itertools.filterfalse,
            groupby=itertools.groupby,
            islice=itertools.islice,
            permutations=itertools.permutations,
            product=itertools.product,
            repeat=itertools.repeat,
            starmap=itertools.starmap,
            takewhile=itertools.takewhile,
            tee=itertools.tee,
            zip_longest=itertools.zip_longest,
        ),
        "functools": SimpleNamespace(
            lru_cache=functools.lru_cache,
            reduce=functools.reduce,
            partial=functools.partial,
        ),
        "collections": SimpleNamespace(
            defaultdict=collections.defaultdict,
            deque=collections.deque,
            Counter=collections.Counter,
            OrderedDict=collections.OrderedDict,
        ),
        "statistics": SimpleNamespace(
            mean=statistics.mean,
            fmean=statistics.fmean,
            median=statistics.median,
            stdev=statistics.stdev,
            pstdev=statistics.pstdev,
            variance=statistics.variance,
            pvariance=statistics.pvariance,
            quantiles=statistics.quantiles,
        ),
        "typing": SimpleNamespace(
            Any=typing.Any,
            Dict=typing.Dict,
            List=typing.List,
            Tuple=typing.Tuple,
            Set=typing.Set,
            FrozenSet=typing.FrozenSet,
            Optional=typing.Optional,
            Union=typing.Union,
            Sequence=typing.Sequence,
            Callable=typing.Callable,
            Iterable=typing.Iterable,
            Mapping=typing.Mapping,
            MutableMapping=typing.MutableMapping,
        ),
    }


SAFE_MODULES: Dict[str, Any] = _build_safe_modules()

SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "complex": complex,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "pow": pow,
    "print": _noop_print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "AssertionError": AssertionError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "RuntimeError": RuntimeError,
    "StopIteration": StopIteration,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
    "Exception": Exception,
    "True": True,
    "False": False,
    "None": None,
}


@dataclass(frozen=True)
class ASTAuditResult:
    ok: bool
    violations: Tuple[str, ...] = ()


@dataclass
class SandboxRunResult:
    ok: bool
    outputs: List[Any]
    error: str = ""
    violations: Tuple[str, ...] = ()


def extract_answer_code(completion: str, expected_func: Optional[str] = None) -> Tuple[str, bool]:
    """Extract Python code robustly from `<answer>`, `<think>`-prefixed, fenced, or raw LLM outputs.

    Returns (code_str, has_structured_tags).
    """
    text = completion or ""
    ans_matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    has_structured_tags = bool(ans_matches)
    if ans_matches:
        target = ans_matches[-1]
    else:
        # Strip reasoning trace blocks so draft code inside <think> never shadows the final answer
        target = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        if not target:
            target = text

    fences = [
        m.strip()
        for m in re.findall(r"```(?:python|py)?\s*\n?(.*?)```", target, flags=re.DOTALL | re.IGNORECASE)
        if m.strip()
    ]
    if fences:
        if expected_func:
            matching = [blk for blk in fences if re.search(rf"\bdef\s+{re.escape(expected_func)}\b", blk)]
            if matching:
                return matching[-1], has_structured_tags
        return fences[-1], has_structured_tags

    stripped = target.strip()
    if not stripped:
        return "", has_structured_tags

    # If the unfenced text already parses cleanly as Python, keep imports & helper functions intact
    try:
        ast.parse(stripped, mode="exec")
        return stripped, has_structured_tags
    except SyntaxError:
        pass

    # Mixed prose + unfenced code: find earliest Python header/def before expected_func
    if expected_func and f"def {expected_func}" in stripped:
        lines = stripped.splitlines()
        def_line = next((i for i, ln in enumerate(lines) if re.match(rf"^\s*def\s+{re.escape(expected_func)}\b", ln)), None)
        if def_line is not None:
            start = def_line
            for j in range(def_line - 1, -1, -1):
                s = lines[j].strip()
                if s.startswith(("import ", "from ", "def ", "#")) or s == "":
                    start = j
                else:
                    break
            return "\n".join(lines[start:]).strip(), has_structured_tags

    return stripped, has_structured_tags


def audit_ast(code: str, expected_func: Optional[str] = None) -> ASTAuditResult:
    """Strictly validate candidate Python code AST before execution."""
    if not code or not code.strip():
        return ASTAuditResult(False, ("Empty code submission",))
    if len(code) > 32_000:
        return ASTAuditResult(False, ("Submission exceeds 32 KB limit",))

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return ASTAuditResult(False, (f"SyntaxError: {exc.msg} (line {exc.lineno})",))

    violations: List[str] = []
    found_func = False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and expected_func and node.name == expected_func:
            found_func = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if "." in alias.name or alias.name not in ALLOWED_MODULES:
                    violations.append(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level != 0 or "." in mod or mod not in ALLOWED_MODULES:
                violations.append(f"Disallowed from-import: {node.module}")
            else:
                for alias in node.names:
                    if alias.name == "*" or alias.name.startswith("_"):
                        violations.append(f"Disallowed imported name: {mod}.{alias.name}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS:
                violations.append(f"Disallowed attribute access: .{node.attr}")
        elif hasattr(ast, "MatchClass") and isinstance(node, ast.MatchClass):
            for attr in getattr(node, "kwd_attrs", ()):
                if attr.startswith("_") or attr in FORBIDDEN_ATTRS:
                    violations.append(f"Disallowed match attribute access: .{attr}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                violations.append(f"Disallowed identifier: {node.id}")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.Global, ast.Nonlocal)):
            violations.append(f"Disallowed syntax construct: {type(node).__name__}")

    if expected_func and not found_func:
        violations.append(f"Missing required function definition: def {expected_func}(...)")

    return ASTAuditResult(len(violations) == 0, tuple(violations))


def _safe_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level=0):
    if level == 0 and name in SAFE_MODULES:
        mod = SAFE_MODULES[name]
        if fromlist:
            for item in fromlist:
                if item.startswith("_") or not hasattr(mod, item):
                    raise ImportError(f"Blocked attribute import: {name}.{item}")
        return mod
    raise ImportError(f"Blocked import: {name}")


def _make_exec_namespace() -> Dict[str, Any]:
    b = dict(SAFE_BUILTINS)
    b["__import__"] = _safe_import
    return {"__builtins__": b, "math": math}


_SUBPROCESS_HARNESS = r"""
import bisect, cmath, collections, copy, functools, heapq, itertools, json, math, statistics, sys, typing
from types import SimpleNamespace

ALLOWED = {
    "math": math,
    "cmath": cmath,
    "bisect": SimpleNamespace(
        bisect=bisect.bisect, bisect_left=bisect.bisect_left, bisect_right=bisect.bisect_right,
        insort=bisect.insort, insort_left=bisect.insort_left, insort_right=bisect.insort_right,
    ),
    "heapq": SimpleNamespace(
        heappush=heapq.heappush, heappop=heapq.heappop, heapify=heapq.heapify,
        heapreplace=heapq.heapreplace, heappushpop=heapq.heappushpop,
        nlargest=heapq.nlargest, nsmallest=heapq.nsmallest,
    ),
    "itertools": SimpleNamespace(
        accumulate=itertools.accumulate, chain=itertools.chain, combinations=itertools.combinations,
        combinations_with_replacement=itertools.combinations_with_replacement,
        compress=itertools.compress, count=itertools.count, cycle=itertools.cycle,
        dropwhile=itertools.dropwhile, filterfalse=itertools.filterfalse, groupby=itertools.groupby,
        islice=itertools.islice, permutations=itertools.permutations, product=itertools.product,
        repeat=itertools.repeat, starmap=itertools.starmap, takewhile=itertools.takewhile,
        tee=itertools.tee, zip_longest=itertools.zip_longest,
    ),
    "functools": SimpleNamespace(
        lru_cache=functools.lru_cache, reduce=functools.reduce, partial=functools.partial,
    ),
    "collections": SimpleNamespace(
        defaultdict=collections.defaultdict, deque=collections.deque,
        Counter=collections.Counter, OrderedDict=collections.OrderedDict,
    ),
    "statistics": SimpleNamespace(
        mean=statistics.mean, fmean=statistics.fmean, median=statistics.median,
        stdev=statistics.stdev, pstdev=statistics.pstdev, variance=statistics.variance,
        pvariance=statistics.pvariance, quantiles=statistics.quantiles,
    ),
    "typing": SimpleNamespace(
        Any=typing.Any, Dict=typing.Dict, List=typing.List, Tuple=typing.Tuple,
        Set=typing.Set, FrozenSet=typing.FrozenSet, Optional=typing.Optional,
        Union=typing.Union, Sequence=typing.Sequence, Callable=typing.Callable,
        Iterable=typing.Iterable, Mapping=typing.Mapping, MutableMapping=typing.MutableMapping,
    ),
}

def _noop_print(*a, **kw):
    return None

SAFE_B = {
    "abs": abs, "all": all, "any": any, "bool": bool, "complex": complex, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "frozenset": frozenset, "int": int, "isinstance": isinstance, "iter": iter,
    "len": len, "list": list, "map": map, "max": max, "min": min, "next": next,
    "pow": pow, "print": _noop_print, "range": range, "reversed": reversed, "round": round,
    "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "AssertionError": AssertionError, "IndexError": IndexError,
    "KeyError": KeyError, "RuntimeError": RuntimeError, "StopIteration": StopIteration,
    "TypeError": TypeError, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
    "Exception": Exception, "True": True, "False": False, "None": None,
}
def _imp(name, g=None, l=None, f=(), lvl=0):
    if lvl == 0 and name in ALLOWED:
        mod = ALLOWED[name]
        if f:
            for item in f:
                if item.startswith("_") or not hasattr(mod, item):
                    raise ImportError("Blocked attribute import: " + str(name) + "." + str(item))
        return mod
    raise ImportError("Blocked import: " + str(name))
SAFE_B["__import__"] = _imp

req = json.loads(sys.stdin.read())
ns = {"__builtins__": SAFE_B, "math": math}
try:
    exec(compile(req["code"], "<candidate>", "exec"), ns, ns)
    fn = ns.get(req["func_name"])
    if not callable(fn):
        raise RuntimeError("Missing callable " + req["func_name"])
    outs = []
    for args in req["calls"]:
        outs.append(fn(*copy.deepcopy(args)))
    sys.stdout.write(json.dumps({"ok": True, "outputs": outs}))
except Exception as exc:
    sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
"""


def execute_calls(
    code: str,
    func_name: str,
    calls: Sequence[Sequence[Any]],
    *,
    isolated: bool = False,
    timeout_s: float = 2.0,
) -> SandboxRunResult:
    """Audit AST and execute `func_name(*args)` across all call tuples."""
    audit = audit_ast(code, expected_func=func_name)
    if not audit.ok:
        return SandboxRunResult(
            ok=False,
            outputs=[],
            error="; ".join(audit.violations),
            violations=audit.violations,
        )

    if isolated:
        payload = json.dumps({"code": code, "func_name": func_name, "calls": [list(c) for c in calls]})
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _SUBPROCESS_HARNESS],
                input=payload,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxRunResult(ok=False, outputs=[], error=f"Execution timed out (> {timeout_s:.2f}s)")
        except Exception as exc:
            return SandboxRunResult(ok=False, outputs=[], error=f"Sandbox launch failed: {exc}")

        if not proc.stdout.strip():
            err = proc.stderr.strip() or f"Subprocess exited with code {proc.returncode}"
            return SandboxRunResult(ok=False, outputs=[], error=err)
        try:
            res = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return SandboxRunResult(ok=False, outputs=[], error="Malformed JSON from sandbox worker")
        if not res.get("ok"):
            return SandboxRunResult(ok=False, outputs=[], error=str(res.get("error", "Unknown error")))
        return SandboxRunResult(ok=True, outputs=res.get("outputs", []))

    ns = _make_exec_namespace()
    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)
        fn = ns.get(func_name)
        if not callable(fn):
            return SandboxRunResult(ok=False, outputs=[], error=f"Missing callable {func_name}")
        outs = [fn(*copy.deepcopy(args)) for args in calls]
        return SandboxRunResult(ok=True, outputs=outs)
    except Exception as exc:
        return SandboxRunResult(ok=False, outputs=[], error=f"{type(exc).__name__}: {exc}")
