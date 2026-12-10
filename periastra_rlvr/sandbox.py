"""AST-vetted and subprocess-isolated execution sandbox for untrusted LLM physics code.

Defends against:
- OS/filesystem/network imports (only `math` is permitted)
- Attribute-based sandbox escapes (`__class__`, `__mro__`, `__subclasses__`, `__globals__`, etc.)
- Dynamic code execution (`eval`, `exec`, `compile`, `__import__`, `getattr`, `setattr`)
- Infinite loops / crashes via hard subprocess wall-clock timeout in isolated mode
"""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALLOWED_MODULES = frozenset({"math"})

FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__name__",
        "__file__",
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

SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
    "RuntimeError": RuntimeError,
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
    """Extract Python code from <answer>...</answer> or fenced ```python``` blocks.

    Returns (code_str, has_structured_tags).
    """
    text = completion or ""
    has_think_answer = bool(
        re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    )
    target = text
    m_ans = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if m_ans:
        target = m_ans.group(1)

    m_fence = re.search(r"```(?:python|py)?\s*(.*?)```", target, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        return m_fence.group(1).strip(), has_think_answer

    if expected_func and f"def {expected_func}" in target:
        idx = target.index(f"def {expected_func}")
        return target[idx:].strip(), has_think_answer

    return target.strip(), has_think_answer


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
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_MODULES:
                    violations.append(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if node.level != 0 or root_mod not in ALLOWED_MODULES:
                violations.append(f"Disallowed from-import: {node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                violations.append(f"Disallowed private/dunder attribute access: .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                violations.append(f"Disallowed identifier: {node.id}")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.Global, ast.Nonlocal)):
            violations.append(f"Disallowed syntax construct: {type(node).__name__}")

    if expected_func and not found_func:
        violations.append(f"Missing required function definition: def {expected_func}(...)")

    return ASTAuditResult(len(violations) == 0, tuple(violations))


def _safe_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level=0):
    if level == 0 and name == "math":
        return math
    raise ImportError(f"Blocked import: {name}")


def _make_exec_namespace() -> Dict[str, Any]:
    b = dict(SAFE_BUILTINS)
    b["__import__"] = _safe_import
    return {"__builtins__": b, "math": math}


_SUBPROCESS_HARNESS = r"""
import json, math, sys

ALLOWED = {"math": math}
SAFE_B = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "pow": pow, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError, "RuntimeError": RuntimeError,
    "Exception": Exception, "True": True, "False": False, "None": None,
}
def _imp(name, g=None, l=None, f=(), lvl=0):
    if lvl == 0 and name in ALLOWED:
        return ALLOWED[name]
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
        outs.append(fn(*args))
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
        outs = [fn(*args) for args in calls]
        return SandboxRunResult(ok=True, outputs=outs)
    except Exception as exc:
        return SandboxRunResult(ok=False, outputs=[], error=f"{type(exc).__name__}: {exc}")
