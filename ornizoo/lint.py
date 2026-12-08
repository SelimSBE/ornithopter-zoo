"""``ornizoo check models/<name>``: validate a model before opening a pull request.

Three checks:

1. ``model.yaml`` parses and obeys the fairness rules (``ornizoo.spec``),
   and its ``name:`` is the folder name (folders starting with ``_`` excepted).
2. ``controller.py`` passes a static lint (:func:`lint_controller`): it only
   imports from ``ALLOWED_MODULES``, never mentions ``BANNED_NAMES``, and
   defines ``class Controller`` with an ``act`` method.
3. A 1 s smoke flight from (0, 0, 20) m runs without exceptions or NaN.

IMPORTANT: this is a COURTESY LINT, NOT A SECURITY SANDBOX. It catches honest
mistakes (stray debug file writes, heavy imports, a missing ``act``) and keeps
controllers self-contained and reproducible, but Python offers endless ways to
evade an AST check. Untrusted controllers must only ever run in an isolated
environment (the CI job with no secrets and no network is the real boundary).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

#: Top-level modules a controller may import from (submodules included).
ALLOWED_MODULES = ("math", "numpy", "dataclasses", "typing", "ornizoo", "__future__")

#: Names a controller must not use (as a call, attribute, import or identifier).
BANNED_NAMES = ("open", "exec", "eval", "compile", "__import__", "os", "subprocess",
                "socket", "sys", "importlib", "builtins", "__builtins__", "globals",
                "breakpoint", "input")

SMOKE_SECONDS = 1.0


def lint_source(source: str, filename: str = "controller.py") -> list[str]:
    """Problems found in controller source code (empty list = OK)."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as err:
        return [f"{filename}:{err.lineno}: syntax error: {err.msg}"]

    problems = []

    def report(node, message):
        problems.append(f"{filename}:{getattr(node, 'lineno', '?')}: {message}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    report(node, f"import of '{alias.name}' is not allowed "
                                 f"(allowed: {', '.join(ALLOWED_MODULES)})")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                report(node, "relative imports are not allowed: keep the controller in one file")
            elif (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                report(node, f"import from '{node.module}' is not allowed "
                             f"(allowed: {', '.join(ALLOWED_MODULES)})")
            for alias in node.names:
                if alias.name in BANNED_NAMES:
                    report(node, f"use of '{alias.name}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            report(node, f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_NAMES:
            report(node, f"use of '.{node.attr}' is not allowed")

    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    if "Controller" not in classes:
        problems.append(f"{filename}: must define a top-level 'class Controller'")
    elif not _defines_act(classes["Controller"], classes):
        report(classes["Controller"], "class Controller must define an 'act(self, obs)' method")
    return problems


def _defines_act(cls: ast.ClassDef, classes: dict, seen=()) -> bool:
    """True if ``cls`` or a base class defined in the same file has ``act``."""
    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "act"
           for n in cls.body):
        return True
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id in classes and base.id not in seen:
            if _defines_act(classes[base.id], classes, seen + (cls.name,)):
                return True
    return False


def lint_controller(path: str | Path) -> list[str]:
    """Lint ``controller.py`` (or the one inside a model folder)."""
    path = Path(path)
    if path.is_dir():
        path = path / "controller.py"
    if not path.is_file():
        return [f"{path}: file not found"]
    return lint_source(path.read_text(encoding="utf-8"), str(path))


def check_model(folder: str | Path, smoke_seconds: float = SMOKE_SECONDS) -> list[str]:
    """All checks on a model folder; returns the problems (empty = OK).
    The controller is only imported and flown if the static lint passes."""
    from .loader import check_name, load_model, resolve_model_path
    from .spec import ModelSpec

    try:
        folder = resolve_model_path(folder)
    except FileNotFoundError as err:
        return [str(err)]
    problems = []
    try:
        check_name(ModelSpec.from_yaml(folder / "model.yaml"), folder)
    except Exception as err:  # noqa: BLE001 - SpecError, YAML errors...
        problems.append(f"model.yaml: {err}")
    problems += lint_controller(folder)
    if problems:
        return problems
    return _smoke_flight(load_model, folder, smoke_seconds)


def _smoke_flight(load_model, folder, seconds: float) -> list[str]:
    """Fly the start of the gust challenge (calm air, real task dict and
    observations): only exceptions and NaN are problems, not a crash."""
    from .challenges import gust
    from .challenges.common import ControllerError

    try:
        entry = load_model(folder)
    except Exception as err:  # noqa: BLE001
        return [f"loading the model failed: {type(err).__name__}: {err}"]
    try:
        _, track = gust.run_seed(entry, seed=gust.SEEDS[0], duration=seconds)
    except ControllerError as err:
        return [f"smoke flight: {err}"]
    if not all(math.isfinite(v) for v in track[-1]):
        return ["smoke flight: the state became NaN"]
    return []


# --- CLI ----------------------------------------------------------------------------------

def add_check(subparsers) -> None:
    p = subparsers.add_parser("check", help="validate a model's spec and lint its controller")
    p.add_argument("model", help="model folder, e.g. models/crow")
    p.set_defaults(func=cmd_check)


def cmd_check(args) -> None:
    problems = check_model(args.model)
    if problems:
        for problem in problems:
            print(problem)
        raise SystemExit(f"{len(problems)} problem(s) found in {args.model}")
    print(f"{args.model}: OK (spec valid, controller lint clean, "
          f"{SMOKE_SECONDS:g} s smoke flight passed)")
