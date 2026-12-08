"""Load a model folder (``model.yaml`` + ``controller.py``)."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

from .spec import ModelSpec, SpecError


def check_name(spec: ModelSpec, folder: Path) -> None:
    """Ranked models (folders not starting with '_') must have ``name:`` equal
    to their folder name: results files are named after the folder and the
    leaderboards show ``name``, so the two must agree."""
    folder = Path(folder)
    if not folder.name.startswith("_") and spec.name != folder.name:
        raise SpecError(f"{folder / 'model.yaml'}: name '{spec.name}' must be the folder name "
                        f"'{folder.name}'")


@dataclass
class ModelEntry:
    spec: ModelSpec
    controller_cls: type        # the folder's ``Controller`` class
    path: Path                  # the model folder

    def make_controller(self, task: dict | None = None):
        """A fresh controller instance for one episode."""
        return self.controller_cls(self.spec, dict(task or {}))


def resolve_model_path(path_or_name: str | Path) -> Path:
    """Accept a folder path, a model.yaml path, or a bare model name that
    lives in ``./models/``."""
    path = Path(path_or_name)
    if path.name == "model.yaml":
        path = path.parent
    if not path.exists() and (Path("models") / path).is_dir():
        path = Path("models") / path
    if not (path / "model.yaml").is_file():
        raise FileNotFoundError(f"no model.yaml found in '{path}'")
    return path.resolve()


def load_model(path_or_name: str | Path) -> ModelEntry:
    """Load and validate a model: ``load_model("models/hummingbird")``.
    Raises SpecError if the spec is invalid or, for a folder not starting
    with '_', if ``name:`` differs from the folder name."""
    path = resolve_model_path(path_or_name)
    spec = ModelSpec.from_yaml(path / "model.yaml")
    check_name(spec, path)
    controller_file = path / "controller.py"
    if not controller_file.is_file():
        raise FileNotFoundError(f"model '{path.name}' has no controller.py")

    # Each model gets its own module name so models never shadow each other.
    module_name = f"ornizoo_models.{path.name}"
    module_spec = importlib.util.spec_from_file_location(module_name, controller_file)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    if not hasattr(module, "Controller"):
        raise AttributeError(f"{controller_file} must define a class named 'Controller'")
    return ModelEntry(spec=spec, controller_cls=module.Controller, path=path)
