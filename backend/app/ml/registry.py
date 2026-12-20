"""Config-driven Model Registry loading adapters from models_registry.yaml."""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

import yaml

from app.ml.base import BaseModelAdapter
from app.schemas.common import ModelInfoDTO

logger = logging.getLogger(__name__)


def _import_adapter_class(spec: str) -> type[BaseModelAdapter]:
    module_name, class_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    if not issubclass(cls, BaseModelAdapter):
        raise TypeError(f"{spec} is not a subclass of BaseModelAdapter")
    return cls


class ModelRegistry:
    """In-memory catalog of all registered inspection models."""

    def __init__(self, registry_path: Path):
        self.registry_path = registry_path
        self._adapters: dict[str, BaseModelAdapter] = {}

    def load_all(self) -> None:
        self._adapters.clear()
        if not self.registry_path.is_file():
            logger.warning("Model registry file not found: %s", self.registry_path)
            return

        with self.registry_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

        for entry in data.get("models", []):
            if not entry.get("enabled", True):
                continue
            model_id = entry["model_id"]
            try:
                adapter_cls = _import_adapter_class(entry["adapter"])
                adapter = adapter_cls(entry)
                adapter.load()
                self._adapters[model_id] = adapter
                state = "ready" if adapter.ready else f"unavailable ({adapter.unavailable_reason})"
                logger.info("Registered model '%s': %s", model_id, state)
            except Exception as exc:
                logger.exception("Failed to register model '%s': %s", model_id, exc)

    def reload_model(self, model_id: str) -> ModelInfoDTO:
        adapter = self._adapters.get(model_id)
        if adapter is None:
            raise KeyError(model_id)
        adapter.load()
        return adapter.info()

    def list_models(self) -> list[ModelInfoDTO]:
        return [adapter.info() for adapter in self._adapters.values()]

    def get(self, model_id: str) -> BaseModelAdapter | None:
        return self._adapters.get(model_id)

    def get_ready(self, model_id: str) -> BaseModelAdapter:
        adapter = self._adapters.get(model_id)
        if adapter is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        if not adapter.ready:
            raise RuntimeError(
                f"Model '{model_id}' is unavailable: {adapter.unavailable_reason}"
            )
        return adapter

    def ready_count(self) -> int:
        return sum(1 for a in self._adapters.values() if a.ready)
