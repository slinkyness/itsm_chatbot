"""docker/model_service/backend_registry.py: several manifests served by one process.

With MODEL_MANIFEST_DIR set, the service reads one `<backend>.json` manifest per backend
(e.g. tfidf.json, mbert.json, xlmr.json, byt5.json) and a /predict request names the backend
it wants. Backends load on first use and stay resident in least-recently-used order, at most
`max_resident` at a time; pinned backends are never evicted. One transformer final_model takes
1 to 4 GB of RAM on CPU, so the cap is what keeps all four selectable on a laptop.

Generic over what a load returns: the service passes its own loader, which keeps this module
free of torch and testable on its own.
"""

from __future__ import annotations

import gc
import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Generic, Iterable, Optional, TypeVar

from pydantic import ValidationError

from model_manifest import ModelManifest
from utils.logging_setup import model_logger as log

T = TypeVar("T")


def read_manifest_dir(directory: Path) -> tuple[dict[str, ModelManifest], dict[str, str]]:
    """Every `<backend>.json` in directory: (valid manifests by backend name, invalid backend
    name -> reason). One unreadable manifest leaves the other backends usable."""
    manifests: dict[str, ModelManifest] = {}
    invalid: dict[str, str] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            with open(path, encoding="utf-8") as fh:
                manifests[path.stem] = ModelManifest.model_validate(json.load(fh))
        except (OSError, ValueError, ValidationError) as exc:
            invalid[path.stem] = f"{type(exc).__name__}: {exc}"
    return manifests, invalid


class BackendRegistry(Generic[T]):
    """Lazy, size-capped cache of loaded backends keyed by backend name."""

    def __init__(
        self,
        manifests: dict[str, ModelManifest],
        loader: Callable[[str, ModelManifest], T],
        max_resident: int,
        pinned: Iterable[str] = (),
        default: Optional[str] = None,
    ) -> None:
        if not manifests:
            raise ValueError("no backend manifests to serve")
        pinned = tuple(pinned)
        unknown = sorted(set(pinned) - set(manifests))
        if unknown:
            raise ValueError(f"pinned backends {unknown} have no manifest; known: {sorted(manifests)}")
        if max_resident < 1:
            raise ValueError(f"max_resident must be at least 1, got {max_resident}")
        if len(pinned) >= max_resident and len(manifests) > len(pinned):
            raise ValueError(
                f"{len(pinned)} pinned backend(s) fill all {max_resident} resident slot(s), so the "
                f"other backends could never load; raise max_resident or pin fewer"
            )
        self._manifests = manifests
        self._loader = loader
        self._max = max_resident
        self._pinned = frozenset(pinned)
        self.default = default or (pinned[0] if pinned else sorted(manifests)[0])
        if self.default not in manifests:
            raise ValueError(f"default backend {self.default!r} has no manifest; known: {sorted(manifests)}")
        self._resident: "OrderedDict[str, T]" = OrderedDict()
        self._lock = threading.Lock()

    @property
    def names(self) -> list[str]:
        """Every backend that has a manifest, sorted, whether loaded or not."""
        return sorted(self._manifests)

    def manifest(self, name: str) -> ModelManifest:
        """The ModelManifest of backend `name`; KeyError for an unknown name."""
        return self._manifests[name]

    def is_loaded(self, name: str) -> bool:
        """True while backend `name` is resident in the cache (loaded and not evicted)."""
        return name in self._resident

    def preload_names(self) -> list[str]:
        """What start-up loads: the pinned backends, then the default."""
        return sorted(self._pinned) + ([self.default] if self.default not in self._pinned else [])

    def get(self, name: str) -> T:
        """The loaded backend, loading it (and evicting the least recently used unpinned one)
        when needed. Raises KeyError for an unknown name; a loader error propagates and
        leaves nothing half-registered."""
        if name not in self._manifests:
            raise KeyError(name)
        with self._lock:
            if name in self._resident:
                self._resident.move_to_end(name)
                return self._resident[name]
            self._make_room()
            value = self._loader(name, self._manifests[name])
            self._resident[name] = value
            return value

    def _make_room(self) -> None:
        while len(self._resident) >= self._max:
            victim = next((n for n in self._resident if n not in self._pinned), None)
            if victim is None:
                return
            del self._resident[victim]
            gc.collect()
            log.info("[backends] evicted %s to stay within %d resident backend(s)", victim, self._max)

    def describe(self) -> list[dict]:
        """One row per backend for GET /backends."""
        return [
            {
                "name": name,
                "arch": manifest.arch,
                "corpus": manifest.corpus,
                "family": manifest.family,
                "loaded": name in self._resident,
                "pinned": name in self._pinned,
                "default": name == self.default,
            }
            for name, manifest in sorted(self._manifests.items())
        ]
