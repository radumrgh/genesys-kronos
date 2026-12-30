"""Save the whole state of a running village and bring it back exactly.

Everything an engine holds is pickled as one graph, so objects that share a
random stream or a network still share it afterwards, and a module added later
is saved without any code here. Loading accepts only classes that a village is
made of, so that opening someone's database cannot run code of their choosing.
"""

from __future__ import annotations

import hashlib
import io
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

_PACKAGE = Path(__file__).resolve().parents[1]
_CLASS_PACKAGES = ("village_sim.", "torch.nn.modules.", "torch.optim.")
# Making one of these opens a database; they are always stored by name instead.
_NEVER_INSIDE = {
    "village_sim.simulation.engine.SimulationEngine",
    "village_sim.memory.store.MemoryStore",
}
_OTHER_NAMES = {
    "builtins.frozenset",
    "builtins.set",
    "builtins.int",
    "builtins.float",
    "builtins.list",
    "builtins.dict",
    "builtins.str",
    "collections.Counter",
    "collections.OrderedDict",
    "collections.defaultdict",
    "collections.deque",
    "numpy.dtype",
    "numpy.ndarray",
    "numpy._core.multiarray._reconstruct",
    "numpy._core.multiarray.scalar",
    "numpy._core.numeric._frombuffer",
    "pathlib.PosixPath",
    "pathlib.WindowsPath",
    "random.Random",
}


def _tensor(data: bytes, dtype: str, shape: tuple[int, ...], grad: bool, parameter: bool):
    value = torch.empty(0, dtype=getattr(torch, dtype))
    if data:
        value = torch.frombuffer(bytearray(data), dtype=getattr(torch, dtype))
    value = value.reshape(shape)
    return torch.nn.Parameter(value, grad) if parameter else value.requires_grad_(grad)


class _Pickler(pickle.Pickler):
    def __init__(self, file: io.BytesIO, outside: dict[str, Any]) -> None:
        super().__init__(file, protocol=5)
        self._names = {id(thing): name for name, thing in outside.items()}

    def persistent_id(self, obj: Any) -> str | None:
        return self._names.get(id(obj))

    def reducer_override(self, obj: Any) -> Any:
        if not isinstance(obj, torch.Tensor):
            return NotImplemented
        if not obj.is_leaf:
            raise pickle.PicklingError("a tensor that is still part of a computation")
        flat = obj.detach().cpu().contiguous()
        return _tensor, (
            flat.numpy().tobytes(),
            str(flat.dtype).removeprefix("torch."),
            tuple(flat.shape),
            obj.requires_grad,
            isinstance(obj, torch.nn.Parameter),
        )


class _Unpickler(pickle.Unpickler):
    def __init__(self, file: io.BytesIO, outside: dict[str, Any]) -> None:
        super().__init__(file)
        self._outside = outside

    def persistent_load(self, name: str) -> Any:
        return self._outside[name]

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == (__name__, "_tensor"):
            return _tensor
        found = None
        if f"{module}.{name}" in _NEVER_INSIDE:
            pass
        elif f"{module}.{name}" in _OTHER_NAMES:
            found = super().find_class(module, name)
        elif f"{module}.".startswith(_CLASS_PACKAGES) and "." not in name:
            found = super().find_class(module, name)
            if not isinstance(found, type) or found.__module__ != module:
                found = None
        if found is None:
            raise pickle.UnpicklingError(f"{module}.{name} is not part of a village")
        return found


def dump_state(state: dict[str, Any], outside: dict[str, Any]) -> bytes:
    """Pickle a state; objects in ``outside`` are stored by name, not by value."""
    buffer = io.BytesIO()
    _Pickler(buffer, outside).dump(state)
    return buffer.getvalue()


def load_state(blob: bytes, outside: dict[str, Any]) -> dict[str, Any]:
    return _Unpickler(io.BytesIO(blob), outside).load()


@lru_cache(maxsize=1)
def code_version() -> str:
    """Identifies the code whose objects a state holds.

    Old objects inside new code could fail much later or behave in a way that
    neither version would, so a state is only used by the code that wrote it.
    """
    digest = hashlib.blake2b(torch.__version__.encode(), digest_size=16)
    for path in sorted(_PACKAGE.rglob("*.py")):
        digest.update(path.relative_to(_PACKAGE).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()
