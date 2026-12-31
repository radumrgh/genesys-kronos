"""A run as bytes and back, with only known classes loaded.

The valley and the mind are pickled apart. The mind's links to the valley (its eyes, and
the valley itself for a mind that may see it) are stored by name, so that after loading
they show the loaded valley and not a stale copy.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import pickle
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from village_sim import rng

_CLASS_PACKAGES = ("kronos_world.", "kronos_lab.", "torch.nn.modules.", "torch.optim.")
_OTHER_NAMES = {
    "builtins.bytearray",
    "builtins.frozenset",
    "builtins.set",
    "collections.Counter",
    "collections.OrderedDict",
    "collections.defaultdict",
    "collections.deque",
    "builtins.dict",
    "builtins.list",
    "numpy.dtype",
    "numpy.ndarray",
    "numpy._core.multiarray._reconstruct",
    "numpy._core.multiarray.scalar",
    "numpy._core.numeric._frombuffer",
    "numpy.random._pickle.__bit_generator_ctor",
    "numpy.random._pickle.__generator_ctor",
    "numpy.random._pcg64.PCG64",
    "numpy.random.bit_generator.SeedSequence",
    "numpy.random.bit_generator.__pyx_unpickle_SeedSequence",
}


def _tensor(data: bytes, dtype: str, shape: tuple[int, ...], grad: bool, parameter: bool):
    import torch

    kind = getattr(torch, dtype)
    if not isinstance(kind, torch.dtype):
        raise pickle.UnpicklingError(f"{dtype} is not a kind of number")
    value = torch.frombuffer(bytearray(data), dtype=kind) if data else torch.empty(0, dtype=kind)
    value = value.reshape(shape)
    return torch.nn.Parameter(value, grad) if parameter else value.requires_grad_(grad)


def _reduce_tensor(tensor):
    import torch

    if not tensor.is_leaf:
        raise pickle.PicklingError("a tensor that is still part of a computation")
    flat = tensor.detach().cpu().contiguous()
    return _tensor, (
        flat.numpy().tobytes(),
        str(flat.dtype).removeprefix("torch."),
        tuple(flat.shape),
        tensor.requires_grad,
        isinstance(tensor, torch.nn.Parameter),
    )


class _Pickler(pickle.Pickler):
    def __init__(self, file: io.BytesIO, outside: Mapping[str, object]) -> None:
        super().__init__(file, protocol=5)
        self._names = {id(thing): name for name, thing in outside.items()}

    def persistent_id(self, obj: object) -> str | None:
        return self._names.get(id(obj))

    def reducer_override(self, obj: object):
        # Asked by name first, so that a run without nets never imports torch.
        if type(obj).__module__.startswith("torch"):
            import torch

            if isinstance(obj, torch.Tensor):
                return _reduce_tensor(obj)
        return NotImplemented


class _Unpickler(pickle.Unpickler):
    def __init__(
        self, file: io.BytesIO, outside: Mapping[str, object], extra: Iterable[type]
    ) -> None:
        super().__init__(file)
        self._outside = outside
        self._extra = {(cls.__module__, cls.__qualname__): cls for cls in extra}

    def persistent_load(self, name: str) -> object:
        return self._outside[name]

    def find_class(self, module: str, name: str) -> object:
        if (module, name) == (__name__, "_tensor"):
            return _tensor
        if (module, name) in self._extra:
            return self._extra[module, name]
        if f"{module}.{name}" in _OTHER_NAMES:
            return super().find_class(module, name)
        if f"{module}.".startswith(_CLASS_PACKAGES) and "." not in name:
            found = super().find_class(module, name)
            if isinstance(found, type) and found.__module__ == module:
                return found
        raise pickle.UnpicklingError(f"{module}.{name} is not part of a valley")


def dump(state: object, outside: Mapping[str, object] | None = None) -> bytes:
    """Pickle a state; objects in ``outside`` are stored by name, not by value."""
    buffer = io.BytesIO()
    _Pickler(buffer, outside or {}).dump(state)
    return buffer.getvalue()


def load(
    blob: bytes, outside: Mapping[str, object] | None = None, extra: Iterable[type] = ()
) -> object:
    """``extra`` names classes from elsewhere that the caller trusts, such as a new mind."""
    return _Unpickler(io.BytesIO(blob), outside or {}, extra).load()


def settings_key(settings: Mapping[str, object]) -> str:
    """Identifies the settings of an arm by content; ``repr`` shortens arrays and shows
    the address of an object, which the next object may get.
    """
    return hashlib.blake2b(dump(sorted(settings.items())), digest_size=16).hexdigest()


def code_version(*classes: type) -> str:
    """Identifies the code that wrote a state: this package, numpy, and the given classes
    with everything they inherit from.

    Old objects inside new code could behave in a way that neither version would.
    """
    digest = hashlib.blake2b(np.__version__.encode(), digest_size=16)
    package = Path(__file__).resolve().parent
    paths = {*package.glob("*.py"), package / "instinct.npz", Path(rng.__file__).resolve()}
    parents = {parent for cls in classes for parent in cls.__mro__} - {object}
    paths |= {Path(inspect.getfile(parent)).resolve() for parent in parents}
    for path in sorted(paths, key=lambda path: (path.parent != package, path.name)):
        digest.update(path.name.encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()
