"""A run as bytes and back, with only known classes loaded.

The valley and the mind are pickled apart. The mind's links to the valley (its eyes, and
the valley itself for a mind that may see it) are stored by name, so that after loading
they show the loaded valley and not a stale copy.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import pickle
import sys
import sysconfig
from collections.abc import Iterable, Mapping
from importlib import metadata
from pathlib import Path
from types import MappingProxyType

from village_sim import rng

_CLASS_PACKAGES = ("kronos_world.", "kronos_lab.", "torch.nn.modules.", "torch.optim.")
_OUR_PACKAGES = ("kronos_world", "kronos_lab", "village_sim")  # even when installed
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


class _KeyPickler(_Pickler):
    """Writes equal values as equal bytes, and notes which modules their classes are from."""

    def __init__(self, file: io.BytesIO, fast: bool) -> None:
        super().__init__(file, {})
        self.fast = fast  # True, or it would matter whether two equal strings are one object
        self.modules: set[str] = set()

    def reducer_override(self, obj: object):
        named = obj if hasattr(obj, "__qualname__") else type(obj)
        self.modules.add(getattr(named, "__module__", None) or "builtins")
        return super().reducer_override(obj)


def _in_order(value: object) -> object:
    """Sets have another order in every process."""
    if type(value) in (set, frozenset):
        return type(value).__name__, sorted(_key_bytes(item)[0] for item in value)
    if type(value) is dict:
        return {key: _in_order(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(map(_in_order, value))
    return value


def _key_bytes(value: object) -> tuple[bytes, set[str]]:
    for fast in (True, False):
        buffer = io.BytesIO()
        pickler = _KeyPickler(buffer, fast)
        try:
            pickler.dump(_in_order(value))
            break
        except ValueError:  # something that points to itself needs the slow way
            if not fast:
                raise
    return buffer.getvalue(), pickler.modules


def settings_key(settings: Mapping[str, object]) -> str:
    """Identifies the settings of an arm by content; ``repr`` shortens arrays and shows
    the address of an object, which the next object may get.
    """
    content = _key_bytes(sorted(settings.items()))[0]
    return hashlib.blake2b(content, digest_size=16).hexdigest()


def code_version(mind: type, settings: Mapping[str, object] = MappingProxyType({})) -> str:
    """Identifies the code that wrote a state: this package, numpy and torch, and every
    file that the mind, its parents or the classes of its settings import, directly or not.

    Old objects inside new code could behave in a way that neither version would. Files
    that are read as data, and modules imported by a computed name, are not seen.
    """
    digest = hashlib.blake2b(digest_size=16)
    for library in ("numpy", "torch"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            digest.update(f"{library} {metadata.version(library)}".encode() + b"\0")
    package = Path(__file__).resolve().parent
    files = {f"kronos_world/{path.name}": path for path in package.glob("*.py")}
    files["kronos_world/instinct.npz"] = package / "instinct.npz"
    files["village_sim/rng.py"] = Path(rng.__file__)
    own_file = getattr(sys.modules.get(mind.__module__), "__file__", None)
    if own_file is None or not Path(own_file).is_file():
        raise ValueError(f"{mind.__name__} is not in a file, so its runs cannot be kept")
    files[mind.__module__] = Path(own_file)
    modules = {parent.__module__ for parent in mind.__mro__}
    files |= _imported_files(modules | _key_bytes(sorted(settings.items()))[1])
    for name, path in sorted(files.items()):
        digest.update(name.encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _imported_files(modules: Iterable[str]) -> dict[str, Path]:
    """The source files of these modules and of all they import, libraries left out."""
    waiting, files, looked_at = list(modules), {}, set()
    while waiting:
        name = waiting.pop()
        if name in looked_at:
            continue
        looked_at.add(name)
        if "." in name:
            waiting.append(name.rpartition(".")[0])
        if name.startswith("kronos_world."):
            continue  # all of it is covered
        path = _own_source(name)
        if path is not None:
            files[name] = path
            is_package = path.name == "__init__.py"
            waiting += _imports(path, name if is_package else name.rpartition(".")[0])
    return files


def _own_source(name: str) -> Path | None:
    top = name.partition(".")[0]
    if top in sys.stdlib_module_names or (top not in _OUR_PACKAGES and _is_library(top)):
        return None
    module = sys.modules.get(name)
    file = getattr(module, "__file__", None)
    if module is None:
        with contextlib.suppress(ImportError, ValueError):
            spec = importlib.util.find_spec(name)
            file = spec and spec.origin
    return Path(file).resolve() if file and file.endswith(".py") else None


def _is_library(top: str) -> bool:
    module = sys.modules.get(top)
    if module is not None:
        places = [getattr(module, "__file__", None), *getattr(module, "__path__", ())]
    else:
        spec = importlib.util.find_spec(top)
        places = [spec.origin, *(spec.submodule_search_locations or ())] if spec else []
    installed = {Path(sysconfig.get_path(kind)).resolve() for kind in ("purelib", "platlib")}
    return any(
        installed & set(Path(place).resolve().parents) for place in places if place is not None
    )


def _imports(path: Path, package: str) -> list[str]:
    """Names that may be modules: ``from a import b`` gives both ``a`` and ``a.b``."""
    try:
        tree = ast.parse(path.read_bytes())
    except SyntaxError:
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                parts = parts[: len(parts) - node.level + 1]
                base = ".".join([*parts, *([base] if base else [])])
            found += [base, *(f"{base}.{alias.name}" for alias in node.names)]
    return found
