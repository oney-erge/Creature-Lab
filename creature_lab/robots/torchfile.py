"""Read a PyTorch policy file (``.pt``) without PyTorch, and without running anything in it.

Two kinds of file are read:

- a TorchScript export (``torch.jit.save``): legged_gym's and unitree_rl_gym's
  ``export_policy_as_jit``, Isaac Lab's ``export_policy_as_jit``, or any scripted ``Sequential``;
- a training checkpoint (``torch.save`` of a dict with ``model_state_dict``), as rsl_rl writes them
  for legged_gym, Isaac Lab and mjlab (``model_1500.pt``).

Both are zip archives holding a pickle (``data.pkl``) and the raw tensor bytes (``data/0``,
``data/1``...). A pickle can name any Python function to call while it loads, so this reader never
looks a name up: every class or function the pickle names becomes an inert record of that name and
its arguments, except the few that rebuild a tensor, which only read bytes from the archive. The
file is data: parsed, never run (as ``torch.load(weights_only=True)`` also guarantees).

``policy_layers`` then finds the network in what was read: an optional observation normalizer, an
optional LSTM or GRU memory and the actor's linear layers with their activations.
"""

from __future__ import annotations

import io
import pickle
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Storage class names and their numpy types (bfloat16 is widened to float32 when read).
_STORAGE_TYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "BFloat16Storage": "bfloat16",
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}
#: Activation modules and what they compute.
ACTIVATIONS = (
    "ELU",
    "ReLU",
    "Tanh",
    "LeakyReLU",
    "SELU",
    "Sigmoid",
    "SiLU",
    "Softsign",
    "Identity",
)


class TorchFileError(ValueError):
    """The file is not a PyTorch file this reader understands; the message says why."""


class Record:
    """A class or function the pickle named, kept as a name and the data it was given.

    Every name gets its own subclass (``_record_class``), so the pickle's NEWOBJ and REDUCE make
    one of these instead of calling anything."""

    name = ""

    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.state: dict = {}

    @property
    def short(self) -> str:
        return self.name.rsplit(".", 1)[-1]

    def __setstate__(self, state) -> None:  # BUILD
        own = self.__dict__.setdefault("state", {})
        if isinstance(state, dict):
            own.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[0], dict):
            own.update(state[0])
        else:
            own["_state"] = state

    def __repr__(self) -> str:
        return f"Record({self.name})"


_CLASSES: dict[str, type[Record]] = {}


def _record_class(name: str) -> type[Record]:
    if name not in _CLASSES:
        _CLASSES[name] = type(name.rsplit(".", 1)[-1], (Record,), {"name": name})
    return _CLASSES[name]


class _StateDict(dict):
    """An OrderedDict as ``torch.save`` writes a ``state_dict()``: its items, then a BUILD that sets
    ``_metadata`` (version numbers per module), which is kept aside and never used."""

    def __setstate__(self, state) -> None:
        self.__dict__["metadata"] = state


class _Storage:
    def __init__(self, name: str) -> None:
        self.name = name


class _Unpickler(pickle.Unpickler):
    def __init__(self, data: bytes, archive: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(io.BytesIO(data))
        self._archive = archive
        self._prefix = prefix
        self._storages: dict[str, np.ndarray] = {}

    def find_class(self, module: str, name: str):  # noqa: D102 - never imports anything
        if module == "collections" and name == "OrderedDict":
            return _StateDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return self._rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *rest: data
        if module == "torch._utils" and name == "_rebuild_parameter_with_state":
            return lambda data, *rest: data
        if module == "torch" and name in _STORAGE_TYPES:
            return _Storage(name)
        if module == "torch.storage" and name == "UntypedStorage":
            return _Storage("ByteStorage")
        return _record_class(f"{module}.{name}")

    def persistent_load(self, pid):  # noqa: D102
        if not (isinstance(pid, tuple) and pid and pid[0] == "storage"):
            raise TorchFileError(f"an unexpected reference in the pickle: {pid!r}")
        _, storage, key, _location, _numel = pid[:5]
        kind = storage.name if isinstance(storage, _Storage) else "FloatStorage"
        if key not in self._storages:
            try:
                raw = self._archive.read(f"{self._prefix}data/{key}")
            except KeyError as error:
                raise TorchFileError(f"the archive has no data/{key}") from error
            dtype = _STORAGE_TYPES.get(kind)
            if dtype is None:
                raise TorchFileError(f"tensors stored as {kind} are not supported")
            if dtype == "bfloat16":
                words = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                array = words.view(np.float32)
            else:
                array = np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder("<"))
            self._storages[key] = array
        return self._storages[key]

    @staticmethod
    def _rebuild_tensor(storage, offset, size, stride, *rest) -> np.ndarray:
        size, stride = tuple(int(s) for s in size), tuple(int(s) for s in stride)
        if not size:
            return np.array(storage[offset])
        item = storage.itemsize
        view = np.lib.stride_tricks.as_strided(
            storage[offset:], shape=size, strides=tuple(s * item for s in stride), writeable=False
        )
        return np.array(view)


@dataclass
class TorchFile:
    """What a ``.pt`` file holds: the unpickled object, and the TorchScript code (empty for a
    checkpoint)."""

    obj: object
    code: dict[str, str]
    torchscript: bool


def read(path: Path) -> TorchFile:
    """Read ``path`` (a TorchScript export or a ``torch.save`` file) without running it."""
    path = Path(path)
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise TorchFileError(
            f"{path.name} is not a PyTorch zip archive (files saved before PyTorch 1.6, or "
            "pickled by hand, cannot be read: save it again with torch.save or torch.jit.save)"
        ) from error
    with archive:
        names = archive.namelist()
        pickles = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pickles:
            raise TorchFileError(f"{path.name} has no data.pkl: not a PyTorch file")
        main = min(pickles, key=len)
        prefix = main[: -len("data.pkl")]
        code = {
            n[len(prefix) :]: archive.read(n).decode("utf-8", "replace")
            for n in names
            if n.startswith(f"{prefix}code/") and n.endswith(".py")
        }
        try:
            obj = _Unpickler(archive.read(main), archive, prefix).load()
        except TorchFileError:
            raise
        except Exception as error:  # a malformed or unusual pickle
            raise TorchFileError(f"{path.name} could not be read: {error}") from error
    return TorchFile(obj=obj, code=code, torchscript=bool(code))


# --- finding the policy network -------------------------------------------------------------


@dataclass
class Layers:
    """A policy network as arrays: normalizer, memory, then the actor."""

    #: ``(W, b, activation)`` per linear layer; activation applies after it (None for the last).
    linear: list[tuple[np.ndarray, np.ndarray, str | None]]
    #: ``lstm`` or ``gru`` and its weights per layer (``weight_ih``, ``weight_hh``, ``bias_ih``,
    #: ``bias_hh``), or None.
    memory: str | None = None
    memory_layers: list[dict[str, np.ndarray]] = field(default_factory=list)
    #: Observation normalizer: ``(x - mean) / (std + eps)``, or None.
    norm_mean: np.ndarray | None = None
    norm_std: np.ndarray | None = None
    norm_eps: float = 0.0
    #: Things assumed because the file does not say them (said out loud by the caller).
    assumed: list[str] = field(default_factory=list)
    #: Where it came from: "TorchScript export" or "rsl_rl checkpoint (iteration 1500)".
    source: str = ""

    @property
    def obs_len(self) -> int:
        if self.memory_layers:
            return int(self.memory_layers[0]["weight_ih"].shape[1])
        return int(self.linear[0][0].shape[1])

    @property
    def action_len(self) -> int:
        return int(self.linear[-1][0].shape[0])


def policy_layers(path: Path) -> Layers:
    """The policy network in a ``.pt`` file, as arrays. Raises TorchFileError with the reason when
    the file holds something this reader cannot run."""
    found = read(path)
    name = Path(path).name
    if found.torchscript:
        if not isinstance(found.obj, Record):
            raise TorchFileError(f"{name}: a TorchScript file without a module")
        layers = _from_module(found.obj, name)
        layers.source = "TorchScript export"
        return layers
    obj = found.obj
    if isinstance(obj, dict) and isinstance(obj.get("model_state_dict"), dict):
        layers = _from_state_dict(obj["model_state_dict"], name)
        iteration = obj.get("iter")
        layers.source = "rsl_rl checkpoint" + (
            f" (iteration {iteration})" if isinstance(iteration, int) else ""
        )
        _run_activation(layers, Path(path))
        return layers
    if isinstance(obj, dict) and obj and all(isinstance(v, np.ndarray) for v in obj.values()):
        layers = _from_state_dict(obj, name)
        layers.source = "state dict"
        return layers
    raise TorchFileError(
        f"{name} is a PyTorch file, but not a policy export or a training checkpoint Creature Lab "
        "recognises (a TorchScript export, or a dict with model_state_dict)"
    )


def _children(module: Record) -> list[tuple[str, Record]]:
    return [(k, v) for k, v in module.state.items() if isinstance(v, Record)]


def _arrays(module: Record) -> dict[str, np.ndarray]:
    return {k: v for k, v in module.state.items() if isinstance(v, np.ndarray)}


def _sequential_layers(
    module: Record, name: str
) -> list[tuple[np.ndarray, np.ndarray, str | None]]:
    """Linear layers and activations of a scripted Sequential (children "0", "1", ...)."""
    items = sorted(
        ((k, v) for k, v in _children(module) if k.isdigit()), key=lambda item: int(item[0])
    )
    linear: list[tuple[np.ndarray, np.ndarray, str | None]] = []
    for _, child in items:
        kind = _module_kind(child)
        if kind == "Linear":
            weights = _arrays(child)
            bias = weights.get("bias")
            weight = weights["weight"]
            linear.append((weight, bias if bias is not None else np.zeros(weight.shape[0]), None))
        elif kind in ACTIVATIONS:
            if not linear:
                raise TorchFileError(f"{name}: the actor starts with an activation")
            if kind != "Identity":
                w, b, _ = linear[-1]
                linear[-1] = (w, b, kind)
        elif kind == "Dropout":
            continue
        else:
            raise TorchFileError(
                f"{name}: the actor has a {kind} layer; Creature Lab runs linear layers with "
                f"{', '.join(a for a in ACTIVATIONS if a != 'Identity')} between them"
            )
    if not linear:
        raise TorchFileError(f"{name}: no linear layers in the actor")
    return linear


def _module_kind(module: Record) -> str:
    """``Linear``, ``ELU``, ``LSTM``... from a TorchScript class name such as
    ``__torch__.torch.nn.modules.linear.___torch_mangle_0.Linear``."""
    return module.name.rsplit(".", 1)[-1]


def _from_module(root: Record, name: str) -> Layers:
    kind = _module_kind(root)
    if kind == "Sequential":
        return Layers(linear=_sequential_layers(root, name))
    children = dict(_children(root))
    actor = children.get("actor")
    if actor is None:
        sequentials = [c for c in children.values() if _module_kind(c) == "Sequential"]
        if len(sequentials) != 1:
            raise TorchFileError(
                f"{name}: a {kind} module with no actor Creature Lab can find (expected an "
                "'actor' Sequential, as legged_gym, Isaac Lab and rsl_rl export)"
            )
        actor = sequentials[0]
    layers = Layers(linear=_sequential_layers(actor, name))
    memories = [c for c in children.values() if _module_kind(c) in ("LSTM", "GRU", "Memory")]
    if memories:
        memory = memories[0]
        if _module_kind(memory) == "Memory":  # rsl_rl's Memory wraps an ``rnn``
            memory = dict(_children(memory)).get("rnn", memory)
        layers.memory = _module_kind(memory).lower()
        layers.memory_layers = _rnn_layers(_arrays(memory), "", name)
    norm = next(
        (c for k, c in children.items() if "normal" in k.lower() or "Normaliz" in c.name), None
    )
    if norm is not None and _module_kind(norm) != "Identity":
        _set_normalizer(layers, _arrays(norm), norm.state.get("eps"), name)
    return layers


def _rnn_layers(
    weights: dict[str, np.ndarray], prefix: str, name: str
) -> list[dict[str, np.ndarray]]:
    out = []
    index = 0
    while f"{prefix}weight_ih_l{index}" in weights:
        layer = {
            part: weights.get(f"{prefix}{part}_l{index}")
            for part in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
        }
        rows = layer["weight_ih"].shape[0]
        for part in ("bias_ih", "bias_hh"):
            if layer[part] is None:
                layer[part] = np.zeros(rows)
        out.append(layer)
        index += 1
    if not out:
        raise TorchFileError(f"{name}: the memory has no weights")
    if any(f"{prefix}weight_ih_l0_reverse" in k for k in weights):
        raise TorchFileError(f"{name}: a bidirectional memory cannot run step by step")
    return out


def _set_normalizer(layers: Layers, arrays: dict[str, np.ndarray], eps, name: str) -> None:
    mean = arrays.get("_mean", arrays.get("mean"))
    std = arrays.get("_std", arrays.get("std"))
    var = arrays.get("_var", arrays.get("var"))
    if std is None and var is not None:
        std = np.sqrt(var)
    if mean is None or std is None:
        raise TorchFileError(f"{name}: an observation normalizer without its mean and std")
    layers.norm_mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    layers.norm_std = np.asarray(std, dtype=np.float64).reshape(-1)
    if isinstance(eps, (int, float)):
        layers.norm_eps = float(eps)
    else:
        layers.norm_eps = 1e-2
        layers.assumed.append("the normalizer's eps is 0.01 (rsl_rl's)")


def _from_state_dict(state: dict, name: str) -> Layers:
    """An rsl_rl ``model_state_dict``: ``actor.N.weight``, ``memory_a.rnn.*``, and in newer
    versions ``actor_obs_normalizer._mean``/``_std``. The activation is not saved: rsl_rl's default
    (ELU) is assumed, unless an Isaac Lab ``params/agent.yaml`` beside the run says otherwise."""
    arrays = {k: v for k, v in state.items() if isinstance(v, np.ndarray)}
    actor_keys = sorted(
        {int(k.split(".")[1]) for k in arrays if k.startswith("actor.") and k.endswith(".weight")}
    )
    if not actor_keys:
        raise TorchFileError(
            f"{name}: no actor.N.weight arrays in model_state_dict (rsl_rl writes the policy as "
            "'actor')"
        )
    linear = []
    for index in actor_keys:
        weight = arrays[f"actor.{index}.weight"]
        bias = arrays.get(f"actor.{index}.bias", np.zeros(weight.shape[0]))
        linear.append((weight, bias, "ELU"))
    w, b, _ = linear[-1]
    linear[-1] = (w, b, None)
    layers = Layers(linear=linear)
    if len(linear) > 1:
        layers.assumed.append("ELU between the actor's layers (rsl_rl's default; not saved in it)")
    for prefix in ("memory_a.rnn.", "memory.rnn.", "rnn."):
        if f"{prefix}weight_ih_l0" in arrays:
            rows = arrays[f"{prefix}weight_ih_l0"].shape[0]
            hidden = arrays[f"{prefix}weight_hh_l0"].shape[1]
            layers.memory = "lstm" if rows == 4 * hidden else "gru" if rows == 3 * hidden else None
            if layers.memory is None:
                raise TorchFileError(f"{name}: a memory that is neither an LSTM nor a GRU")
            layers.memory_layers = _rnn_layers(arrays, prefix, name)
            break
    for prefix in ("actor_obs_normalizer.", "obs_normalizer.", "normalizer."):
        if f"{prefix}_mean" in arrays or f"{prefix}mean" in arrays:
            norm = {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)}
            _set_normalizer(layers, norm, None, name)
            break
    return layers


#: rsl_rl's activation names (``agent.yaml``'s ``policy.activation``) and the module each is.
_RSL_ACTIVATIONS = {
    "elu": "ELU",
    "relu": "ReLU",
    "tanh": "Tanh",
    "selu": "SELU",
    "lrelu": "LeakyReLU",
    "leaky_relu": "LeakyReLU",
    "sigmoid": "Sigmoid",
    "silu": "SiLU",
    "swish": "SiLU",
    "softsign": "Softsign",
}


def _run_activation(layers: Layers, path: Path) -> None:
    """A checkpoint inside an Isaac Lab run: ``params/agent.yaml`` says the actor's activation,
    so nothing needs assuming."""
    agent = path.parent / "params" / "agent.yaml"
    if not agent.is_file() or len(layers.linear) < 2:
        return
    try:
        from creature_lab.robots.isaaclab import read_yaml

        activation = (read_yaml(agent).get("policy") or {}).get("activation")
    except Exception:  # an unreadable agent.yaml leaves the assumption stated
        return
    kind = _RSL_ACTIVATIONS.get(str(activation).lower())
    if kind is None:
        return
    layers.linear = [(w, b, kind if act is not None else None) for w, b, act in layers.linear]
    layers.assumed = [line for line in layers.assumed if "ELU between" not in line]
    layers.source += f", {activation} from params/agent.yaml"
