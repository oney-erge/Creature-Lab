"""Run trained walking policies without a deep-learning framework."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np


class OnnxPolicy:
    """A Microduck-style ONNX policy: 61 observations in, 14 joint offsets out."""

    def __init__(self, path: Path) -> None:
        try:
            import onnxruntime
        except ImportError as error:  # pragma: no cover - exercised by the CLI message
            raise RuntimeError(
                "onnxruntime is missing; install it with: uv sync --extra robots"
            ) from error
        self.path = Path(path)
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self._session = onnxruntime.InferenceSession(
            str(self.path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self._output = self._session.get_outputs()[0].name
        meta = self._session.get_modelmeta().custom_metadata_map
        self.obs_len = int(self._session.get_inputs()[0].shape[1])
        self.action_scale = float(meta.get("action_scale", 1.0))
        self.joint_names = meta["joint_names"].split(",")
        self.default_pose = np.array(
            [float(value) for value in meta["default_joint_pos"].split(",")], dtype=np.float32
        )
        # The wiring in ``microduck.py`` matches this layout; refuse anything else.
        expected = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command"
        if not meta.get("observation_names", "").startswith(expected):
            raise ValueError(f"{self.path.name} has an observation layout Creature Lab can't wire")

    def reset(self) -> None:  # stateless
        pass

    def act(self, observation: np.ndarray) -> np.ndarray:
        out = self._session.run([self._output], {self._input: observation[None].astype(np.float32)})
        return out[0].squeeze(0).astype(np.float32)


class FeedForwardOnnxPolicy:
    """An ONNX policy: the observation in, the actions out.

    A recurrent export that carries its memory (Isaac Lab writes ``obs, h_in, c_in`` in and
    ``actions, h_out, c_out`` out) also runs: every input after the first is fed the matching
    output of the step before, starting from zeros.
    """

    def __init__(self, path: Path) -> None:
        try:
            import onnxruntime
        except ImportError as error:  # pragma: no cover - exercised by the CLI message
            raise RuntimeError(
                "onnxruntime is missing; install it with: uv sync --extra robots"
            ) from error
        self.path = Path(path)
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self._session = onnxruntime.InferenceSession(
            str(self.path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs, outputs = self._session.get_inputs(), self._session.get_outputs()
        if len(inputs) != len(outputs) or not inputs:
            raise ValueError(
                f"{self.path.name} has {len(inputs)} inputs and {len(outputs)} outputs; "
                "Creature Lab runs a policy with one input (the observation) and one output (the "
                "action), plus, for a recurrent policy, one more input and output per memory "
                "tensor (h_in, c_in -> h_out, c_out)"
            )
        self._input, self._output = inputs[0].name, outputs[0].name
        self._memory = [
            (i.name, o.name, [d if isinstance(d, int) else 1 for d in i.shape])
            for i, o in zip(inputs[1:], outputs[1:], strict=True)
        ]
        self.recurrent = bool(self._memory)
        self.obs_len = _width(inputs[0].shape)
        self.action_len = _width(outputs[0].shape)
        self.reset()

    def reset(self) -> None:
        self._state = {name: np.zeros(shape, dtype=np.float32) for name, _, shape in self._memory}

    def act(self, observation: np.ndarray) -> np.ndarray:
        feed = {self._input: observation[None].astype(np.float32), **self._state}
        names = [self._output, *(out for _, out, _ in self._memory)]
        out = self._session.run(names, feed)
        for (name, _, _), value in zip(self._memory, out[1:], strict=True):
            self._state[name] = np.asarray(value, dtype=np.float32)
        return np.asarray(out[0]).reshape(-1).astype(np.float32)


def _width(shape: list) -> int | None:
    """The last dimension of an ONNX tensor shape, or None when it is symbolic."""
    last = shape[-1] if shape else None
    return int(last) if isinstance(last, int) else None


_RECURRENT_KEYS = (
    "lstm_weight_ih_l0",
    "lstm_weight_hh_l0",
    "lstm_bias_ih_l0",
    "lstm_bias_hh_l0",
    "fc1_weight",
    "fc1_bias",
    "fc2_weight",
    "fc2_bias",
)


class RecurrentNpzPolicy:
    """A one-layer LSTM then a two-layer head with ELU, from a ``.npz`` of weights, in numpy.

    The arrays are the PyTorch ones: ``lstm_weight_ih_l0``, ``lstm_weight_hh_l0``,
    ``lstm_bias_ih_l0``, ``lstm_bias_hh_l0``, ``fc1_weight``, ``fc1_bias``, ``fc2_weight`` and
    ``fc2_bias``. The hidden state starts at zero for every run.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        with np.load(self.path) as arrays:
            absent = [name for name in _RECURRENT_KEYS if name not in arrays.files]
            if absent:
                raise ValueError(f"{self.path.name} lacks the arrays: {', '.join(absent)}")
            self._w = {name: arrays[name].astype(np.float64) for name in arrays.files}
        hidden = self._w["lstm_weight_hh_l0"].shape[1]
        self._hidden = hidden
        self.obs_len = int(self._w["lstm_weight_ih_l0"].shape[1])
        self.action_len = int(self._w["fc2_weight"].shape[0])
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros(self._hidden)
        self._c = np.zeros(self._hidden)

    def act(self, observation: np.ndarray) -> np.ndarray:
        w = self._w
        gates = (
            w["lstm_weight_ih_l0"] @ observation
            + w["lstm_bias_ih_l0"]
            + w["lstm_weight_hh_l0"] @ self._h
            + w["lstm_bias_hh_l0"]
        )
        i, f, g, o = np.split(gates, 4)
        self._c = _sigmoid(f) * self._c + _sigmoid(i) * np.tanh(g)
        self._h = _sigmoid(o) * np.tanh(self._c)
        hidden = w["fc1_weight"] @ self._h + w["fc1_bias"]
        hidden = np.where(hidden > 0, hidden, np.expm1(np.minimum(hidden, 0)))  # ELU
        return (w["fc2_weight"] @ hidden + w["fc2_bias"]).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _activate(kind: str | None, x: np.ndarray) -> np.ndarray:
    if kind is None or kind == "Identity":
        return x
    if kind == "ELU":
        return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    if kind == "ReLU":
        return np.maximum(x, 0)
    if kind == "Tanh":
        return np.tanh(x)
    if kind == "LeakyReLU":
        return np.where(x > 0, x, 0.01 * x)
    if kind == "SELU":
        return 1.0507009873554805 * np.where(
            x > 0, x, 1.6732632423543772 * np.expm1(np.minimum(x, 0))
        )
    if kind == "Sigmoid":
        return _sigmoid(x)
    if kind == "SiLU":
        return x * _sigmoid(x)
    if kind == "Softsign":
        return x / (1 + np.abs(x))
    raise ValueError(f"no activation {kind!r}")


class TorchPolicy:
    """A PyTorch policy file (``.pt``) run in numpy: a TorchScript export (legged_gym,
    unitree_rl_gym, Isaac Lab) or an rsl_rl training checkpoint. An observation normalizer and an
    LSTM or GRU memory are supported; the memory starts at zero for every run, as the exporters'
    ``reset_memory`` does. The file is read, never run (``torchfile.py``)."""

    def __init__(self, path: Path) -> None:
        from creature_lab.robots.torchfile import policy_layers

        self.path = Path(path)
        layers = policy_layers(self.path)
        self.source = layers.source
        self.assumed = list(layers.assumed)
        self._linear = [
            (w.astype(np.float64), b.astype(np.float64), kind) for w, b, kind in layers.linear
        ]
        self._kind = layers.memory
        self._rnn = [
            {k: v.astype(np.float64) for k, v in layer.items()} for layer in layers.memory_layers
        ]
        self._norm = (
            None
            if layers.norm_mean is None
            else (layers.norm_mean, layers.norm_std, layers.norm_eps)
        )
        self.obs_len = layers.obs_len
        self.action_len = layers.action_len
        self.recurrent = bool(self._rnn)
        self.reset()

    def reset(self) -> None:
        self._h = [np.zeros(layer["weight_hh"].shape[1]) for layer in self._rnn]
        self._c = [np.zeros(layer["weight_hh"].shape[1]) for layer in self._rnn]

    def act(self, observation: np.ndarray) -> np.ndarray:
        x = np.asarray(observation, dtype=np.float64).reshape(-1)
        if self._norm is not None:
            mean, std, eps = self._norm
            x = (x - mean) / (std + eps)
        for index, layer in enumerate(self._rnn):
            x = self._step(index, layer, x)
        for weight, bias, kind in self._linear:
            x = _activate(kind, weight @ x + bias)
        return x.astype(np.float32)

    def _step(self, index: int, w: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
        h = self._h[index]
        gi = w["weight_ih"] @ x + w["bias_ih"]
        gh = w["weight_hh"] @ h + w["bias_hh"]
        if self._kind == "gru":
            ir, iz, i_n = np.split(gi, 3)
            hr, hz, h_n = np.split(gh, 3)
            r, z = _sigmoid(ir + hr), _sigmoid(iz + hz)
            n = np.tanh(i_n + r * h_n)
            self._h[index] = (1 - z) * n + z * h
            return self._h[index]
        i, f, g, o = np.split(gi + gh, 4)
        self._c[index] = _sigmoid(f) * self._c[index] + _sigmoid(i) * np.tanh(g)
        self._h[index] = _sigmoid(o) * np.tanh(self._c[index])
        return self._h[index]


class G1WalkPolicy(RecurrentNpzPolicy):
    """Unitree's pretrained G1 walker, bundled with Creature Lab."""

    OBS_LEN = 47

    def __init__(self) -> None:
        data = resources.files("creature_lab.robots").joinpath("data", "unitree_g1_policy.npz")
        with resources.as_file(data) as path:
            super().__init__(path)


class HoldPolicy:
    """No trained policy: every action is zero, so every joint holds its default angle.

    For a robot imported from a URDF or MuJoCo model before anything has been trained for it.
    Sandbox techniques wrap it like any policy (sensor noise does nothing to a robot that reads
    nothing; a reflex can still add to its actions).
    """

    obs_len = 0

    def __init__(self, joints: int) -> None:
        self.action_len = joints

    def reset(self) -> None:  # stateless
        pass

    def act(self, observation: np.ndarray) -> np.ndarray:
        return np.zeros(self.action_len, dtype=np.float32)


#: The policy files Creature Lab runs, by suffix.
POLICY_SUFFIXES = (".onnx", ".npz", ".pt", ".jit")


def load_policy(path: Path) -> FeedForwardOnnxPolicy | RecurrentNpzPolicy | TorchPolicy:
    """The policy in ``path``, chosen by the file's suffix: ``.onnx``, ``.npz``, or a PyTorch
    ``.pt``/``.jit`` (a TorchScript export or an rsl_rl checkpoint, read without PyTorch)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".onnx":
        return FeedForwardOnnxPolicy(path)
    if suffix == ".npz":
        return RecurrentNpzPolicy(path)
    if suffix in (".pt", ".jit"):
        return TorchPolicy(path)
    raise ValueError(
        f"{Path(path).name}: a policy is an .onnx, .pt (TorchScript export or rsl_rl checkpoint) "
        "or .npz file"
    )


def memory_warning(path: Path) -> str | None:
    """Why an ``.onnx`` policy's memory does not carry from one step to the next, or None.

    A straight ``torch.onnx.export`` of a recurrent TorchScript policy (legged_gym's and
    unitree_rl_gym's G1 and H1 policies are LSTMs) keeps the LSTM but loses the memory: it restarts
    from zero every step. Such a policy can walk for a few seconds and then fall, and no setting in
    the pack explains it.
    """
    path = Path(path)
    if path.suffix.lower() != ".onnx":
        return None
    try:
        ops, inputs = _onnx_ops_and_inputs(path.read_bytes())
    except (OSError, ValueError):
        return None
    recurrent = sorted(ops & {"LSTM", "GRU", "RNN"})
    if recurrent and inputs <= 1:
        return (
            f"{path.name} has an {recurrent[0]} inside but no memory input, so its memory restarts "
            "at zero on every step (a straight torch.onnx.export of a recurrent policy does this). "
            "It may walk for a few seconds and then fall. Use the .pt file itself, or export the "
            "memory as inputs and outputs (obs, h_in, c_in -> actions, h_out, c_out)."
        )
    return None


def _onnx_ops_and_inputs(data: bytes) -> tuple[set[str], int]:
    """The operator types in an ONNX model's graph, and how many of its inputs are not weights,
    read from the protobuf bytes directly (no ``onnx`` package needed)."""
    graph = next((value for number, value in _fields(data) if number == 7), None)
    if graph is None:
        raise ValueError("no graph")
    ops: set[str] = set()
    inputs: list[str] = []
    initializers: set[str] = set()
    for number, value in _fields(graph):
        if number == 1:  # NodeProto
            for field, part in _fields(value):
                if field == 4:
                    ops.add(part.decode("utf-8", "replace"))
        elif number == 11:  # ValueInfoProto: an input
            name = next((p for f, p in _fields(value) if f == 1), b"")
            inputs.append(name.decode("utf-8", "replace"))
        elif number == 5:  # TensorProto: an initializer
            name = next((p for f, p in _fields(value) if f == 8), b"")
            initializers.add(name.decode("utf-8", "replace"))
    return ops, len([name for name in inputs if name not in initializers])


def _fields(data: bytes):
    """The length-delimited fields of a protobuf message, as ``(field number, bytes)``; other wire
    types are skipped."""
    index, end = 0, len(data)
    while index < end:
        key, index = _varint(data, index)
        number, wire = key >> 3, key & 7
        if wire == 0:
            _, index = _varint(data, index)
        elif wire == 1:
            index += 8
        elif wire == 2:
            length, index = _varint(data, index)
            if index + length > end:
                raise ValueError("truncated")
            yield number, data[index : index + length]
            index += length
        elif wire == 5:
            index += 4
        else:
            raise ValueError(f"wire type {wire}")


def _varint(data: bytes, index: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        if index >= len(data):
            raise ValueError("truncated varint")
        byte = data[index]
        index += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, index
        shift += 7
        if shift > 63:
            raise ValueError("bad varint")
