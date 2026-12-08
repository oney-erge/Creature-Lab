"""Write the small PyTorch and ONNX files the policy-reader tests load, and what they output.

Not run by the tests (they need no PyTorch). Rerun by hand after changing a fixture:

    uv run --with torch --with onnx python tests/data/torch/make_fixtures.py

Each file copies the shape of a real export: legged_gym's and unitree_rl_gym's
``export_policy_as_jit`` (a scripted ``Sequential``, or ``PolicyExporterLSTM`` with the hidden state
in buffers), Isaac Lab's ``_TorchPolicyExporter`` (an observation normalizer, then the actor), an
rsl_rl training checkpoint (``torch.save`` of a dict with ``model_state_dict``), a straight
``torch.onnx.export`` of the LSTM exporter (its memory is lost) and an ONNX export that carries the
memory as inputs and outputs, as Isaac Lab writes it.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).parent
OBS, ACT, HIDDEN = 5, 3, 4
torch.manual_seed(7)
STEPS = torch.randn(4, OBS)


def mlp(activation: type[nn.Module] = nn.ELU) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(OBS, 8), activation(), nn.Linear(8, 6), activation(), nn.Linear(6, ACT)
    )


class PolicyExporterLSTM(nn.Module):
    """legged_gym/unitree_rl_gym ``helpers.PolicyExporterLSTM``."""

    def __init__(self, rnn: nn.Module, actor: nn.Module) -> None:
        super().__init__()
        self.actor = copy.deepcopy(actor)
        self.is_recurrent = True
        self.memory = copy.deepcopy(rnn)
        self.memory.cpu()
        self.register_buffer(
            "hidden_state", torch.zeros(self.memory.num_layers, 1, self.memory.hidden_size)
        )
        self.register_buffer(
            "cell_state", torch.zeros(self.memory.num_layers, 1, self.memory.hidden_size)
        )

    def forward(self, x):
        out, (h, c) = self.memory(x.unsqueeze(0), (self.hidden_state, self.cell_state))
        self.hidden_state[:] = h
        self.cell_state[:] = c
        return self.actor(out.squeeze(0))


class Normalizer(nn.Module):
    """rsl_rl ``EmpiricalNormalization`` (the buffers and the forward it is exported with)."""

    def __init__(self) -> None:
        super().__init__()
        self.eps = 1e-2
        self.register_buffer("_mean", torch.randn(1, OBS))
        self.register_buffer("_var", torch.rand(1, OBS) + 0.5)
        self.register_buffer("_std", torch.sqrt(self._var))
        self.register_buffer("count", torch.tensor(100, dtype=torch.long))

    def forward(self, x):
        return (x - self._mean) / (self._std + self.eps)


class IsaacLabExporter(nn.Module):
    """Isaac Lab ``isaaclab_rl.rsl_rl.exporter._TorchPolicyExporter`` for a recurrent GRU policy."""

    def __init__(self, actor: nn.Module, rnn: nn.Module, normalizer: nn.Module) -> None:
        super().__init__()
        self.is_recurrent = True
        self.actor = copy.deepcopy(actor)
        self.rnn = copy.deepcopy(rnn)
        self.register_buffer(
            "hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        )
        self.normalizer = copy.deepcopy(normalizer)

    def forward(self, x):
        x = self.normalizer(x)
        x, h = self.rnn(x.unsqueeze(0), self.hidden_state)
        self.hidden_state[:] = h
        return self.actor(x.squeeze(0))


class StatefulOnnx(nn.Module):
    """Isaac Lab's ONNX export of a recurrent policy: the memory is an input and an output."""

    def __init__(self, rnn: nn.Module, actor: nn.Module) -> None:
        super().__init__()
        self.rnn, self.actor = copy.deepcopy(rnn), copy.deepcopy(actor)

    def forward(self, obs, h_in, c_in):
        x, (h, c) = self.rnn(obs.unsqueeze(0), (h_in, c_in))
        return self.actor(x.squeeze(0)), h, c


def run(policy, steps: torch.Tensor = STEPS) -> list[list[float]]:
    with torch.no_grad():
        return [policy(step.unsqueeze(0)).reshape(-1).tolist() for step in steps]


def main() -> None:
    expected: dict[str, list[list[float]]] = {"observations": STEPS.tolist()}

    actor = mlp()
    torch.jit.script(actor).save(str(HERE / "mlp_jit.pt"))
    expected["mlp_jit.pt"] = run(actor)

    actor = mlp(nn.ReLU)
    torch.jit.script(actor).save(str(HERE / "mlp_relu_jit.pt"))
    expected["mlp_relu_jit.pt"] = run(actor)

    lstm_actor = nn.Sequential(nn.Linear(HIDDEN, 6), nn.ELU(), nn.Linear(6, ACT))
    lstm = nn.LSTM(OBS, HIDDEN, num_layers=2)
    exporter = PolicyExporterLSTM(lstm, lstm_actor)
    torch.jit.script(exporter).save(str(HERE / "lstm_jit.pt"))
    expected["lstm_jit.pt"] = run(PolicyExporterLSTM(lstm, lstm_actor))

    gru = nn.GRU(OBS, HIDDEN)
    gru_actor = nn.Sequential(nn.Linear(HIDDEN, 6), nn.Tanh(), nn.Linear(6, ACT))
    normalizer = Normalizer()
    torch.jit.script(IsaacLabExporter(gru_actor, gru, normalizer)).save(
        str(HERE / "isaaclab_gru_jit.pt")
    )
    expected["isaaclab_gru_jit.pt"] = run(IsaacLabExporter(gru_actor, gru, normalizer))

    # An rsl_rl training checkpoint of ActorCriticRecurrent: the policy module's own state_dict()
    # (an OrderedDict that carries _metadata, as torch.save writes it), with actor, critic,
    # memory_a/memory_c and std.
    class Memory(nn.Module):
        def __init__(self, rnn: nn.Module) -> None:
            super().__init__()
            self.rnn = rnn

    class ActorCriticRecurrent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.actor = lstm_actor
            self.critic = nn.Sequential(nn.Linear(HIDDEN, 6), nn.ELU(), nn.Linear(6, 1))
            self.memory_a = Memory(lstm)
            self.memory_c = Memory(nn.LSTM(OBS, HIDDEN, num_layers=2))
            self.std = nn.Parameter(torch.ones(ACT))

    optimizer = torch.optim.Adam([nn.Parameter(torch.zeros(2))])
    optimizer.zero_grad()
    torch.save(
        {
            "model_state_dict": ActorCriticRecurrent().state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "iter": 1500,
            "infos": None,
        },
        str(HERE / "rsl_rl_model_1500.pt"),
    )
    expected["rsl_rl_model_1500.pt"] = expected["lstm_jit.pt"]

    # A straight export of the LSTM exporter: the memory is frozen at its starting zeros.
    single = PolicyExporterLSTM(nn.LSTM(OBS, HIDDEN), lstm_actor)
    torch.onnx.export(
        torch.jit.script(single),
        torch.zeros(1, OBS),
        str(HERE / "lstm_frozen.onnx"),
        input_names=["obs"],
        output_names=["actions"],
        dynamo=False,
    )
    stateful = StatefulOnnx(single.memory, lstm_actor)
    torch.onnx.export(
        stateful,
        (torch.zeros(1, OBS), torch.zeros(1, 1, HIDDEN), torch.zeros(1, 1, HIDDEN)),
        str(HERE / "lstm_stateful.onnx"),
        input_names=["obs", "h_in", "c_in"],
        output_names=["actions", "h_out", "c_out"],
        dynamo=False,
    )
    expected["lstm_stateful.onnx"] = run(PolicyExporterLSTM(single.memory, lstm_actor))

    (HERE / "expected.json").write_text(json.dumps(expected, indent=1) + "\n", encoding="utf-8")
    for path in sorted(HERE.glob("*.pt")) + sorted(HERE.glob("*.onnx")):
        print(f"{path.name}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
