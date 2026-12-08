"""The sandbox plug-ins that ship with Creature Lab: always loaded, and templates for your own.

Robots walk along +x; +y is their left. Forces are a share of the robot's weight, so the same
plug-in means the same thing for an 800 g Microduck and a 35 kg G1.
"""

from __future__ import annotations

import numpy as np

from creature_lab.robots.analysis import FALL_UPRIGHT
from creature_lab.robots.plugins import (
    EXAMPLES,
    Finding,
    _from_source,
    disturbance,
    fall_rule,
    technique,
)

_GRAVITY = 9.81
#: Unit vectors for "a gust from the ...": wind from the front pushes the robot backwards.
_FROM = {"front": (-1.0, 0.0), "back": (1.0, 0.0), "left": (0.0, -1.0), "right": (0.0, 1.0)}


with _from_source(EXAMPLES, None):

    @disturbance(label="On the Moon", short="on the Moon", params={"gravity_scale": 0.165})
    class Moon:
        """Gravity at a share of Earth's (0.165 is the Moon's). Policies learned on Earth."""

        def __init__(self, gravity_scale: float) -> None:
            if not 0.0 < gravity_scale <= 3.0:
                raise ValueError("gravity_scale is between 0 and 3")
            self.scale = gravity_scale

        def setup(self, world) -> None:
            world.model.opt.gravity[:] = world.model.opt.gravity * self.scale

    @disturbance(
        label="A gust from the front",
        short="in a gust from the front",
        params={"weight_fraction": 0.15, "start_s": 3.0, "for_s": 2.0, "from_side": "front"},
    )
    def gust(world, t, weight_fraction, start_s, for_s, from_side):
        """A steady wind on the trunk for a while, as a share of the robot's weight."""
        if from_side not in _FROM:
            raise ValueError(f"from_side is one of {', '.join(_FROM)}")
        if start_s <= t < start_s + for_s:
            x, y = _FROM[from_side]
            force = weight_fraction * world.mass_kg * _GRAVITY
            world.push((x * force, y * force, 0.0))

    @disturbance(
        label="Bumped in a crowd",
        short="while bumped in a crowd",
        params={"weight_fraction": 0.3, "every_s": 1.0, "kick_s": 0.1, "start_s": 2.0},
        menu=False,
    )
    class RandomKicks:
        """Short kicks from random directions, about one every ``every_s`` seconds."""

        def __init__(self, weight_fraction: float, every_s: float, kick_s: float, start_s: float):
            if every_s <= 0 or kick_s <= 0:
                raise ValueError("every_s and kick_s are above 0")
            self.fraction, self.every, self.kick, self.start = (
                weight_fraction,
                every_s,
                kick_s,
                start_s,
            )
            self.next_s = start_s
            self.until_s = -1.0
            self.direction = (0.0, 0.0)

        def step(self, world, t) -> None:
            if t >= self.next_s:
                angle = world.rng.uniform(0.0, 2 * np.pi)
                self.direction = (float(np.cos(angle)), float(np.sin(angle)))
                self.until_s = t + self.kick
                self.next_s = t + world.rng.uniform(0.5, 1.5) * self.every
            if t < self.until_s:
                force = self.fraction * world.mass_kg * _GRAVITY
                world.push((self.direction[0] * force, self.direction[1] * force, 0.0))

    @technique(label="Noisy sensors", short="with noisy sensors", params={"sigma": 0.05})
    def sensor_noise(observation, policy, ctx, sigma):
        """Gaussian noise on everything the policy reads (in its own observation units)."""
        noisy = observation + ctx.rng.normal(0.0, sigma, size=np.shape(observation))
        return policy.act(noisy.astype(np.asarray(observation).dtype))

    @technique(label="Smoothed actions", short="with smoothed actions", params={"keep": 0.5})
    class SmoothActions:
        """A low-pass filter on the actions: each step keeps a share (keep) of the last one."""

        def __init__(self, keep: float) -> None:
            if not 0.0 <= keep < 1.0:
                raise ValueError("keep is from 0 up to (not including) 1")
            self.keep = keep
            self.previous: np.ndarray | None = None

        def reset(self) -> None:
            self.previous = None

        def act(self, observation, policy, ctx):
            action = np.asarray(policy.act(observation))
            if self.previous is not None:
                action = self.keep * self.previous + (1.0 - self.keep) * action
            self.previous = action
            return action

    @fall_rule(label="Which way it fell")
    def fall_direction(run, analysis):
        """Says which way the robot went over: forwards, backwards or to one side."""
        if not analysis.fell or analysis.fall_time_s is None:
            return None
        start = analysis.tilt_start_s if analysis.tilt_start_s is not None else 0.0
        times = run.time
        down = np.flatnonzero(run.upright < FALL_UPRIGHT)
        end = int(down[0]) if len(down) else len(times) - 1
        begin = int(np.searchsorted(times, start))
        dx, dy = (run.trunk_pos[end, :2] - run.trunk_pos[min(begin, end), :2]).tolist()
        if abs(dx) < 0.01 and abs(dy) < 0.01:
            return None
        if abs(dx) >= abs(dy):
            way = "forwards" if dx > 0 else "backwards"
        else:
            way = "to its left" if dy > 0 else "to its right"
        detail = (
            f"the trunk moved {abs(dx) * 100:.0f} cm {'forward' if dx > 0 else 'back'} and "
            f"{abs(dy) * 100:.0f} cm {'left' if dy > 0 else 'right'} while it went over"
        )
        return Finding(f"It went over {way}.", evidence=[("Fell", way, detail)])
