# Your robot from its URDF or MuJoCo model

(No model file yet, only datasheets and drawings? [Draft it](DRAFT_A_ROBOT.md).)

`creature-lab robots import` brings in any robot from the file that already describes it: a
**URDF** (with its meshes, wherever its ROS package puts them), a **xacro** file, or a **MuJoCo
model** (MJCF). It needs no trained policy. Every joint gets a position servo that holds the robot's
default pose, so the robot stands (or, for an arm, holds) from the first second.

```bash
uv sync --inexact --extra robots --extra import   # import: reads Collada (.dae) meshes
uv run creature-lab robots import path/to/robot.urdf --title "My robot" --maker "My lab"
```

The `app` extra includes `import`, so `uvx --python 3.12 --from "creature-lab[app]" creature-lab robots import
robot.urdf` works with nothing installed first.

The command prints every joint with its range, default angle and torque limit, says where each
limit came from, and then holds the robot still for five seconds. A free robot also gets a short
shove; an arm gets its holding check. It takes a second or two.

## What it decides, and what it assumes

| | How |
| --- | --- |
| **Free or fixed base** | A MuJoCo model says so (a free joint, or none). A URDF bolted to a `world` link is fixed. Otherwise the import looks at how the robot stands: two or more limbs reaching the floor make it **free** (legs, wheels); a base that is its own lowest part makes it **fixed** (an arm). `--base free` or `--base fixed` overrides the guess. |
| **Torque limits** | The URDF's `effort`, or the MuJoCo model's joint or actuator limits. A joint with none is **assumed**: 2.5 times the torque it needs to hold the default pose (never below a fifth of the hardest-working joint's). |
| **Servos** | A model's own position servos are kept as they are. Plain motors become position servos, and joints with no actuator get one. Their gains are **assumed**: full torque 0.1 rad from the target, critically damped for the joint's inertia. A joint too light to simulate stably at that stiffness gets a little rotor inertia (armature), as a real geared motor has. |
| **Default pose** | A MuJoCo keyframe (`home`, `stand`, or the first one). A URDF has none, so every joint is at zero, moved into its range where zero is outside it. This is **assumed**: set each joint's `default` in `robot.toml` to the real standing or home pose. |
| **Tip** (arms) | The arm's hand: the end of the branch with the most joints, or the body that carries the gripper. Loads hang from it. |
| **Grippers** | Joints driven by the model's own tendon actuator or tied to another joint (a gripper's fingers, usually) are left to the model. |
| **Meshes** | STL and OBJ are copied; ASCII STL becomes binary (MuJoCo reads binary only). Collada (`.dae`), PLY and glTF become OBJ with the `import` extra; without it the collision shapes stand in for them. `package://` paths are found in the URDF's folder and its parents. |
| **What is not the robot** | A MuJoCo model's floor and any other top-level body (a table, a box) are removed; Creature Lab adds its own floor. |

Everything assumed is listed under `[imported]` in the written `robot.toml`, with the source
file's name and SHA-256. Edit any value and the next run uses it. The model file is only parsed,
never run, and the import downloads nothing.

The import writes beside the robot downloads by default (`--out FOLDER` to choose; `--replace`
imports over an earlier import there, never over other files).

## Then: a robot on its feet

```bash
uv run creature-lab robots try my-robot --push 50     # one shove, explained, in about a second
uv run creature-lab robots checkup my-robot           # the check-up for a robot that stands
uv run creature-lab robots torques my-robot --load 5  # what each motor pushes while it stands
```

A robot that holds its pose gets the check-up's shoves while standing still, a weakened motor (the
hardest-working one at 60% and 30%) and carried loads. Terrain, late commands and slippery floors
need a walk to mean anything, so they come with a trained policy (see
[Bring your own robot and policy](ROBOT_PACKS.md)).

If it falls over standing still, its default pose does not put its weight over its feet, or its
motors are too weak for it. A tall humanoid tips like an inverted pendulum unless its ankles are
stiffer than its weight times the height of its centre of mass.

## Then: an arm

```bash
uv run creature-lab robots checkup my-arm              # the holding check
uv run creature-lab robots torques my-arm --load 3     # motor sizing
```

**The holding check** holds the default pose for four seconds, then with loads at the tip from
10% to 100% of the arm's own mass, then the heaviest load it held with its hardest-working motor at
60% and 30%. A hold counts when the tip stays within a centimetre (or 2% of the reach) of where it
holds with no load and no motor sits at its limit. It says what gives first: a motor out of torque,
or servos too soft for the load.

**Motor sizing** is statics, exact and instant:
- the torque each joint needs against gravity in the default pose and in the worst of 500 random
  poses within the joints' ranges, with and without the load;
- the heaviest load at the tip each joint can hold in the default pose (the torque grows in step
  with the load).

Measured on MuJoCo Menagerie's Franka Panda, it holds up to 10.6 kg at its hand in the home pose.
With its rated 3 kg, the worst pose asks 95% of joint 2's torque. The arm's rating covers the
whole workspace.

In the browser app, an arm's page is live play: pose it, drag it, hang a load on its hand and see
its motor sizing follow ([Play live](WEB_APP.md)). The holding check runs from the command line and
through the [assistant](MCP.md).

## In the app and through an assistant

- **The app:** *Add your own robot* takes a URDF or MuJoCo model (or its folder) as well as a
  robot pack, shows what was assumed, and adds it. *Play live* then runs it in real time: push
  it, pose it joint by joint, change its load, gravity and floor, and save a pose as its default
  ([browser app](WEB_APP.md)).
- **An assistant:** `import_robot` and `robot_torques` do the same over MCP ([MCP](MCP.md)). Its
  instructions tell it to say every assumed value and ask for the real ones.

## Tested on

| Robot | File | Result |
| --- | --- | --- |
| Unitree Go2 | URDF, Collada meshes (unitree_ros) | free, stands; limits from the URDF (23.7 and 45.4 N·m) |
| Unitree Go2 | MuJoCo Menagerie `scene.xml` | free, stands in its `home` keyframe; floor removed |
| Unitree G1 (12 joints) | MuJoCo model | free, stands |
| Unitree H1 | MuJoCo model | free; falls standing still in its zero pose (straight legs, 40 N·m ankles): set a standing pose |
| Franka Panda | MuJoCo Menagerie | fixed, tip at its hand, gripper left to its tendon |
| Universal Robots UR5e | MuJoCo Menagerie | fixed, its own servos kept |
| Unitree Z1 | URDF bolted to `world` | fixed |

## Limits

- The hold is a position servo per joint, not a balance controller: a robot stands if its pose
  and stiffness let it. Walking needs a trained policy (Phase 7.4 trains one on your GPU).
- Ball joints are left passive; URDF `mimic` joints are not coupled.
- xacro files need the `xacro` package (`pip install xacro`), or turn them into a URDF first
  (`xacro robot.urdf.xacro > robot.urdf`).
- Loads sit at the tip body's centre of mass, not at a tool point.
