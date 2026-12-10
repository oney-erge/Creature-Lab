# Third-party notices and disclaimer

Creature Lab's own code and media are licensed under the Apache License 2.0 ([LICENSE](LICENSE)). It also
bundles a few files that belong to others and downloads others on first use. Those files keep their own
licenses, listed below, and their copyright notices travel with them.

## Disclaimer

- **Third-party robots.** The robot models, meshes and policies listed here are the work of their owners.
  Creature Lab does not own them, makes no claim about them and gives no warranty for them. They are
  provided "as is" under their own licenses, and whoever downloads or uses them through Creature Lab is
  responsible for following those licenses (for example, the non-commercial terms of the Microduck meshes).
- **No affiliation.** Creature Lab is not affiliated with, sponsored by or endorsed by Unitree Robotics,
  Pollen Robotics, Hugging Face, the mjlab authors or any other maker of a robot, model or framework it
  works with. Company, product and robot names and trademarks belong to their owners and are used only to
  say whose model or software is meant.
- **Simulation only.** Everything Creature Lab shows comes from a simulation. Its results (falls, causes,
  weakest points, hardware readiness, scores) describe a policy in a simulated scenario. They are not
  measurements of a real robot, not statements about a manufacturer's product and not a safety
  certification, and they should not be the only basis for running a real robot.
- **No warranty, no liability.** Creature Lab is provided "as is", without warranties or conditions of any
  kind, and its authors are not liable for any damage arising from its use, as set out in sections 7 and 8
  of the Apache License 2.0.

## Bundled with Creature Lab

| File | From | License | Changes made |
| --- | --- | --- | --- |
| `creature_lab/robots/data/unitree_g1_policy.npz` | Unitree's G1 walking policy (`deploy/pre_train/g1/motion.pt`, [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)) | BSD 3-Clause, Copyright Unitree Robotics ([license text](creature_lab/robots/data/UNITREE_RL_GYM_LICENSE.txt)) | Weights converted from TorchScript to NumPy arrays, values unchanged |
| `creature_lab/robots/data/packs/unitree_h1/policy.npz`, `packs/unitree_h1_2/policy.npz` | Unitree's H1 and H1-2 walking policies (unitree_rl_gym) | BSD 3-Clause, Copyright Unitree Robotics (`LICENSE.txt` in each pack) | Weights converted from TorchScript to NumPy arrays, values unchanged |
| `creature_lab/robots/data/packs/unitree_g1_29dof/g1_mjlab.xml` | Unitree's G1 model as [mjlab](https://github.com/mujocolab/mjlab) v1.6.0 simulates it (the model files are identical to [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)'s `unitree_g1`) | Model: BSD 3-Clause, Copyright Unitree Robotics; mjlab: Apache-2.0 (`LICENSE.txt` in the pack) | Exported from mjlab's G1 task as one file |
| `creature_lab/web/static/clips/unitree_g1.webp` | A render of Unitree's G1 model made by Creature Lab | Model: BSD 3-Clause, Copyright Unitree Robotics; render: Apache-2.0 | The model posed by a simulation and rendered with lighting and labels |

The two 29-joint G1 policies (`standard.onnx`, `shoved.onnx`) were trained for Creature Lab with mjlab's G1
velocity task and are Creature Lab's own (Apache-2.0). The media in `docs/assets` are listed in
[MEDIA_LICENSES.md](docs/assets/MEDIA_LICENSES.md).

## Downloaded on first use, never bundled

| Robot | Source | License |
| --- | --- | --- |
| Unitree G1, H1 and H1-2 models and meshes | [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) at a pinned commit | BSD 3-Clause, Copyright Unitree Robotics |
| Unitree G1 (29 joints) meshes | [mjlab](https://github.com/mujocolab/mjlab) at a pinned commit | Model: BSD 3-Clause, Copyright Unitree Robotics; mjlab: Apache-2.0 |
| Microduck | [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl) and [Hugging Face](https://huggingface.co/pollen-robotics/microduck-policies) | Code, model XML and policies: Apache-2.0; 3D meshes: CC BY-NC-SA 4.0 (non-commercial use, credit Pollen Robotics, share alike) |

Before the first download, the command line and the app show the robot's license notice and ask for it to
be accepted. Downloaded files are checked against pinned hashes and are not modified on disk; each
simulation adds its scenario (stairs, ramps, shoves, loads, weakened motors, etc.) in memory only.

Python packages that Creature Lab installs (MuJoCo, NumPy, ONNX Runtime, FastAPI, etc.) come from their
own projects under their own licenses and are not part of Creature Lab.
