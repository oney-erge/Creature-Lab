# Media in this folder

| File | Shows | License |
| --- | --- | --- |
| `checkup-microduck.webp`, `.gif`, `.mp4` | Pollen Robotics' Microduck model, rendered by Creature Lab | **CC BY-NC-SA 4.0** |
| `app-microduck.webp`, `app-compare.webp` | Screenshots of the browser app showing Pollen Robotics' Microduck model | **CC BY-NC-SA 4.0** |
| `app-build.webp` | Screenshot of the browser app's creature designer (Creature Lab's own shapes) | Apache-2.0 |
| `checkup-unitree-g1.webp`, `.gif`, `.mp4` | Unitree Robotics' G1 model, rendered by Creature Lab | BSD 3-Clause model; renders Apache-2.0 |
| `g1-two-policies.webp`, `.gif` | A screen recording of the browser app showing Unitree's G1 model (29 joints) with two policies trained for Creature Lab | BSD 3-Clause model; recording and policies Apache-2.0 |
| `g1-terrain.webp`, `.gif` | A screen recording of the browser app showing Unitree's G1 model (29 joints) on stairs and stepping stones | BSD 3-Clause model; recording and policies Apache-2.0 |
| `creature-lab-demo.webp`, `.gif` | A screen recording of the browser app showing Unitree's G1 model | BSD 3-Clause model; recording Apache-2.0 |
| The video ([youtu.be/NGshQr28xy0](https://youtu.be/NGshQr28xy0), not in the repository) | Screen recordings of the app: Unitree's G1 model with Unitree's walking policy, the 29-joint G1 with two policies trained for Creature Lab, the sample robot, a quadruped drafted and imported from a URDF, and the creature designer | BSD 3-Clause models, credited on screen; recording Apache-2.0 |
| The earlier tour video ([oneyerge.com/media/creature-lab-tour.mp4](https://oneyerge.com/media/creature-lab-tour.mp4), not in the repository, no longer linked) | Screen recordings of the app with both robots | **CC BY-NC-SA 4.0** (it shows the Microduck) |
| `social-preview.png` | The image for the GitHub link card (the logo, the tagline and the install line) | Apache-2.0 |
| `creature-lab-logo.svg`, `demo.gif`, `quickstart.ipynb` | Creature Lab's own work | Apache-2.0 |

The Microduck files (including the app screenshot) are adaptations (renders) of the Microduck 3D meshes by
[Pollen Robotics](https://github.com/pollen-robotics/microduck_rl), which are licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). So these renders are
licensed CC BY-NC-SA 4.0 too: credit Pollen Robotics, use them non-commercially, and share any
adaptation under the same license. Changes made: the meshes were posed by a simulation and
rendered with lighting, camera motion and on-screen labels.

The G1, H1 and H1-2 models and walking policies come from
[unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) (BSD 3-Clause,
Copyright Unitree Robotics); the 29-joint G1 model is the one mjlab distributes (the same files as
MuJoCo Menagerie's `unitree_g1`, BSD 3-Clause, Copyright Unitree Robotics). Changes made: the model
files are downloaded unchanged (checked against pinned hashes), and each run adds its scenario to them
in memory only (stairs, ramps, shoves, loads, weakened motors, etc.); the G1 walking policy's weights
are bundled converted from TorchScript to NumPy arrays, with the same values; and the media above show
the models posed by a simulation and rendered with lighting, camera motion and labels. The names of Unitree
Robotics and its robots are used only to say whose model is shown.

The app also ships one of these, `unitree_g1.webp`, as the looping clip on its first screen (in
`creature_lab/web/static/clips`). Only the G1 clip is bundled; the Microduck media are CC BY-NC-SA and
are never part of the package.

All of these are simulations, not footage of the hardware. Neither company is affiliated with
or endorses Creature Lab.

Regenerate them with `creature-lab robots checkup <robot> --film`, then
`creature-lab robots loop <results> --output docs/assets/checkup-<robot>.webp` (or `.gif`).

The app recording and the tour come from `scripts/media/record_app.py` (drives the real app in a
headless browser and records each scene) and `scripts/media/compose_app.py` (cuts, captions and
encodes). The captions quote numbers from the runs on screen, so check them again after recording
a different check-up (`compose_app.py still tour`).
