# Browser app

The browser app is the front door: pick a real robot, watch a saved shove in 3D, read why it
fell, and run a fresh check-up, all in one tab.

<p align="center">
  <img src="assets/app-microduck.webp" width="800" alt="The Creature Lab browser app showing a Microduck robot on the floor in slow motion after a 3 N shove, with the run history on the left and the explanation and shove results on the right." />
</p>

<p align="center"><sub>Simulation. Microduck model by Pollen Robotics, CC BY-NC-SA 4.0.</sub></p>

## Start it

```bash
./run.sh                          # Linux; macOS: ./run.command; Windows: .\run.bat
uv run creature-lab app           # after `uv sync --inexact --extra web --extra robots`
```

A bare `creature-lab` opens the app too. The launcher installs the `viz`, `web` and `robots` extras
by itself the first time (prebuilt packages only; no compiler, no PyBullet). The app opens at
`http://localhost:8080` (the next free port if that one is busy). It reads and writes check-up
folders under `outputs/checkup`; pass `--checkups DIR` to use another one.

`python scripts/start.py --creature humanoid` (or `--mode build`) still opens the classic
build editor.

## What you can do

- **Choose a robot.** Microduck, the Unitree G1, H1 and H1-2 are the built-in choices. On a clean machine the
  app opens on the one whose first check-up is quickest (the G1, about 45 s), with a looping clip
  of its shove. **Download and check up** shows the license first; nothing is downloaded until you
  tick that you have read it. After the download the check-up starts by itself, and the results
  open when it ends.
- **Add your own robot.** *Add your own robot* under the cards first asks what you have: a model
  with no policy yet (its check-up is a standing check, or a holding check for an arm), a model
  and a trained policy (a robot pack, shoved while it walks), or a new policy for a robot already
  in the list (added as a checkpoint on that robot's page). It takes a robot's URDF or MuJoCo model
  (or its folder), [imported](IMPORT.md) with no trained policy so that it holds its pose, and
  lists what it had to assume. For a model and a trained policy, give the model and *Where it was
  trained*: an Isaac Lab run folder or a unitree_rl_gym deploy config, from which it writes the
  `robot.toml` (observations, gains, default pose, joint order). It also takes the folder of a
  [robot pack](ROBOT_PACKS.md) (a MuJoCo model, a trained policy and a `robot.toml`). It checks it,
  says each problem in plain words, and adds it. The robot gets a **Your robot** badge and the same
  check-up, 3D view and what-ifs; *Remove from the list* forgets it and leaves its files alone.
  An arm is added too; its page is live play (below), with its motor sizing beside it.
- **Play live.** *Play live* in the header runs the robot in MuJoCo in real time, on this computer,
  and lets you change things as it runs:
  - **Push it:** drag any part of it in the 3D view, or use the buttons (to its left, right,
    forward, back) at a strength you choose.
  - **Pose it:** one slider per joint, each with a bar for how hard its motor works (amber past
    70% of its torque, red at its limit). Joints follow a slider at a real servo's speed. A trained
    walking policy steps aside while you pose the robot, and *Back to its policy* returns control
    to it.
  - **Change the world:** a load on its trunk (or an arm's tip), gravity (the Moon, Mars, Earth or
    anything to twice Earth's) and floor grip.
  - **Save this pose as its default** writes the joint angles into an imported robot's
    `robot.toml`.

  For an arm, motor sizing follows the load slider: the torque each joint needs here and in its
  worst pose, and the heaviest load each joint holds. One robot is live at a time, and a live
  robot nobody watches stops after half a minute.
- **Ask "what if…".** Under a run, one click changes one thing (the shove from the other side, a
  harder or gentler shove, a very slippery floor, half speed or faster walking, a 6 kg load on the
  G1, a weak battery on the Microduck) and runs the robot again, about a second or two on a laptop.
  The new run opens next to the original with a sentence saying what the change did. It is saved
  with the check-up under **What if**, and asking again reuses it.
  - **Your own shove**: set how hard (up to twice the check-up's strongest shove), which way and
    when, then *Shove it*.
  - **Sandbox plug-ins**: the [disturbances and techniques](SANDBOX.md) you have loaded (a gust,
    the Moon's gravity, noisy sensors, smoothed actions, your own) are in the same menu. The ⚙
    button beside one shows its settings; change them and *Run with these settings*.
- **Try the sample test.** At the foot of the robot list: one click adds the Sample biped (a 70 cm
  two-legged robot) that ships in the package, saves a 12 N shove as a test, reruns it on a leaning checkpoint and opens the
  failing replay with the test's result ("Regression") beside it. A few seconds, about fifteen the
  first time (it also gives the robot a check-up). Nothing to download.
- **Checkpoints over training.** A training run followed with `creature-lab robots watch` shows
  here (outputs/watch, beside the check-ups): which checkpoint to keep, the chart of every case
  across checkpoints, and where each first got worse ([guide](FOLLOW_A_RUN.md)).
- **Side by side, the runs part at a time.** When two runs of one shove play together, the
  timeline pins the shove and the first moment their lean differs by more than 8 degrees (click it
  to jump there). The explanation separates *Measured in this run* from *Our reading of it*.
- **No WebGL?** A browser that cannot draw the 3D view shows a note in its place; the sentence,
  numbers, timeline and measurements stay.
- **Regression tests.** *Save as regression test* keeps the replay you are watching as a file
  (the exact case, a pass rule, what the run did); saved tests rerun on any policy, or a
  checkpoint you add (an `.onnx`, or a PyTorch `.pt` from legged_gym, unitree_rl_gym, Isaac Lab or
  mjlab, read without PyTorch), and say pass, fixed, regression or inconclusive
  ([guide](REGRESSION_TESTS.md)).
- **How it walks, and the weakest point.** Under the check-up's summary: each foot's time on the
  ground, step rate, clearance and slip, with the footfall pattern; and *Find the weakest point*,
  which searches for the smallest toppling shove in the background (a couple of minutes), draws
  the push map and adds the weakest case to the saved tests (just under the limit and just over).
- **Commands.** The list of tests marks a turn, a sidestep or a stop the robot did only part of as
  *Partly*, with how much of it it did.
- **Ready for hardware?** Under the check-up's summary: from its normal walking, joints at their
  end stops, motors at their torque limit, motor heat, chatter, joint speed and landing force,
  each OK, Check or Risk (hover for the rule of thumb), and the cost of transport
  ([guide](ROBOT_CHECKUP.md#ready-for-hardware)).
- **Following commands.** The run list's *Following commands* group holds the turn, sidestep,
  stop-and-go and speed-up runs; each says how much of what it was told it did.
- **Train next.** Under the check-up's summary, what its failures suggest changing in training
  (bigger pushes, slipperier floors, weaker motors, command delays, loads, terrain), with a
  starting value and the setting to change in the framework you pick: mjlab, Isaac Lab or
  legged_gym ([guide](ROBOT_CHECKUP.md#train-next)).
- **Prove a fix.** At the end of the panel, pick a technique and *Run the check-up with it*: the
  whole check-up runs again with the technique wrapped around the policy (as long as a check-up
  takes), and the panel says which tests got better or worse than the plain check-up. The main
  view stays on the plain check-up. *Sandbox plug-ins* lists what is loaded, any file that failed
  to load, and *Reload plug-ins* picks up a file you have just saved.
- **Share this result.** *Share this result* under the check-up's summary opens the robustness
  card (an SVG image: the shove grid and every terrain, damage, grip and load test) in a new tab,
  and copies a sentence and a Markdown line for a README.
- **Watch a run.** The robot is drawn from its real meshes with a follow camera. The first run
  shown is a middle-strength shove that the robot got up from. Playback slows to 0.3x through
  the shove and the fall, as in the films; you can switch that off, pause, scrub, or change speed
  (arrow keys, Home and End work on the timeline).
- **See why.** The teal area on the floor is where the feet hold the robot up; it turns red when
  the yellow dot, where the body's weight would land, leaves it. The orange arrow is the shove. A
  legend sits on the view, and the panel on the right states the cause in words with the numbers
  behind it.
- **Try the fix.** When a run has a twin under the robot's other policy (same shove, same floor),
  a *Can it be fixed?* panel offers *See both side by side*: two views on one clock, both lean
  angles on one timeline, and a sentence saying which policy did better. Back goes back to one
  view.
- **Find a run.** The history can be filtered by how runs ended (stayed down, got up, stayed
  up). Each view has an address you can bookmark or reload; the back button works.
- **Run a check-up.** *Run check-up* starts the same run as `creature-lab robots checkup` in the
  background and shows its progress (about two minutes). If you reload the page meanwhile, it
  picks the running job up again. If you are watching a run when it finishes, you are told, not
  moved. *Stop check-up* requests that the owned process stop; the app shows *Stopping* until
  it observes the process exit. If the signal cannot be sent, it explains that the process is
  still running and lets you retry. Downloads cannot be stopped from this control.
- **Open the report.** *Open report* shows the HTML report of the newest check-up, with its film.
- **Save a clip.** The camera button on the 3D view records the run from a moment before the
  shove to two seconds after the outcome, slow motion included, with the credit line on the
  video, and saves it as a WebM file.
- **Build your own.** Pick a quadruped, hexapod, worm or humanoid, reshape it with sliders (each
  shows its unit: m, kg, rad, Hz), and see it in 3D as you move them. *Run simulation* runs it toward a goal (move forward, reach a
  target, stay balanced) with its packaged gait and shows what happened. After a run:
  - **Test shoves** kicks it sideways from each side at nine strengths (0.2 to 5 m/s of sideways
    speed, which is also stated as the force that gives that speed in 0.2 s, the length of a robot
    check-up shove) and says how far it stays up. The strength is a speed so that a 2 kg quadruped
    and a 60 kg humanoid are shoved alike.
  - **Improve it** tries about 30 small changes to the sliders and offers one only if it is clearly
    better: it stays up through more of the shove ladder, or equally many and walks at least 0.05
    score farther. The offer is re-measured on the whole ladder next to the original, and the
    sliders move to it. A sturdier body can walk less far, so both numbers are shown. When nothing
    beats the current design it says so: the hexapod and the worm usually get that answer.
  - **Take it with you** downloads the creature as Creature Lab JSON, a MuJoCo model (MJCF) or a
    URDF.

  *Open the classic editor* starts the part-by-part editor in a second tab (it needs the `sim` and
  `viz` extras).

Everything works from the keyboard: the first Tab stop is a skip link to the 3D view, the run
history is one stop (arrow keys move between runs), and the timeline takes the arrow keys, Home
and End. If your system asks for reduced motion, runs wait for you to press play.

After a server restart, a check-up that was running is shown with an unknown outcome. Check that
the earlier process has stopped before confirming it in the app and starting a new check-up.
The displayed process ID is a clue, not proof of ownership: operating systems can reuse IDs.
The app does not signal a process recovered from an earlier server. Job records live under the
selected check-up folder in `.jobs`; if one cannot be read, new jobs are blocked until the old
processes and records are reviewed. These controls coordinate jobs within one server process;
do not run multiple server processes against the same check-up folder.

## Host a recorded demo on a web site

The app can be written out as plain files that any web server (GitHub Pages, a static host) can
serve, with no Python behind them:

```bash
uv run creature-lab robots checkup unitree-g1 --yes        # the check-ups to show
uv run creature-lab app --export-static demo/ --robot unitree-g1 --robot unitree-h1
```

The export calls the app's own endpoints in-process and saves each answer, so the files hold exactly
what the live app would send: the robot's meshes (`data/robots/<robot>/`), each run's poses, overlay
and explanation (`data/runs/<run>/`), and card pictures. Open `demo/index.html` from any folder
(the paths are relative, so `/demo/` works as well as `/`). The page is the same app in *static
mode*: the same library, 3D view, timeline, side-by-side view and explanations, with a banner that
says it is a recording and how to run the real thing. The buttons that need a server (download,
check-up, "what if", your own shove, Prove a fix, Share, Build your own, Add your own robot) are
not there. `LICENSES.txt` holds each exported robot's credit, notice and license text (the BSD
3-Clause text of Unitree's files, for example), and the banner links to it.

- Only robots with a saved check-up are exported (`--robot` narrows it). A robot whose files are
  non-commercial, such as Microduck (CC BY-NC-SA meshes), is left out unless you pass
  `--include-non-commercial`; the command says what it left out.
- It is about 9 to 14 MB per robot before compression (meshes are most of it; a robot with detailed
  hands such as the H1-2 is the largest).
- The export folder must be empty, new, or an earlier export: the command refuses to write into
  anything else, and a repeat run replaces only its own `data/` and `assets/`.

The [online demo](https://oneyerge.com/Creature-Lab/) is made this way by
`.github/workflows/demo.yml`: on each published release (or by hand), a fresh Linux machine checks
up the Unitree G1, the 29-joint G1 and the H1, exports them and publishes the folder to GitHub
Pages. Nothing of it is committed to the repository.

## How it is built

| Part | Where | Notes |
| --- | --- | --- |
| Server | `creature_lab/web/` | FastAPI. `library.py` reads saved check-ups, `scene.py` turns a MuJoCo model and a run into binary arrays, `jobs.py` runs downloads and check-ups, `thumbs.py` renders cached thumbnails, `creatures.py` builds and runs the creatures designed in the browser, `builder.py` starts the classic editor. |
| Front end | `web-ui/` | React, three.js, Vite and TypeScript. |
| Built bundle | `creature_lab/web/static/` | **Committed**, so users never need Node. Rebuild it after changing `web-ui/` (see [web-ui/README.md](../web-ui/README.md)); CI fails when it is stale. |

The server sends meshes once per robot and poses per run as plain little-endian arrays (the layout
is documented in `scene.py`), not as JSON. The browser interpolates between frames, so a run
plays smoothly at any speed.

### Browser replay check

The optional browser replay test uses synthetic saved check-ups and a stand-in model. It checks
saved replay after restarting the local test server, keyboard play/pause, and desktop and mobile
comparison layouts. It does not run a real robot policy or contact an external service. Install
the existing `browser`, `web`, and `robots` extras, the `dev` dependency group, and a Playwright
Chromium browser first. On Windows, point temporary files to a dedicated existing scratch folder
outside the user Temp directory, then run:

```powershell
$env:TEMP = '<existing scratch folder outside Windows user Temp>'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:CREATURE_LAB_BROWSER_REPLAY = '1'
python -m pytest tests/test_web_replay_browser.py
```

On macOS or Linux, set `CREATURE_LAB_BROWSER_REPLAY=1` before the same pytest command. The test
is skipped by default, and it is not a hardware or accessibility-conformance test.

### Safety

The app is meant for your own machine.

- It listens on `127.0.0.1` and refuses requests whose `Host` is not `localhost`, `127.0.0.1` or
  `::1`, so a web page on another site cannot reach it through DNS rebinding.
- Anything that changes state (download, check-up, builder) must carry an `X-Creature-Lab`
  header. A web page on another origin cannot add one without a CORS preflight, and the server
  sends no CORS headers.
- The browser never supplies a file path. Runs are addressed by opaque ids the server derived,
  and static files cannot escape the bundle folder.
- Numbers from the browser are checked before anything runs: your own shove must be within twice
  the check-up's strongest shove and inside the run, and a plug-in's settings must be ones it
  declares, of the same type. The browser can use and reload plug-ins, but never add a folder of
  them (that is `creature-lab robots plugins add`, on your command line).
- Robot downloads need an explicit license acknowledgement in the request, in addition to the
  dialog.
- `--host` other than a loopback address prints a warning: the app can start CPU-heavy jobs and
  has no sign-in.

## Limits

- It shows simulations of the robots, not the hardware.
- On a computer without graphics acceleration the 3D view switches to a simplified drawing (no
  shadows, normal resolution) and says so.
- The area "where the feet hold it up" is the footprint of the feet touching the floor. For
  Microduck, whose feet are meshes, that is the part of each sole within 6 mm of the floor.
- The designer builds the four presets only. Adding or removing parts, joints and motors is
  the classic editor's job.
- Repeated check-ups of the same robot give the same results (the simulation is deterministic),
  so the app shows the newest one instead of a history of them.
