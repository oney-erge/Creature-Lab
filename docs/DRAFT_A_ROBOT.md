# Draft a robot from its documents

A robot that exists only on paper (a datasheet, an assembly drawing, a page of notes) can be
simulated before anyone writes a URDF. Its parts are described as simple shapes with masses,
its joints with their axes, ranges, torques and speeds, and every number says where it came
from. Creature Lab turns that into a URDF, imports it with no trained policy (it holds its pose),
and checks what does not add up.

The usual way is an AI assistant over [MCP](MCP.md):

> *"Here are the DA-4 datasheet and assembly drawing. Draft the arm, tell me which numbers you
> could not find, and show me a picture."*

The assistant reads the documents, writes the draft, calls `draft_robot`, and comes back with:
- what it could not source;
- what Creature Lab assumed;
- any problem the check found;
- a picture (`show_robot`) to compare with the drawing.

Each answer you give goes into the draft, and `check_robot` runs again.

From a terminal, the same draft is a JSON file:

```bash
uv run creature-lab robots draft desk_arm.json   # build, import, check; lists what has no source
uv run creature-lab robots picture desk-arm       # desk-arm.png, to compare with the drawing
uv run creature-lab robots check desk-arm --mass 2.8
```

## The draft

```json
{
  "name": "Desk arm",
  "maker": "Example Robotics",
  "base": "fixed",
  "total_mass_kg": 2.8,
  "documents": ["DA-4 datasheet rev C", "DA-4 assembly drawing"],
  "links": [
    {"name": "base", "shape": "cylinder", "size": [0.07, 0.06], "mass_kg": 1.2,
     "sources": {"mass_kg": "datasheet p. 2", "size": "drawing A-1"}},
    {"name": "upper_arm", "parent": "base", "joint": "shoulder",
     "axis": [0, 1, 0], "origin": [0, 0, 0.08], "range": [-90, 90], "torque": 6.0, "speed": 120,
     "shape": "box", "size": [0.25, 0.05, 0.05], "along": "x", "mass_kg": 0.7,
     "sources": {"mass_kg": "datasheet p. 2", "torque": "datasheet p. 3 (J2 rated)",
                 "range": "datasheet p. 3", "size": "drawing A-3", "origin": "drawing A-3"}}
  ]
}
```

| Field | Meaning |
| --- | --- |
| `base` | `free` (it stands on the floor), `fixed` (bolted down, like an arm) or `auto`. |
| `total_mass_kg` | The total the documents state; the check compares the parts with it. |
| `links[].shape`, `size` | `box` [x, y, z]; `cylinder` and `capsule` [radius, length]; `sphere` [radius]. Metres. The inertia comes from the shape and the mass. |
| `links[].along` | Which way the part extends from its joint (`x`, `-z`...); the shape is centred halfway along. |
| `links[].com` | The centre of mass in the part's frame, when the documents give it. |
| `links[].parent`, `joint`, `joint_type` | The part it hangs from, the joint's name, and `hinge`, `slide` or `fixed`. |
| `links[].origin`, `rpy`, `axis` | Where the joint sits in the parent's frame (metres, radians) and the axis it turns about or slides along. |
| `links[].range` | Degrees for a hinge, metres for a slide (a slide needs one). |
| `links[].torque`, `speed` | The motor's rated torque (N·m; N for a slide) and top speed (degrees/s; m/s). A missing torque is assumed and said so. |
| `links[].sources` | Where each number came from, by field name. Anything without one is listed back as "no source". |

`draft_template` (MCP) returns a complete example and the JSON schema.

## What the check finds

- **Parts that overlap at rest** (not counting a part and the one it hangs from): a size, a joint
  position or the default pose is off.
- **A motor that cannot hold the default pose**: the torque it needs against gravity is more than
  it gives. A motor past 80% just holding still is noted.
- **A total mass far from the documents'** (more than 10%): a part's mass is missing or wrong.
- **Whether it stands or holds by itself** for five seconds.

Then everything an imported robot has: *Play live* in the app, the check-up or the holding check,
and motor sizing ([Import](IMPORT.md)).

## Limits

- Parts are simple shapes. A part with a complex shape gets its look from a mesh only through a
  URDF or MuJoCo model ([Import](IMPORT.md)).
- A capsule is drawn and collides as a cylinder (URDF has no capsule).
- Creature Lab ships no language model. The assistant reads the documents and writes the draft;
  Creature Lab gives the format and the checks.
