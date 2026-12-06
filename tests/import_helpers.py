"""Small robots written as files, for the import tests: a URDF quadruped, a URDF arm with a mesh
in a ROS package, and a MuJoCo model with its own motors and a keyframe."""

from __future__ import annotations

from pathlib import Path

#: The arm: two links lying along +x in the zero pose, so gravity's torque is easy to work out.
LINK1_M, LINK1_KG = 0.5, 2.0
LINK2_M, LINK2_KG = 0.4, 1.0
SHOULDER_LIMIT = 30.0
G = 9.81


def _inertial(mass: float, x: float = 0.0, z: float = 0.0) -> str:
    return (
        f'<inertial><origin xyz="{x} 0 {z}"/><mass value="{mass}"/>'
        f'<inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>'
    )


def quadruped_urdf(folder: Path) -> Path:
    """A 4 kg box on four two-joint legs, standing on spheres; every joint has an effort limit."""
    links = [
        '<link name="base">'
        + _inertial(4.0)
        + '<visual><geometry><box size="0.4 0.2 0.08"/></geometry>'
        '<material name="grey"><color rgba="0.6 0.6 0.6 1"/></material></visual>'
        '<collision><geometry><box size="0.4 0.2 0.08"/></geometry></collision></link>'
    ]
    joints = []
    for name, x, y in (
        ("fl", 0.15, 0.08),
        ("fr", 0.15, -0.08),
        ("rl", -0.15, 0.08),
        ("rr", -0.15, -0.08),
    ):
        links.append(
            f'<link name="{name}_thigh">'
            + _inertial(0.3, z=-0.07)
            + '<collision><origin xyz="0 0 -0.07"/><geometry><cylinder radius="0.015" '
            'length="0.14"/></geometry></collision></link>'
        )
        links.append(
            f'<link name="{name}_calf">'
            + _inertial(0.2, z=-0.07)
            + '<collision><origin xyz="0 0 -0.07"/><geometry><cylinder radius="0.012" '
            'length="0.14"/></geometry></collision>'
            '<collision><origin xyz="0 0 -0.14"/><geometry><sphere radius="0.02"/></geometry>'
            "</collision></link>"
        )
        joints.append(
            f'<joint name="{name}_hip" type="revolute"><parent link="base"/>'
            f'<child link="{name}_thigh"/><origin xyz="{x} {y} -0.04"/><axis xyz="0 1 0"/>'
            '<limit lower="-1.5" upper="1.5" effort="12" velocity="10"/></joint>'
        )
        joints.append(
            f'<joint name="{name}_knee" type="revolute"><parent link="{name}_thigh"/>'
            f'<child link="{name}_calf"/><origin xyz="0 0 -0.14"/><axis xyz="0 1 0"/>'
            '<limit lower="-2.5" upper="0.5" effort="20" velocity="10"/></joint>'
        )
    path = folder / "dog.urdf"
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<?xml version="1.0"?>\n<robot name="test_dog">' + "".join(links + joints) + "</robot>",
        encoding="utf-8",
    )
    return path


def _stl(path: Path) -> None:
    """A small tetrahedron as an ASCII STL file."""
    corners = [(0, 0, 0), (0.05, 0, 0), (0, 0.05, 0), (0, 0, 0.05)]
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    lines = ["solid tetra"]
    for a, b, c in faces:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {x} {y} {z}" for x, y, z in (corners[a], corners[b], corners[c])]
        lines += ["endloop", "endfacet"]
    lines.append("endsolid tetra")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def arm_urdf(root: Path) -> Path:
    """A two-link arm in a ROS package layout, bolted to "world". The elbow has no effort limit
    (the import must assume one); the hand's look is an STL mesh found through package://."""
    package = root / "test_arm_description"
    _stl(package / "meshes" / "hand.stl")
    urdf = f"""<?xml version="1.0"?>
<robot name="test_arm">
  <link name="world"/>
  <joint name="bolt" type="fixed"><parent link="world"/><child link="base_link"/></joint>
  <link name="base_link">{_inertial(5.0)}
    <collision><geometry><cylinder radius="0.06" length="0.04"/></geometry></collision></link>
  <link name="upper">{_inertial(LINK1_KG, x=LINK1_M / 2)}
    <collision><origin xyz="{LINK1_M / 2} 0 0" rpy="0 1.5708 0"/>
      <geometry><cylinder radius="0.02" length="{LINK1_M}"/></geometry></collision></link>
  <link name="fore">{_inertial(LINK2_KG, x=LINK2_M / 2)}
    <visual><origin xyz="{LINK2_M} 0 0"/>
      <geometry><mesh filename="package://test_arm_description/meshes/hand.stl"/></geometry></visual>
    <collision><origin xyz="{LINK2_M / 2} 0 0" rpy="0 1.5708 0"/>
      <geometry><cylinder radius="0.015" length="{LINK2_M}"/></geometry></collision></link>
  <joint name="shoulder" type="revolute"><parent link="base_link"/><child link="upper"/>
    <origin xyz="0 0 0.3"/><axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" effort="{SHOULDER_LIMIT}" velocity="3"/></joint>
  <joint name="elbow" type="revolute"><parent link="upper"/><child link="fore"/>
    <origin xyz="{LINK1_M} 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" velocity="3"/></joint>
</robot>
"""
    path = package / "urdf" / "arm.urdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(urdf, encoding="utf-8")
    return path


def biped_mjcf(folder: Path) -> Path:
    """A small MuJoCo model with a free joint, its own torque motors and a "home" keyframe."""
    xml = """<mujoco model="mini biped">
  <compiler angle="radian"/>
  <worldbody>
    <geom name="ground" type="plane" size="5 5 0.1"/>
    <body name="torso" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.08 0.1 0.08" mass="3"/>
      <body name="left_leg" pos="0 0.06 -0.08">
        <joint name="left_hip" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.5"/>
        <body name="left_foot" pos="0 0 -0.2">
          <joint name="left_ankle" axis="0 1 0" range="-0.6 0.6"/>
          <geom type="box" pos="0.02 0 -0.01" size="0.07 0.03 0.01" mass="0.2"/>
        </body>
      </body>
      <body name="right_leg" pos="0 -0.06 -0.08">
        <joint name="right_hip" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.5"/>
        <body name="right_foot" pos="0 0 -0.2">
          <joint name="right_ankle" axis="0 1 0" range="-0.6 0.6"/>
          <geom type="box" pos="0.02 0 -0.01" size="0.07 0.03 0.01" mass="0.2"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="left_hip" ctrlrange="-15 15"/>
    <motor joint="left_ankle" ctrlrange="-10 10"/>
    <motor joint="right_hip" ctrlrange="-15 15"/>
    <motor joint="right_ankle" ctrlrange="-10 10"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0 0 0.5 1 0 0 0 0.1 -0.1 0.1 -0.1"/>
  </keyframe>
</mujoco>
"""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "biped.xml"
    path.write_text(xml, encoding="utf-8")
    return path
