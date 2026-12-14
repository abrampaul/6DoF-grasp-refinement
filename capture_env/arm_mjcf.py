"""Builds the MuJoCo model: placeholder 6-DoF arm + parallel-jaw gripper + one floating connector.

The arm is NOT the Addverb Syncro 5: UR5e-like link lengths (reach ~0.85 m), spherical
wrist. Replace the arm block once a real model exists; the environment only relies on
the names declared below.
"""
from pathlib import Path

ARM_JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]
FINGER_JOINTS = ["finger_l_slide", "finger_r_slide"]
FINGER_BODIES = ["finger_l", "finger_r"]
TCP_SITE = "tcp"
OBJ_BODY = "obj"

# name, axis, offset from the previous joint frame, link length (visual capsule along +z)
_CHAIN = [
    ("j1", "0 0 1", (0, 0, 0.163), 0.05),
    ("j2", "0 1 0", (0, 0, 0.0), 0.425),
    ("j3", "0 1 0", (0, 0, 0.425), 0.392),
    ("j4", "0 1 0", (0, 0, 0.392), 0.100),
    ("j5", "1 0 0", (0, 0, 0.100), 0.100),
    ("j6", "0 0 1", (0, 0, 0.100), 0.050),
]
JOINT_LIMIT = 3.14
MAX_QD = 1.0  # rad/s scale of a unit action


def build_mjcf(connector_dir, connector, stroke=0.045, finger_len=0.06, finger_w=0.012,
               finger_t=0.02, finger_force=40.0, timestep=0.004, obj_mass=0.05):
    d = Path(connector_dir)
    parts = sorted(f for f in d.glob(f"{connector}_*.stl") if not f.name.endswith("_visual.stl"))
    visual = d / f"{connector}_visual.stl"
    assets = "\n".join(f'    <mesh name="{f.stem}" file="{f}"/>' for f in parts)
    assets += f'\n    <mesh name="{visual.stem}" file="{visual}"/>'
    obj_geoms = "\n".join(
        f'      <geom type="mesh" mesh="{f.stem}" group="3" friction="0.8 0.005 0.0001" '
        f'solref="0.004 1" rgba="0.6 0.62 0.68 0.0"/>' for f in parts)
    obj_geoms += (f'\n      <geom type="mesh" mesh="{visual.stem}" group="1" contype="0" '
                  f'conaffinity="0" rgba="0.6 0.62 0.68 1"/>')

    # nested arm bodies
    body = ""
    close = ""
    pad = "      "
    for i, (j, axis, xyz, ln) in enumerate(_CHAIN):
        ind = "    " + "  " * i
        body += (f'{ind}<body name="link{i+1}" pos="{xyz[0]} {xyz[1]} {xyz[2]}">\n'
                 f'{ind}  <joint name="{j}" type="hinge" axis="{axis}" range="-{JOINT_LIMIT} {JOINT_LIMIT}" '
                 f'damping="0.5" armature="0.02"/>\n'
                 f'{ind}  <geom type="capsule" fromto="0 0 0 0 0 {ln}" size="0.04" rgba="0.7 0.7 0.75 1"/>\n')
        close = f"{ind}</body>\n" + close
    ind = "    " + "  " * len(_CHAIN)
    grip = f"""{ind}<body name="palm" pos="0 0 0.06">
{ind}  <geom type="box" size="0.05 0.015 0.01" rgba="0.2 0.2 0.25 1"/>
{ind}  <site name="{TCP_SITE}" pos="0 0 {0.01 + finger_len*0.7}" size="0.004" rgba="1 0 0 1"/>
"""
    for name, side in (("finger_l", 1), ("finger_r", -1)):
        grip += f"""{ind}  <body name="{name}" pos="0 {side*finger_t/2} 0.01">
{ind}    <joint name="{name}_slide" type="slide" axis="0 {side} 0" range="0 {stroke}" damping="5" armature="0.01"/>
{ind}    <geom type="box" pos="0 0 {finger_len/2}" size="{finger_w} {finger_t/2} {finger_len/2}"
{ind}          friction="1.5 0.01 0.0001" solref="0.004 1" rgba="0.9 0.5 0.1 1"/>
{ind}  </body>
"""
    grip += f"{ind}</body>\n"

    act = "\n".join(
        f'    <velocity name="v_{j}" joint="{j}" kv="60" ctrlrange="-3 3" forcerange="-150 150"/>'
        for j in ARM_JOINTS)
    act += "\n" + "\n".join(
        f'    <position name="p_{j}" joint="{j}" kp="800" kv="40" ctrlrange="0 {stroke}" '
        f'forcerange="-{finger_force} {finger_force}"/>' for j in FINGER_JOINTS)

    return f"""<mujoco model="capture">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep}" gravity="0 0 0" integrator="implicitfast" cone="elliptic"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <default><geom density="500" condim="4"/></default>
  <asset>
{assets}
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom type="cylinder" size="0.06 0.0815" pos="0 0 0.0815" rgba="0.3 0.3 0.3 1" contype="0" conaffinity="0"/>
    <body name="base" pos="0 0 0">
{body}{grip}{close}    </body>
    <body name="{OBJ_BODY}" pos="0.5 0 0.5">
      <freejoint name="obj_free"/>
      <inertial pos="0 0 -0.01" mass="{obj_mass}" diaginertia="2e-5 2e-5 2e-5"/>
{obj_geoms}
    </body>
  </worldbody>
  <actuator>
{act}
  </actuator>
</mujoco>
"""
