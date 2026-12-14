#!/usr/bin/env python3
"""Expand Addverb's Syncro 5 xacro into a plain URDF with absolute mesh paths.

The vendor files are NOT in this repo (no licence declared). Clone them first:
  git clone https://github.com/HumanoidAddverb/Syncro_5.git ~/Syncro_5
Then, with any python that has `xacro` (e.g. after sourcing ROS):
  python3 build_urdf.py [--ft] [--no-gripper]

No ROS workspace build is needed: $(find pkg) is resolved to the clone directly.
Output goes to ./generated/ (git-ignored).
"""
import argparse
import re
import tempfile
from pathlib import Path

import xacro

# Robot-side limits, from cobot_ros2/utility/include/utility/robot_config_info.h. The vendor URDF
# only has generic +-3 rad and 3 rad/s. The driver rejects velocity commands above 0.5 rad/s.
LIMITS = {"Joint_1": (-3.1, 3.1), "Joint_2": (-1.5, 1.7), "Joint_3": (-1.5, 3.3),
          "Joint_4": (-2.9, 2.9), "Joint_5": (-1.5, 1.5), "Joint_6": (-6.26, 6.26)}
MAX_VEL = 0.5     # rad/s
MAX_EFFORT = 60.0  # Nm

ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, default=Path.home() / "Syncro_5")
ap.add_argument("--no-gripper", action="store_true")
ap.add_argument("--ft", action="store_true", help="add the force/torque sensor (off in the vendor config)")
ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "generated" / "syncro5.urdf")
a = ap.parse_args()

pkgs = (a.repo / "cobot_ros2").resolve()
src = (pkgs / "addverb_cobot_description/urdf/syncro.urdf.xacro").read_text()
src = re.sub(r"\$\(find (\w+)\)", lambda m: str(pkgs / m[1]), src)
# The vendor payload_config.yaml selects the attachments; choose them explicitly here instead.
for prop, on in (("has_ft", a.ft), ("has_gripper", not a.no_gripper)):
    src, n = re.subn(rf'(<xacro:property name="{prop}"\s+value=")[^"]*(")', rf"\g<1>${{{on}}}\2", src)
    assert n == 1, f"{prop} not found: the vendor xacro changed"
with tempfile.NamedTemporaryFile("w", suffix=".xacro") as f:
    f.write(src); f.flush()
    doc = xacro.process_file(f.name)
done = set()
for j in doc.getElementsByTagName("joint"):
    if j.getAttribute("name") in LIMITS:
        lim, = j.getElementsByTagName("limit")
        lo, hi = LIMITS[j.getAttribute("name")]
        for k, v in (("lower", lo), ("upper", hi), ("velocity", MAX_VEL), ("effort", MAX_EFFORT)):
            lim.setAttribute(k, str(v))
        done.add(j.getAttribute("name"))
assert done == set(LIMITS), f"arm joints missing: {set(LIMITS) - done}"
urdf = doc.toprettyxml(indent="  ")
urdf = re.sub(r"package://(\w+)/", lambda m: f"{pkgs / m[1]}/", urdf)
missing = [p for p in re.findall(r'filename="([^"]+)"', urdf) if not Path(p).is_file()]
assert not missing, f"missing meshes: {missing}"
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(urdf)
print("wrote", a.out)
