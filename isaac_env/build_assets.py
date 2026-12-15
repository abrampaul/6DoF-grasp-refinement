"""Build the USD assets (Syncro 5 + connectors) into ./generated/ (git-ignored).

First build the URDF:  python3 ../robots/syncro5/build_urdf.py
Then:                  ./run.sh build_assets.py
"""
import argparse
import struct
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

ap = argparse.ArgumentParser()
add_launcher_args(ap)
args = ap.parse_args()
args.require_kit = True
args.physics = "isaacsim_physx"

import numpy as np  # noqa: E402

from isaaclab.physics import PhysicsCfg  # noqa: E402
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
MODELS = HERE.parent / "connectors" / "models"
URDF = HERE.parent / "robots/syncro5/generated/syncro5.urdf"
OBJ_MASS = 0.05                      # kg, same as the MuJoCo env
OBJ_INERTIA = (2e-5, 2e-5, 2e-5)
OBJ_COM = (0.0, 0.0, -0.01)


def read_stl(path):
    d = path.read_bytes()
    n = struct.unpack("<I", d[80:84])[0]
    t = np.frombuffer(d[84:], np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), n)["v"].reshape(-1, 3)
    pts, idx = np.unique(t, axis=0, return_inverse=True)
    return pts, idx.reshape(-1)


def build_connector(name):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

    path = OUT / f"{name}.usda"
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, f"/{name}")
    st.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    m = UsdPhysics.MassAPI.Apply(root.GetPrim())
    m.CreateMassAttr(OBJ_MASS)
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*OBJ_INERTIA))
    m.CreateCenterOfMassAttr(Gf.Vec3f(*OBJ_COM))
    for f in sorted((MODELS / name).glob(f"{name}_*.stl")):
        if f.stem.endswith("_visual"):
            continue
        pts, idx = read_stl(f)
        mesh = UsdGeom.Mesh.Define(st, f"/{name}/{f.stem}")
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(idx.tolist()))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(idx) // 3)))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([Gf.Vec3f(0.6, 0.62, 0.68)])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    st.Save()
    print("built", path)


def build_robot():
    conv = UrdfConverter(UrdfConverterCfg(
        asset_path=str(URDF), usd_dir=str(OUT / "syncro5"),
        fix_base=False,  # Isaac Lab adds the fixed base: the importer's joint breaks when cloned
        merge_fixed_joints=False,  # keep gripper_base_link: the grasp frame is defined on it
        force_usd_conversion=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",  # acceleration drives made the gripper swing for seconds
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=20.0, damping=1.0)),
    ))
    print("built", conv.usd_path)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args):
        for c in ("dsub_de9_plug", "circular_plug"):
            build_connector(c)
        build_robot()
