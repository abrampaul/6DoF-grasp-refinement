#!/usr/bin/env python3
"""Parametric placeholder meshes for a D-sub (DE-9 plug) and a circular connector.

Pure numpy, no other dependencies. Writes binary STL files, one convex part per
file (usable directly as collision hulls) plus a combined visual mesh per
connector, and a JSON of the parameters.

Units: metres in the files. Dimensions below are in millimetres.

Frame convention (both connectors):
  origin = centre of the mating face (front of the flange / front of the body)
  +Z     = direction the connector mates INTO (out of the plug face)
  +X     = long axis of the D-sub flange; arbitrary for the circular connector
  The body and cable side extend toward -Z.

DIMENSIONS ARE APPROXIMATE PLACEHOLDERS (D-sub from the usual DE-9 outline,
circular from a mid-size MIL-DTL-5015-style plug). Replace them with the
datasheet values for the real parts: edit the dicts below and re-run.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

MM = 1e-3

DSUB = dict(
    name="dsub_de9_plug",
    flange_w=30.8, flange_h=12.5, flange_t=1.0,   # mounting flange
    shell_top_w=16.9, shell_h=8.4, shell_len=7.9,  # D-shaped mating shell
    shell_angle_deg=10.0,                          # side slope of the D
    body_w=28.0, body_h=11.0, body_len=14.0,       # rear housing / solder cups
)

CIRC = dict(
    name="circular_plug",
    insert_d=24.0, insert_len=8.0,                 # protruding front insert
    nut_d=36.0, nut_len=20.0,                      # coupling ring
    body_d=30.0, body_len=18.0,                    # shell behind the ring
    back_d=26.0, back_len=22.0,                    # backshell / cable clamp
)


# ---------- primitives: each returns (verts[N,3], faces[M,3]) outward-wound ----
def prism(poly_xy, z0, z1):
    """Extrude a convex CCW polygon (list of (x,y)) from z0 to z1."""
    p = np.asarray(poly_xy, float)
    n = len(p)
    v = np.vstack([np.c_[p, np.full(n, z0)], np.c_[p, np.full(n, z1)]])
    f = []
    for i in range(1, n - 1):                      # bottom (normal -z)
        f.append([0, i + 1, i])
    for i in range(1, n - 1):                      # top (normal +z)
        f.append([n, n + i, n + i + 1])
    for i in range(n):                             # sides
        j = (i + 1) % n
        f.append([i, j, n + j])
        f.append([i, n + j, n + i])
    return v, np.asarray(f)


def box(cx, cy, w, h, z0, z1):
    return prism([(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2),
                  (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)], z0, z1)


def cylinder(d, z0, z1, seg=48):
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    return prism(np.c_[d / 2 * np.cos(a), d / 2 * np.sin(a)], z0, z1)


def d_shape(top_w, h, angle_deg):
    """Trapezoid: wide side up (+y), sides sloped inward by angle_deg."""
    bot_w = top_w - 2 * h * np.tan(np.radians(angle_deg))
    return [(-bot_w / 2, -h / 2), (bot_w / 2, -h / 2),
            (top_w / 2, h / 2), (-top_w / 2, h / 2)]


# ---------- checks and IO -----------------------------------------------------
def volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def is_closed(f):
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1,2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool((counts == 2).all())


def write_stl(path, v, f):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    with open(path, "wb") as fh:
        fh.write(b"placeholder connector".ljust(80, b" "))
        fh.write(struct.pack("<I", len(f)))
        for k in range(len(f)):
            fh.write(struct.pack("<12fH", *n[k], *tri[k].ravel(), 0))


def merge(parts):
    vs, fs, off = [], [], 0
    for v, f in parts:
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.vstack(vs), np.vstack(fs)


def build_dsub(p):
    ft = p["flange_t"]
    parts = {
        "flange": box(0, 0, p["flange_w"], p["flange_h"], -ft, 0.0),
        "shell": prism(d_shape(p["shell_top_w"], p["shell_h"], p["shell_angle_deg"]),
                       0.0, p["shell_len"]),
        "body": box(0, 0, p["body_w"], p["body_h"], -ft - p["body_len"], -ft),
    }
    return parts


def build_circ(p):
    z = 0.0
    parts = {}
    parts["insert"] = cylinder(p["insert_d"], z, z + p["insert_len"])
    parts["nut"] = cylinder(p["nut_d"], z - p["nut_len"], z)
    z -= p["nut_len"]
    parts["body"] = cylinder(p["body_d"], z - p["body_len"], z)
    z -= p["body_len"]
    parts["backshell"] = cylinder(p["back_d"], z - p["back_len"], z)
    return parts


def export(params, builder, outdir):
    name = params["name"]
    d = Path(outdir) / name
    d.mkdir(parents=True, exist_ok=True)
    parts = {k: (v * MM, f) for k, (v, f) in builder(params).items()}
    report = {}
    for k, (v, f) in parts.items():
        assert is_closed(f) and volume(v, f) > 0, f"{name}/{k} bad mesh"
        write_stl(d / f"{name}_{k}.stl", v, f)
    v, f = merge(list(parts.values()))
    write_stl(d / f"{name}_visual.stl", v, f)
    lo, hi = v.min(0), v.max(0)
    report = dict(params_mm=params, parts=sorted(parts),
                  bbox_min_m=lo.tolist(), bbox_max_m=hi.tolist(),
                  bbox_size_mm=((hi - lo) / MM).round(2).tolist(),
                  note="part volumes overlap slightly; total volume not meaningful")
    (d / f"{name}.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "models")
    for p, b in ((DSUB, build_dsub), (CIRC, build_circ)):
        r = export(p, b, out)
        print(f"{p['name']}: parts={r['parts']} bbox_mm={r['bbox_size_mm']}")
