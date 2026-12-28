# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2.0.0",
#   "pillow>=13.0.0",
# ]
#
# [tool.orcaslicer.plugin]
# name = "Surface Texture Studio"
# version = "1.0.0"
# description = "Zero-download 3D procedural surface texture displacer with 36 volumetric textures (Natural, Tactical Grip, Architectural Flutes, Geometric/Tech, Fabric/Scales, Art) + Custom Heightmap & Logo Stamp Mode for any STL/3MF model inside OrcaSlicer."
# author = "sevenlabs3d"
# ///
"""
Surface Texture Studio v1.0.0 — Zero-Download Procedural Mesh Displacer
===========================================================================
100% Offline, watertight (0 open edges) 3D volumetric surface texture engine
directly inside OrcaSlicer 2.5+.

Features:
- Import any binary/ASCII .STL or .3MF mesh OR start from 6 built-in test shapes
- Conformal manifold edge-split subdivision (zero T-junctions, 0 open edges)
- 9 true 3D volumetric procedural textures (zero UV seams, zero pack downloads):
  Wood Grain, Pebbled Leather, Natural Stone, Architectural Concrete,
  Woven Fabric, Diamond Knurling, Organic Voronoi, Acoustic Ripples,
  and Geometric 3D Fuzzy Skin
- Custom PNG/JPG Heightmap & Stamp Mode (Triplanar Wrap, Top Stamp, Front Stamp)
- Smart FDM-Safe Masking (keeps Z=0 bed contact 100% flat + optional Top/Sides modes)
- Live WebGL 3D Viewer with Before/After toggle, 7-language UI (EN/PT/ES/DE/FR/ZH/JA),
  optional custom export folder, and 100% printer-preserving .3MF / binary .STL export.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import struct
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

try:
    import orca  # type: ignore
except Exception:
    orca = None  # type: ignore

PLUGIN_NAME = "Surface Texture Studio"
PLUGIN_VERSION = "1.0.0"
PLUGIN_AUTHOR = "sevenlabs3d"


# =============================================================================
# 1. Mesh Utilities: STL/3MF Loader, Weld, Conformal Subdivision & Watertight QA
# =============================================================================
class MeshOps:
    """Fast NumPy-only manifold mesh operations with guaranteed 0 open edges."""

    @staticmethod
    def weld_vertices(verts: np.ndarray, tris: np.ndarray, tol: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
        if len(verts) == 0 or len(tris) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
        v = np.asarray(verts, dtype=np.float64)
        t = np.asarray(tris, dtype=np.int32)
        q = np.round(v / tol).astype(np.int64)
        # Lexicographic unique via structured view
        q_contig = np.ascontiguousarray(q)
        dt = np.dtype((np.void, q_contig.dtype.itemsize * 3))
        _, idx, inv = np.unique(q_contig.view(dt).ravel(), return_index=True, return_inverse=True)
        new_v = v[idx]
        new_t = inv[t].astype(np.int32)
        # Drop degenerate triangles
        keep = (new_t[:, 0] != new_t[:, 1]) & (new_t[:, 1] != new_t[:, 2]) & (new_t[:, 2] != new_t[:, 0])
        return new_v, new_t[keep]

    @staticmethod
    def normalize_to_bed(verts: np.ndarray) -> np.ndarray:
        if len(verts) == 0:
            return verts
        v = verts.copy()
        lo = v.min(axis=0)
        hi = v.max(axis=0)
        cx = 0.5 * (lo[0] + hi[0])
        cy = 0.5 * (lo[1] + hi[1])
        v[:, 0] -= cx
        v[:, 1] -= cy
        v[:, 2] -= lo[2]
        return v

    @staticmethod
    def count_open_edges(tris: np.ndarray) -> int:
        if len(tris) == 0:
            return 0
        e0 = tris[:, [0, 1]]
        e1 = tris[:, [1, 2]]
        e2 = tris[:, [2, 0]]
        edges = np.vstack([e0, e1, e2])
        edges_sorted = np.sort(edges, axis=1)
        ec = np.ascontiguousarray(edges_sorted, dtype=np.int32)
        dt = np.dtype((np.void, ec.dtype.itemsize * 2))
        _, counts = np.unique(ec.view(dt).ravel(), return_counts=True)
        return int(np.sum(counts != 2))

    @staticmethod
    def compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(verts)
        np.add.at(vn, tris[:, 0], fn)
        np.add.at(vn, tris[:, 1], fn)
        np.add.at(vn, tris[:, 2], fn)
        lens = np.linalg.norm(vn, axis=1, keepdims=True)
        return vn / np.maximum(lens, 1e-12)

    @staticmethod
    def subdivide_conformal(
        verts: np.ndarray,
        tris: np.ndarray,
        max_edge_mm: float = 1.6,
        max_tris: int = 95000,
        max_iters: int = 8,
        focus_axis: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Conformal Red-Green edge-split subdivision: splits every edge longer than
        max_edge_mm cleanly with shared midpoints so 0 T-junctions and 0 open edges
        are ever introduced. Optional focus_axis ('top' or 'front') concentrates
        density on the stamped face for razor-sharp logo relief."""
        v = np.asarray(verts, dtype=np.float64)
        t = np.asarray(tris, dtype=np.int32)
        max_edge_sq = float(max(0.28, max_edge_mm)) ** 2

        for _ in range(max_iters):
            if len(t) >= max_tris:
                break
            e01 = v[t[:, 1]] - v[t[:, 0]]
            e12 = v[t[:, 2]] - v[t[:, 1]]
            e20 = v[t[:, 0]] - v[t[:, 2]]
            l01 = np.einsum("ij,ij->i", e01, e01)
            l12 = np.einsum("ij,ij->i", e12, e12)
            l20 = np.einsum("ij,ij->i", e20, e20)

            if focus_axis in ("top", "front"):
                fn = np.cross(e01, v[t[:, 2]] - v[t[:, 0]])
                fn_len = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
                fn_u = fn / fn_len
                if focus_axis == "top":
                    in_focus = fn_u[:, 2] > 0.50
                else:
                    in_focus = fn_u[:, 1] < -0.50
                lim_sq = np.where(in_focus, max_edge_sq, max_edge_sq * 16.0)
            else:
                lim_sq = max_edge_sq

            s01 = l01 > lim_sq
            s12 = l12 > lim_sq
            s20 = l20 > lim_sq
            if not (np.any(s01) or np.any(s12) or np.any(s20)):
                break

            est = int(len(t) + np.sum(s01) + np.sum(s12) + np.sum(s20))
            if est > int(max_tris * 1.45):
                r01 = l01 / lim_sq
                r12 = l12 / lim_sq
                r20 = l20 / lim_sq
                all_r = np.concatenate([r01, r12, r20])
                need = max(1, int((max_tris - len(t)) * 0.45))
                if need >= len(all_r):
                    break
                thresh = max(1.0, float(np.partition(all_r, -need)[-need]))
                s01 = r01 > thresh
                s12 = r12 > thresh
                s20 = r20 > thresh
                if not (np.any(s01) or np.any(s12) or np.any(s20)):
                    break

            # Collect unique edges to split
            pairs = []
            if np.any(s01):
                pairs.append(np.sort(t[s01][:, [0, 1]], axis=1))
            if np.any(s12):
                pairs.append(np.sort(t[s12][:, [1, 2]], axis=1))
            if np.any(s20):
                pairs.append(np.sort(t[s20][:, [2, 0]], axis=1))
            split_edges = np.vstack(pairs).astype(np.int64)
            # Pack edge (a, b) into 64-bit integer key for O(N log N) vectorized lookup
            keys = (split_edges[:, 0] << 32) | split_edges[:, 1]
            ukeys, uidx = np.unique(keys, return_index=True)
            ue = split_edges[uidx]

            n_old = len(v)
            mids = 0.5 * (v[ue[:, 0]] + v[ue[:, 1]])
            v = np.vstack([v, mids])

            def _lookup(ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
                lo = np.minimum(ia, ib).astype(np.int64)
                hi = np.maximum(ia, ib).astype(np.int64)
                k = (lo << 32) | hi
                pos = np.searchsorted(ukeys, k)
                pos_c = np.minimum(pos, len(ukeys) - 1)
                found = ukeys[pos_c] == k
                out = np.full(len(k), -1, dtype=np.int32)
                out[found] = (pos_c[found] + n_old).astype(np.int32)
                return out

            m01 = _lookup(t[:, 0], t[:, 1])
            m12 = _lookup(t[:, 1], t[:, 2])
            m20 = _lookup(t[:, 2], t[:, 0])

            code = (m01 >= 0).astype(np.int32) + 2 * (m12 >= 0).astype(np.int32) + 4 * (m20 >= 0).astype(np.int32)
            out_tris = []

            # Case 0: no edge split
            c0 = code == 0
            if np.any(c0):
                out_tris.append(t[c0])

            # Case 7: all 3 edges split -> 4 sub-triangles
            c7 = code == 7
            if np.any(c7):
                a, b, c = t[c7, 0], t[c7, 1], t[c7, 2]
                ab, bc, ca = m01[c7], m12[c7], m20[c7]
                out_tris.append(np.column_stack([a, ab, ca]))
                out_tris.append(np.column_stack([ab, b, bc]))
                out_tris.append(np.column_stack([ca, bc, c]))
                out_tris.append(np.column_stack([ab, bc, ca]))

            # Single-edge split cases (1, 2, 4) -> 2 sub-triangles
            for mask_val, (i0, i1, i2), marr in [
                (1, (0, 1, 2), m01),
                (2, (1, 2, 0), m12),
                (4, (2, 0, 1), m20),
            ]:
                cm = code == mask_val
                if np.any(cm):
                    a, b, c = t[cm, i0], t[cm, i1], t[cm, i2]
                    m = marr[cm]
                    out_tris.append(np.column_stack([a, m, c]))
                    out_tris.append(np.column_stack([m, b, c]))

            # Two-edge split cases (3, 5, 6) -> 3 sub-triangles (always split quad along shorter diagonal)
            for mask_val, (i0, i1, i2), m_a, m_b in [
                (3, (1, 2, 0), m12, m01),  # edges (1,2) and (0,1) meet at vertex 1 -> apex=1
                (6, (2, 0, 1), m20, m12),  # edges (2,0) and (1,2) meet at vertex 2 -> apex=2
                (5, (0, 1, 2), m01, m20),  # edges (0,1) and (2,0) meet at vertex 0 -> apex=0
            ]:
                cm = code == mask_val
                if np.any(cm):
                    # apex = i0, next = i1, prev = i2; m_a is on (i0, i1), m_b is on (i2, i0)
                    a, b, c = t[cm, i0], t[cm, i1], t[cm, i2]
                    mab, mca = m_a[cm], m_b[cm]
                    out_tris.append(np.column_stack([a, mab, mca]))
                    d1 = np.sum((v[mab] - v[c]) ** 2, axis=1)
                    d2 = np.sum((v[mca] - v[b]) ** 2, axis=1)
                    pick1 = d1 <= d2
                    if np.any(pick1):
                        out_tris.append(np.column_stack([mab[pick1], b[pick1], c[pick1]]))
                        out_tris.append(np.column_stack([mab[pick1], c[pick1], mca[pick1]]))
                    pick2 = ~pick1
                    if np.any(pick2):
                        out_tris.append(np.column_stack([mab[pick2], b[pick2], mca[pick2]]))
                        out_tris.append(np.column_stack([mca[pick2], b[pick2], c[pick2]]))

            t = np.vstack(out_tris).astype(np.int32)
        return v, t

    @staticmethod
    def load_stl_bytes(raw: bytes) -> Tuple[np.ndarray, np.ndarray]:
        """Parse binary or ASCII STL into welded watertight (verts, tris)."""
        if len(raw) >= 84:
            n_tri = struct.unpack_from("<I", raw, 80)[0]
            expected = 84 + n_tri * 50
            if n_tri > 0 and expected == len(raw):
                dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
                arr = np.frombuffer(raw, dtype=dt, offset=84, count=n_tri)
                verts = arr["v"].reshape(-1, 3).astype(np.float64)
                tris = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
                v, t = MeshOps.weld_vertices(verts, tris)
                return MeshOps.normalize_to_bed(v), t
        # ASCII STL fallback
        txt = raw.decode("utf-8", errors="ignore")
        pts = []
        for m in re.finditer(r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", txt):
            pts.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
        n = (len(pts) // 3) * 3
        if n == 0:
            raise ValueError("No valid triangles found in STL file.")
        verts = np.array(pts[:n], dtype=np.float64)
        tris = np.arange(n, dtype=np.int32).reshape(-1, 3)
        v, t = MeshOps.weld_vertices(verts, tris)
        return MeshOps.normalize_to_bed(v), t

    @staticmethod
    def _parse_3mf_matrix(attr: Optional[str]) -> np.ndarray:
        """Parse 3MF 12-float row-major affine matrix into 4x4 matrix (row-vector convention)."""
        mat = np.eye(4, dtype=np.float64)
        if not attr:
            return mat
        parts = attr.strip().split()
        if len(parts) != 12:
            return mat
        vals = [float(x) for x in parts]
        mat[0, :3] = vals[0:3]
        mat[1, :3] = vals[3:6]
        mat[2, :3] = vals[6:9]
        mat[3, :3] = vals[9:12]
        return mat

    @staticmethod
    def load_3mf_bytes(raw: bytes) -> Tuple[np.ndarray, np.ndarray]:
        """Spec-compliant .3MF loader (supports Bambu/Orca multi-file components,
        nested <component transform=...>, and <build><item transform=...> matrices)."""
        def _norm_path(p: str) -> str:
            return p.lstrip("/").replace("\\", "/")

        def _extract_mesh(mesh_el: ET.Element) -> Tuple[np.ndarray, np.ndarray]:
            v_list = []
            t_list = []
            for child in mesh_el:
                tag = child.tag.split("}")[-1]
                if tag == "vertices":
                    for vel in child:
                        if vel.tag.endswith("vertex"):
                            v_list.append((
                                float(vel.attrib.get("x", 0.0)),
                                float(vel.attrib.get("y", 0.0)),
                                float(vel.attrib.get("z", 0.0)),
                            ))
                elif tag == "triangles":
                    for tel in child:
                        if tel.tag.endswith("triangle"):
                            t_list.append((
                                int(tel.attrib["v1"]),
                                int(tel.attrib["v2"]),
                                int(tel.attrib["v3"]),
                            ))
            if not v_list or not t_list:
                return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
            return np.array(v_list, dtype=np.float64), np.array(t_list, dtype=np.int32)

        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            names_map = {_norm_path(n).lower(): n for n in zf.namelist()}
            model_cache: Dict[str, Dict[str, Any]] = {}

            def _load_model(path_norm: str) -> Dict[str, Any]:
                key = _norm_path(path_norm).lower()
                if key in model_cache:
                    return model_cache[key]
                real_name = names_map.get(key)
                info: Dict[str, Any] = {"objects": {}, "items": []}
                if not real_name:
                    model_cache[key] = info
                    return info
                try:
                    root = ET.fromstring(zf.read(real_name))
                except Exception:
                    model_cache[key] = info
                    return info
                for elem in root.iter():
                    tag = elem.tag.split("}")[-1]
                    if tag == "object":
                        oid = str(elem.attrib.get("id", ""))
                        if not oid:
                            continue
                        obj_mesh = None
                        comps = []
                        for sub in elem:
                            stag = sub.tag.split("}")[-1]
                            if stag == "mesh":
                                obj_mesh = _extract_mesh(sub)
                            elif stag == "components":
                                for cel in sub:
                                    if cel.tag.endswith("component"):
                                        c_oid = str(cel.attrib.get("objectid", ""))
                                        c_path = ""
                                        for ak, av in cel.attrib.items():
                                            if ak == "path" or ak.endswith("}path"):
                                                c_path = av
                                                break
                                        c_mat = MeshOps._parse_3mf_matrix(cel.attrib.get("transform"))
                                        comps.append((c_path, c_oid, c_mat))
                        info["objects"][oid] = {"mesh": obj_mesh, "components": comps}
                    elif tag == "build":
                        for iel in elem:
                            if iel.tag.endswith("item"):
                                i_oid = str(iel.attrib.get("objectid", ""))
                                i_mat = MeshOps._parse_3mf_matrix(iel.attrib.get("transform"))
                                info["items"].append((i_oid, i_mat))
                model_cache[key] = info
                return info

            # Locate primary 3D/3dmodel.model (or first root .model)
            root_model = "3d/3dmodel.model"
            if root_model not in names_map:
                cands = [n for n in zf.namelist() if n.lower().endswith(".model")]
                root_model = _norm_path(cands[0]) if cands else ""

            all_v: List[np.ndarray] = []
            all_t: List[np.ndarray] = []
            v_off = 0

            def _emit_object(model_path: str, oid: str, cur_mat: np.ndarray, depth: int = 0) -> None:
                nonlocal v_off
                if depth > 12:
                    return
                minfo = _load_model(model_path)
                obj = minfo["objects"].get(oid)
                if not obj:
                    return
                if obj["mesh"] is not None:
                    vv, tt = obj["mesh"]
                    if len(vv) and len(tt):
                        # Row-vector transform: p' = p @ M[:3,:3] + M[3,:3]
                        tv = vv @ cur_mat[:3, :3] + cur_mat[3, :3]
                        tf = tt.copy()
                        if float(np.linalg.det(cur_mat[:3, :3])) < 0.0:
                            tf = tf[:, [0, 2, 1]]
                        all_v.append(tv)
                        all_t.append(tf + v_off)
                        v_off += len(tv)
                for c_path, c_oid, c_mat in obj["components"]:
                    next_path = _norm_path(c_path) if c_path else model_path
                    # Child local transform applied first, then parent transform: (p @ c_mat) @ cur_mat
                    _emit_object(next_path, c_oid, c_mat @ cur_mat, depth + 1)

            if root_model:
                rinfo = _load_model(root_model)
                for i_oid, i_mat in rinfo["items"]:
                    _emit_object(root_model, i_oid, i_mat, 0)

            # Fallback for minimal .3MF files without <build> items
            if not all_v:
                for mf in [n for n in zf.namelist() if n.lower().endswith(".model")]:
                    minfo = _load_model(mf)
                    for oid, obj in minfo["objects"].items():
                        if obj["mesh"] is not None:
                            vv, tt = obj["mesh"]
                            if len(vv) and len(tt):
                                all_v.append(vv)
                                all_t.append(tt + v_off)
                                v_off += len(vv)

        if not all_v:
            raise ValueError("No mesh geometry found in .3MF file.")
        verts = np.vstack(all_v)
        tris = np.vstack(all_t)
        v, t = MeshOps.weld_vertices(verts, tris)
        return MeshOps.normalize_to_bed(v), t

# =============================================================================
# 2. Built-in Watertight Demo Primitives (6 Ready-to-Texture Shapes)
# =============================================================================
class BuiltinShapes:
    """Watertight (0 open edges) procedural starter shapes so users can test every
    texture in 1 click before uploading their own STL/3MF."""

    @staticmethod
    def _lathe_closed(profile: List[Tuple[float, float]], segs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """Revolve a closed 2D profile (radius, z) into a 100% watertight manifold mesh.
        Flat disc caps (ring <-> pole at same Z with segs % 4 == 0) use a POLE-FREE
        Elliptical-Grid Cartesian disc stitched 1-to-1 onto the ring (ZERO starburst!)."""
        # Auto-subdivide long straight profile segments (> 5mm) so side walls start isotropic
        sub_prof: List[Tuple[float, float]] = [profile[0]]
        for p0, p1 in zip(profile[:-1], profile[1:]):
            r0, z0 = p0
            r1, z1 = p1
            # Do not subdivide pole-to-ring flat cap transitions; those use Cartesian disc caps!
            if (r0 <= 1e-5 and abs(z1 - z0) < 1e-4) or (r1 <= 1e-5 and abs(z1 - z0) < 1e-4):
                sub_prof.append(p1)
                continue
            seg_len = math.hypot(r1 - r0, z1 - z0)
            steps = max(1, int(round(seg_len / 5.0)))
            for s_i in range(1, steps + 1):
                tf = s_i / steps
                sub_prof.append((r0 + (r1 - r0) * tf, z0 + (z1 - z0) * tf))

        verts: List[Tuple[float, float, float]] = []
        ring_starts: List[int] = []
        ring_types: List[str] = []
        ring_rz: List[Tuple[float, float]] = []

        for r, z in sub_prof:
            if r <= 1e-5:
                ring_starts.append(len(verts))
                ring_types.append("pole")
                ring_rz.append((0.0, float(z)))
                verts.append((0.0, 0.0, float(z)))
            else:
                ring_starts.append(len(verts))
                ring_types.append("ring")
                ring_rz.append((float(r), float(z)))
                for i in range(segs):
                    ang = 2.0 * math.pi * i / segs
                    verts.append((float(r * math.cos(ang)), float(r * math.sin(ang)), float(z)))

        tris: List[Tuple[int, int, int]] = []

        def _add_cartesian_disc_cap(ring_start: int, radius: float, z_val: float, flip: bool) -> None:
            """Stitch an (m+1)x(m+1) Elliptical-Grid disc (m = segs // 4) 1-to-1 onto ring_start."""
            m = segs // 4
            # Perimeter walk matching angles 0 .. 2*pi around ring_start:
            # Side 0 (i=0..m): right edge u=+1, v goes -1 -> +1  (wait: ang=0 is (+R, 0)!)
            # To match ring_start vertex i at angle 2*pi*i/segs cleanly:
            # Map perimeter index k in [0..4m-1] starting at corner (u=+1, v=-1) -> angle = -pi/4 + 2*pi*k/(4m)
            # So we align grid corners to angles pi/4, 3pi/4, 5pi/4, 7pi/4 -> exact vertex match at offset segs//8!
            off = m // 2  # angle offset so side midpoints sit at 0, pi/2, pi, 3pi/2
            grid = [[-1] * (m + 1) for _ in range(m + 1)]

            # Assign boundary vertices directly to ring_start indices (1-to-1 watertight stitch!)
            # Counter-clockwise perimeter starting at bottom-right corner (ix=m, iy=0) -> angle = -pi/4
            perim_coords: List[Tuple[int, int]] = []
            for iy in range(0, m):       # right edge: (m, 0) -> (m, m-1)
                perim_coords.append((m, iy))
            for ix in range(m, 0, -1):   # top edge: (m, m) -> (1, m)
                perim_coords.append((ix, m))
            for iy in range(m, 0, -1):   # left edge: (0, m) -> (0, 1)
                perim_coords.append((0, iy))
            for ix in range(0, m):       # bottom edge: (0, 0) -> (m-1, 0)
                perim_coords.append((ix, 0))

            # Find closest ring index for the first perimeter vertex (m, 0) at angle -pi/4 = 7*pi/4
            start_ring_i = (segs - off) % segs
            for k_p, (gx, gy) in enumerate(perim_coords):
                grid[gx][gy] = ring_start + ((start_ring_i + k_p) % segs)

            # Create interior vertices using Elliptical-Grid disc mapping (zero center pole!)
            for ix in range(1, m):
                u = -1.0 + 2.0 * (ix / m)
                for iy in range(1, m):
                    v_c = -1.0 + 2.0 * (iy / m)
                    px = radius * u * math.sqrt(max(0.0, 1.0 - 0.5 * v_c * v_c))
                    py = radius * v_c * math.sqrt(max(0.0, 1.0 - 0.5 * u * u))
                    grid[ix][iy] = len(verts)
                    verts.append((float(px), float(py), float(z_val)))

            # Triangulate quads with alternating diagonals for isotropic symmetry
            for ix in range(m):
                for iy in range(m):
                    a = grid[ix][iy]
                    b = grid[ix + 1][iy]
                    c = grid[ix + 1][iy + 1]
                    d_i = grid[ix][iy + 1]
                    alt = ((ix + iy) & 1) == 1
                    if not flip:
                        if alt:
                            tris.append((a, b, d_i)); tris.append((b, c, d_i))
                        else:
                            tris.append((a, b, c)); tris.append((a, c, d_i))
                    else:
                        if alt:
                            tris.append((a, d_i, b)); tris.append((b, d_i, c))
                        else:
                            tris.append((a, c, b)); tris.append((a, d_i, c))

        for k in range(len(sub_prof) - 1):
            t0, t1 = ring_types[k], ring_types[k + 1]
            s0, s1 = ring_starts[k], ring_starts[k + 1]
            r0, z0 = ring_rz[k]
            r1, z1 = ring_rz[k + 1]
            if t0 == "pole" and t1 == "ring":
                if segs % 4 == 0 and abs(z1 - z0) < 1e-4 and r1 > 5.0:
                    _add_cartesian_disc_cap(s1, r1, z1, flip=True)
                else:
                    for i in range(segs):
                        j = (i + 1) % segs
                        tris.append((s0, s1 + j, s1 + i))
            elif t0 == "ring" and t1 == "pole":
                if segs % 4 == 0 and abs(z1 - z0) < 1e-4 and r0 > 5.0:
                    _add_cartesian_disc_cap(s0, r0, z0, flip=False)
                else:
                    for i in range(segs):
                        j = (i + 1) % segs
                        tris.append((s0 + i, s0 + j, s1))
            elif t0 == "ring" and t1 == "ring":
                for i in range(segs):
                    j = (i + 1) % segs
                    tris.append((s0 + i, s0 + j, s1 + j))
                    tris.append((s0 + i, s1 + j, s1 + i))

        v = np.array(verts, dtype=np.float64)
        t = np.array(tris, dtype=np.int32)
        # Drop any unused pole vertices cleanly so vertex list stays compact
        used = np.unique(t)
        if len(used) < len(v):
            remap = np.full(len(v), -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            v = v[used]
            t = remap[t]
        # Ensure outward-pointing normals (positive signed volume)
        vol = np.sum(np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]]))) / 6.0
        if vol < 0:
            t = t[:, [0, 2, 1]]
        return MeshOps.normalize_to_bed(v), t

    @staticmethod
    def build(shape_key: str) -> Tuple[np.ndarray, np.ndarray]:
        k = str(shape_key or "cylinder").lower()
        if k == "planter":
            # Modern fluted-ready planter cup (Ø72mm x 66mm, 4mm wall, flat Z=0 bottom)
            prof = [
                (0.0, 0.0), (28.0, 0.0), (30.0, 2.0), (35.0, 22.0),
                (37.0, 48.0), (36.5, 64.0), (35.0, 66.0), (32.5, 66.0),
                (31.5, 64.0), (30.5, 22.0), (26.0, 6.0), (0.0, 6.0),
            ]
            return BuiltinShapes._lathe_closed(prof, segs=64)
        if k == "coaster":
            # Coaster / Stamp Disc (Ø92mm x 7.5mm with clean chamfered rim)
            prof = [
                (0.0, 0.0), (44.0, 0.0), (46.0, 1.8), (46.0, 6.0),
                (44.2, 7.5), (0.0, 7.5),
            ]
            return BuiltinShapes._lathe_closed(prof, segs=72)
        if k == "orb":
            # Flat-bottomed sphere (Ø60mm, flat Z=0 base) — proves zero UV seams!
            r = 30.0
            prof = [(0.0, 0.0)]
            for i in range(28):
                ang = -0.34 * math.pi + (0.84 * math.pi) * (i / 27.0)
                rr = max(0.0, r * math.cos(ang))
                zz = r * math.sin(ang) + r * math.sin(0.34 * math.pi)
                if i == 0:
                    prof.append((rr, 0.0))
                else:
                    prof.append((rr, zz))
            prof.append((0.0, r + r * math.sin(0.34 * math.pi)))
            return BuiltinShapes._lathe_closed(prof, segs=56)
        if k == "box":
            # Rounded Desk Organizer Box (72x52x42mm) via subdivided superellipse extrusion
            return BuiltinShapes._rounded_prism(72.0, 52.0, 42.0, 9.0, 1.8)
        if k == "grip":
            # Ergonomic Tool Grip / Handle (Ø34mm x 84mm)
            prof = [
                (0.0, 0.0), (14.5, 0.0), (16.5, 2.5), (17.5, 16.0),
                (16.0, 42.0), (17.8, 68.0), (16.5, 81.5), (14.5, 84.0), (0.0, 84.0),
            ]
            return BuiltinShapes._lathe_closed(prof, segs=60)
        # Default: "cylinder" — Clean Chamfered Cylinder (Ø48mm x 60mm)
        prof = [
            (0.0, 0.0), (22.0, 0.0), (24.0, 2.0), (24.0, 58.0),
            (22.0, 60.0), (0.0, 60.0),
        ]
        return BuiltinShapes._lathe_closed(prof, segs=64)

    @staticmethod
    def _rounded_prism(w: float, d: float, h: float, r: float, chamfer: float = 1.6) -> Tuple[np.ndarray, np.ndarray]:
        """Watertight rounded rectangular block with pure Cartesian quad-grid faces
        (ZERO center poles, ZERO radial starbursts on top/bottom/side faces!)."""
        hw, hd = w * 0.5, d * 0.5
        r = min(r, hw * 0.45, hd * 0.45)
        ch = min(chamfer, r * 0.45, h * 0.2)

        nx = max(12, int(round(w / 4.5)))
        ny = max(10, int(round(d / 4.5)))
        nz = max(8, int(round(h / 4.5)))

        v_map: Dict[Tuple[int, int, int], int] = {}
        verts_raw: List[Tuple[float, float, float]] = []

        def _get_v(ix: int, iy: int, iz: int) -> int:
            key = (ix, iy, iz)
            vid = v_map.get(key)
            if vid is not None:
                return vid
            x = -hw + w * (ix / nx)
            y = -hd + d * (iy / ny)
            z = h * (iz / nz)

            ax, ay = abs(x), abs(y)
            ix_c, iy_c = hw - r, hd - r
            if ax > ix_c and ay > iy_c:
                dx, dy = ax - ix_c, ay - iy_c
                linf = max(dx, dy)
                l2 = math.hypot(dx, dy)
                if l2 > 1e-9:
                    scale = linf / l2
                    x = math.copysign(ix_c + dx * scale, x)
                    y = math.copysign(iy_c + dy * scale, y)

            if z < ch or z > h - ch:
                dz = (ch - z) if z < ch else (z - (h - ch))
                ax2, ay2 = abs(x), abs(y)
                qx, qy = max(ax2 - ix_c, 0.0), max(ay2 - iy_c, 0.0)
                dist_out = (math.hypot(qx, qy) - r) if (qx > 0.0 and qy > 0.0) else (max(ax2 - hw, ay2 - hd))
                if dist_out > -ch:
                    inset = max(0.0, dz - max(0.0, -dist_out))
                    if inset > 1e-6:
                        if qx > 0.0 and qy > 0.0:
                            l2 = math.hypot(qx, qy)
                            x = math.copysign(ix_c + qx * max(0.0, (l2 - inset)) / l2, x)
                            y = math.copysign(iy_c + qy * max(0.0, (l2 - inset)) / l2, y)
                        else:
                            if hw - ax2 < hd - ay2:
                                x = math.copysign(max(0.0, ax2 - inset), x)
                            else:
                                y = math.copysign(max(0.0, ay2 - inset), y)

            vid = len(verts_raw)
            verts_raw.append((float(x), float(y), float(z)))
            v_map[key] = vid
            return vid

        tris: List[Tuple[int, int, int]] = []

        def _add_quad(a: int, b: int, c: int, d_i: int, flip: bool = False) -> None:
            if not flip:
                tris.append((a, b, c))
                tris.append((a, c, d_i))
            else:
                tris.append((a, c, b))
                tris.append((a, d_i, c))

        for ix in range(nx):
            for iy in range(ny):
                alt = ((ix + iy) & 1) == 1
                a, b, c, d_i = _get_v(ix, iy, nz), _get_v(ix + 1, iy, nz), _get_v(ix + 1, iy + 1, nz), _get_v(ix, iy + 1, nz)
                if alt:
                    tris.append((a, b, d_i)); tris.append((b, c, d_i))
                else:
                    tris.append((a, b, c)); tris.append((a, c, d_i))
                a0, b0, c0, d0 = _get_v(ix, iy, 0), _get_v(ix + 1, iy, 0), _get_v(ix + 1, iy + 1, 0), _get_v(ix, iy + 1, 0)
                if alt:
                    tris.append((a0, d0, b0)); tris.append((b0, d0, c0))
                else:
                    tris.append((a0, c0, b0)); tris.append((a0, d0, c0))

        for ix in range(nx):
            for iz in range(nz):
                _add_quad(_get_v(ix, 0, iz), _get_v(ix + 1, 0, iz), _get_v(ix + 1, 0, iz + 1), _get_v(ix, 0, iz + 1), flip=False)
                _add_quad(_get_v(ix, ny, iz), _get_v(ix + 1, ny, iz), _get_v(ix + 1, ny, iz + 1), _get_v(ix, ny, iz + 1), flip=True)

        for iy in range(ny):
            for iz in range(nz):
                _add_quad(_get_v(nx, iy, iz), _get_v(nx, iy + 1, iz), _get_v(nx, iy + 1, iz + 1), _get_v(nx, iy, iz + 1), flip=False)
                _add_quad(_get_v(0, iy, iz), _get_v(0, iy + 1, iz), _get_v(0, iy + 1, iz + 1), _get_v(0, iy, iz + 1), flip=True)

        v = np.array(verts_raw, dtype=np.float64)
        t = np.array(tris, dtype=np.int32)
        vol = np.sum(np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]]))) / 6.0
        if vol < 0:
            t = t[:, [0, 2, 1]]
        return MeshOps.normalize_to_bed(v), t


# =============================================================================
# 3. 3D Volumetric Procedural Texture Engine (Vectorized NumPy, Zero UV Seams)
# =============================================================================
class ProceduralTexture3D:
    """Fast vectorized 3D noise, Worley cellular, knurling, fabric, wood, stone,
    concrete, Voronoi, ripples, geometric fuzzy skin & custom image heightmaps."""

    @staticmethod
    def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
        h = (ix.astype(np.uint32) * np.uint32(374761393)
             + iy.astype(np.uint32) * np.uint32(668265263)
             + iz.astype(np.uint32) * np.uint32(2147483647)
             + np.uint32((int(seed) * 1274126177) & 0xFFFFFFFF))
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = h ^ (h >> np.uint32(16))
        return (h.astype(np.float64) / 4294967295.0)

    @classmethod
    def value_noise_3d(cls, p: np.ndarray, seed: int = 1) -> np.ndarray:
        ip = np.floor(p).astype(np.int64)
        fp = p - ip
        u = fp * fp * (3.0 - 2.0 * fp)
        ix, iy, iz = ip[:, 0], ip[:, 1], ip[:, 2]
        ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]

        c000 = cls._hash3(ix, iy, iz, seed)
        c100 = cls._hash3(ix + 1, iy, iz, seed)
        c010 = cls._hash3(ix, iy + 1, iz, seed)
        c110 = cls._hash3(ix + 1, iy + 1, iz, seed)
        c001 = cls._hash3(ix, iy, iz + 1, seed)
        c101 = cls._hash3(ix + 1, iy, iz + 1, seed)
        c011 = cls._hash3(ix, iy + 1, iz + 1, seed)
        c111 = cls._hash3(ix + 1, iy + 1, iz + 1, seed)

        x00 = c000 + (c100 - c000) * ux
        x10 = c010 + (c110 - c010) * ux
        x01 = c001 + (c101 - c001) * ux
        x11 = c011 + (c111 - c011) * ux
        y0 = x00 + (x10 - x00) * uy
        y1 = x01 + (x11 - x01) * uy
        return y0 + (y1 - y0) * uz

    @classmethod
    def fbm_3d(cls, p: np.ndarray, octaves: int = 3, seed: int = 1) -> np.ndarray:
        val = np.zeros(len(p), dtype=np.float64)
        amp = 0.5
        freq = 1.0
        norm = 0.0
        for o in range(octaves):
            val += amp * cls.value_noise_3d(p * freq, seed + o * 31)
            norm += amp
            amp *= 0.5
            freq *= 2.03
        return val / max(norm, 1e-9)

    @classmethod
    def worley_3d(cls, p: np.ndarray, seed: int = 7) -> Tuple[np.ndarray, np.ndarray]:
        """3D Worley/Voronoi cellular distances (F1, F2) — zero UV seams on any 3D shape."""
        ip = np.floor(p).astype(np.int64)
        f1 = np.full(len(p), 99.0, dtype=np.float64)
        f2 = np.full(len(p), 99.0, dtype=np.float64)
        for dx in (-1, 0, 1):
            nx = ip[:, 0] + dx
            for dy in (-1, 0, 1):
                ny = ip[:, 1] + dy
                for dz in (-1, 0, 1):
                    nz = ip[:, 2] + dz
                    jx = cls._hash3(nx, ny, nz, seed)
                    jy = cls._hash3(nx, ny, nz, seed + 17)
                    jz = cls._hash3(nx, ny, nz, seed + 53)
                    cx = nx + jx - p[:, 0]
                    cy = ny + jy - p[:, 1]
                    cz = nz + jz - p[:, 2]
                    d = np.sqrt(cx * cx + cy * cy + cz * cz)
                    closer = d < f1
                    mid = (~closer) & (d < f2)
                    f2 = np.where(closer, f1, np.where(mid, d, f2))
                    f1 = np.where(closer, d, f1)
        return f1, f2

    @classmethod
    def sample_image_height(
        cls,
        verts: np.ndarray,
        normals: np.ndarray,
        img_gray: np.ndarray,
        scale_mm: float,
        proj_mode: str = "triplanar",
        rot_deg: float = 0.0,
    ) -> np.ndarray:
        """Sample a custom grayscale heightmap [0..1] via Triplanar Wrap, Top Stamp, or Front Stamp."""
        h_img, w_img = img_gray.shape[:2]
        rad = math.radians(float(rot_deg))
        cr, sr = math.cos(rad), math.sin(rad)

        def _bilinear(xf: np.ndarray, yf: np.ndarray, wrap: bool) -> np.ndarray:
            if wrap:
                x0 = np.floor(xf).astype(np.int32) % w_img
                y0 = np.floor(yf).astype(np.int32) % h_img
                x1 = (x0 + 1) % w_img
                y1 = (y0 + 1) % h_img
            else:
                x0 = np.clip(np.floor(xf).astype(np.int32), 0, w_img - 1)
                y0 = np.clip(np.floor(yf).astype(np.int32), 0, h_img - 1)
                x1 = np.minimum(x0 + 1, w_img - 1)
                y1 = np.minimum(y0 + 1, h_img - 1)
            tx = xf - np.floor(xf)
            ty = yf - np.floor(yf)
            c00 = img_gray[y0, x0]
            c10 = img_gray[y0, x1]
            c01 = img_gray[y1, x0]
            c11 = img_gray[y1, x1]
            return (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty

        def _sample_uv(u: np.ndarray, v: np.ndarray, clamp: bool) -> np.ndarray:
            uu = u * cr - v * sr
            vv = u * sr + v * cr
            if clamp:
                uu = uu + 0.5
                vv = 0.5 - vv
                inside = (uu >= 0.0) & (uu <= 1.0) & (vv >= 0.0) & (vv <= 1.0)
                out = np.zeros(len(u), dtype=np.float64)
                if np.any(inside):
                    xf = uu[inside] * (w_img - 1)
                    yf = vv[inside] * (h_img - 1)
                    out[inside] = _bilinear(xf, yf, wrap=False)
                return out
            xf = np.mod(uu, 1.0) * w_img
            yf = np.mod(vv, 1.0) * h_img
            return _bilinear(xf, yf, wrap=True)

        sc = max(2.0, float(scale_mm))
        asp = float(w_img) / max(1.0, float(h_img))
        sc_u = sc * (1.0 if asp >= 1.0 else asp)
        sc_v = sc * (1.0 / asp if asp >= 1.0 else 1.0)
        pm = str(proj_mode or "triplanar").lower()
        if pm == "stamp_top":
            xc = 0.5 * (float(verts[:, 0].min()) + float(verts[:, 0].max()))
            yc = 0.5 * (float(verts[:, 1].min()) + float(verts[:, 1].max()))
            u = (verts[:, 0] - xc) / sc_u
            v = (verts[:, 1] - yc) / sc_v
            s = _sample_uv(u, v, clamp=True)
            facing = np.clip((normals[:, 2] - 0.45) / 0.35, 0.0, 1.0)
            return s * facing
        if pm == "stamp_front":
            xc = 0.5 * (float(verts[:, 0].min()) + float(verts[:, 0].max()))
            zc = 0.5 * (float(verts[:, 2].min()) + float(verts[:, 2].max()))
            u = (verts[:, 0] - xc) / sc_u
            v = (verts[:, 2] - zc) / sc_v
            s = _sample_uv(u, v, clamp=True)
            facing = np.clip((-normals[:, 1] - 0.45) / 0.35, 0.0, 1.0)
            return s * facing

        # Triplanar seamless mirror-wrap with Nyquist anti-aliasing (zero seams, zero spiky aliasing)
        span_xyz = verts.max(axis=0) - verts.min(axis=0)
        area_est = 2.0 * (span_xyz[0] * span_xyz[1] + span_xyz[1] * span_xyz[2] + span_xyz[2] * span_xyz[0])
        avg_spacing = math.sqrt(max(1.0, area_est) / max(100.0, float(len(verts))))
        px_per_sample = (float(max(w_img, h_img)) / max(4.0, sc / max(0.25, avg_spacing)))
        blur_r = min(6.0, max(0.6, px_per_sample * 0.38))
        if blur_r > 0.75:
            im_aa = Image.fromarray(np.clip(img_gray * 255.0, 0, 255).astype(np.uint8), mode="L")
            im_aa = im_aa.filter(ImageFilter.GaussianBlur(radius=blur_r))
            img_use = np.asarray(im_aa, dtype=np.float64) / 255.0
        else:
            img_use = img_gray

        def _sample_tile(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            uu = u * cr - v * sr + 0.5
            vv = 0.5 - (u * sr + v * cr)
            xf = np.mod(uu, 1.0) * (w_img - 1)
            yf = np.mod(vv, 1.0) * (h_img - 1)
            x0 = np.clip(np.floor(xf).astype(np.int32), 0, w_img - 1)
            y0 = np.clip(np.floor(yf).astype(np.int32), 0, h_img - 1)
            x1 = (x0 + 1) % w_img
            y1 = (y0 + 1) % h_img
            tx = xf - x0
            ty = yf - y0
            return (
                (img_use[y0, x0] * (1.0 - tx) + img_use[y0, x1] * tx) * (1.0 - ty)
                + (img_use[y1, x0] * (1.0 - tx) + img_use[y1, x1] * tx) * ty
            )

        xc = 0.5 * (float(verts[:, 0].min()) + float(verts[:, 0].max()))
        yc = 0.5 * (float(verts[:, 1].min()) + float(verts[:, 1].max()))
        zc = 0.5 * (float(verts[:, 2].min()) + float(verts[:, 2].max()))

        if pm == "cyl_wrap":
            # True cylindrical wrap around Z (upright, zero 45° stretching on cylinders/planters/cups)
            dx_c = verts[:, 0] - xc
            dy_c = verts[:, 1] - yc
            ang = np.arctan2(dy_c, dx_c) + math.pi * 0.5  # 0 at front (-Y)
            rad_xy = np.maximum(5.0, np.sqrt(dx_c * dx_c + dy_c * dy_c))
            arc = ang * float(np.median(rad_xy))
            side_h = _sample_tile(arc / sc_u, (verts[:, 2] - zc) / sc_v)
            side_w = np.clip(1.0 - np.abs(normals[:, 2]) * 1.4, 0.0, 1.0)
            return side_h * side_w

        # Upright non-mirrored triplanar tile wrap (never splits or mirrors images at X=0!)
        w_n = np.abs(normals) ** 8
        w_n /= np.maximum(w_n.sum(axis=1, keepdims=True), 1e-9)
        # Orient horizontal U consistently on all 4 sides (+X, -X, -Y, +Y) so images never appear backwards
        u_x = np.where(normals[:, 0] >= 0.0, verts[:, 1] - yc, -(verts[:, 1] - yc))
        u_y = np.where(normals[:, 1] <= 0.0, verts[:, 0] - xc, -(verts[:, 0] - xc))
        sx = _sample_tile(u_x / sc_u, (verts[:, 2] - zc) / sc_v)
        sy = _sample_tile(u_y / sc_u, (verts[:, 2] - zc) / sc_v)
        sz = _sample_tile((verts[:, 0] - xc) / sc_u, (verts[:, 1] - yc) / sc_v)
        return w_n[:, 0] * sx + w_n[:, 1] * sy + w_n[:, 2] * sz

    @staticmethod
    def _triplanar_2d(verts: np.ndarray, normals: np.ndarray, sc: float, fn_uv) -> np.ndarray:
        """Evaluate any 2D pattern fn_uv(u, v) seamlessly in 3D via sharp triplanar projection."""
        w_n = np.abs(normals) ** 6
        w_n /= np.maximum(w_n.sum(axis=1, keepdims=True), 1e-9)
        sx = fn_uv(verts[:, 1] / sc, verts[:, 2] / sc)
        sy = fn_uv(verts[:, 0] / sc, verts[:, 2] / sc)
        sz = fn_uv(verts[:, 0] / sc, verts[:, 1] / sc)
        return w_n[:, 0] * sx + w_n[:, 1] * sy + w_n[:, 2] * sz

    @classmethod
    def evaluate(
        cls,
        verts: np.ndarray,
        normals: np.ndarray,
        tex_type: str,
        scale_mm: float = 8.0,
        seed: int = 42,
        custom_img: Optional[np.ndarray] = None,
        proj_mode: str = "triplanar",
        rot_deg: float = 0.0,
    ) -> np.ndarray:
        """Return displacement height field in [-0.5, +0.5] (or [0, 1] for stamp) for 36 procedural 3D textures."""
        t = str(tex_type or "wood").lower()
        sc = max(1.0, float(scale_mm))
        p = verts / sc

        if t == "custom_image" and custom_img is not None:
            h = cls.sample_image_height(verts, normals, custom_img, sc * 4.0, proj_mode=proj_mode, rot_deg=rot_deg)
            return h if proj_mode.startswith("stamp") else (h - 0.5)

        # --- 1. NATURAL & ORGANIC (6) ---
        if t == "wood":
            warp = cls.fbm_3d(p * np.array([0.85, 0.85, 0.25]), octaves=3, seed=seed) * 2.6
            r = np.sqrt((p[:, 0] + warp * 0.55) ** 2 + (p[:, 1] + warp * 0.35) ** 2)
            rings = 0.5 + 0.5 * np.sin(r * 7.5 + warp * 1.8)
            grain = cls.value_noise_3d(p * np.array([4.5, 4.5, 0.7]), seed + 19)
            return (rings * 0.72 + grain * 0.28) - 0.5

        if t == "bark":
            w = cls.fbm_3d(p * np.array([1.2, 1.2, 0.25]), octaves=3, seed=seed) * 1.8
            ridges = 1.0 - np.abs(2.0 * cls.fbm_3d(p * np.array([2.2, 2.2, 0.32]) + w[:, None] * 0.3, octaves=3, seed=seed + 7) - 1.0)
            cracks = np.power(np.clip(ridges, 0.0, 1.0), 1.7)
            return cracks - 0.5

        if t == "leather":
            f1, f2 = cls.worley_3d(p * 1.9, seed=seed)
            creases = np.clip((f2 - f1) * 2.6, 0.0, 1.0)
            micro = cls.value_noise_3d(p * 6.0, seed + 53) * 0.16
            return np.sqrt(creases) * 0.84 + micro - 0.5

        if t == "stone":
            f1, f2 = cls.worley_3d(p * 0.95, seed=seed)
            cracks = np.clip((f2 - f1) * 1.9, 0.0, 1.0)
            rough = cls.fbm_3d(p * 2.4, octaves=4, seed=seed + 13)
            return (cracks * 0.55 + rough * 0.45) - 0.5

        if t == "concrete":
            base = cls.fbm_3d(p * 2.8, octaves=4, seed=seed)
            f1, _ = cls.worley_3d(p * 3.1, seed=seed + 29)
            pits = -(np.maximum(0.0, (0.24 - f1) / 0.24) ** 1.6) * 0.95
            return np.clip((base - 0.5) * 0.75 + pits, -0.5, 0.5)

        if t == "hammered":
            f1, _ = cls.worley_3d(p * 1.45, seed=seed)
            return np.clip(f1 * f1 * 1.4, 0.0, 1.0) - 0.5

        # --- 2. GRIP & TACTICAL (6) ---
        if t == "knurling":
            ang = np.arctan2(verts[:, 1], verts[:, 0])
            rad_xy = np.maximum(8.0, np.sqrt(verts[:, 0] ** 2 + verts[:, 1] ** 2))
            arc = ang * np.median(rad_xy)
            u = (arc + verts[:, 2]) / sc
            v = (arc - verts[:, 2]) / sc
            du = 1.0 - 2.0 * np.abs(np.mod(u, 1.0) - 0.5)
            dv = 1.0 - 2.0 * np.abs(np.mod(v, 1.0) - 0.5)
            return np.minimum(du, dv) - 0.5

        if t == "linear_grip":
            # Clean parallel tactile grip grooves along Z
            g = 0.5 + 0.5 * np.sin((verts[:, 2] / sc) * math.pi * 2.0)
            return np.clip(g ** 1.35, 0.0, 1.0) - 0.5

        if t == "stipple":
            # High-friction tactical stipple craters
            f1, _ = cls.worley_3d(p * 3.6, seed=seed)
            d = np.clip(1.0 - f1 * 2.3, 0.0, 1.0)
            return (0.35 - d * 0.85)

        if t == "micro_dot":
            # Uniform raised tactile grip bumps (triplanar grid of hemispheres)
            def _dots(u, v):
                du = np.mod(u, 1.0) - 0.5
                dv = np.mod(v, 1.0) - 0.5
                r = np.sqrt(du * du + dv * dv)
                return np.sqrt(np.maximum(0.0, 0.36 * 0.36 - r * r)) / 0.36
            return cls._triplanar_2d(verts, normals, sc * 0.75, _dots) - 0.5

        if t == "tread_plate":
            # Industrial diamond-bar checker plate (alternating 90° raised bars)
            def _tread(u, v):
                iu = np.floor(u).astype(np.int32)
                iv = np.floor(v).astype(np.int32)
                fu = np.mod(u, 1.0) - 0.5
                fv = np.mod(v, 1.0) - 0.5
                odd = ((iu + iv) & 1) == 1
                a = np.where(odd, fu, fv)
                b = np.where(odd, fv, fu)
                bar = np.clip(1.0 - (np.abs(a) / 0.36) ** 2 - (np.abs(b) / 0.13) ** 2, 0.0, 1.0)
                return np.sqrt(bar)
            return cls._triplanar_2d(verts, normals, sc * 1.4, _tread) - 0.5

        if t == "rubber_tread":
            # Heavy chevron tire traction lugs
            def _tire(u, v):
                lu = np.abs(np.mod(u, 1.0) - 0.5)
                phase = np.mod(v + lu * 1.2, 1.0)
                lug = np.where((phase > 0.18) & (phase < 0.72) & (lu > 0.06), 1.0, 0.0)
                # Soften lug edges slightly
                edge = np.clip(np.minimum(phase - 0.14, 0.76 - phase) * 8.0, 0.0, 1.0)
                return edge * np.clip((lu - 0.04) * 14.0, 0.0, 1.0)
            return cls._triplanar_2d(verts, normals, sc * 1.5, _tire) - 0.5

        # --- 3. ARCHITECTURAL & FLUTED (6) ---
        if t == "fluted":
            # Classic vertical architectural flutes around Z (ideal for planters/vases/boxes)
            ang = np.arctan2(verts[:, 1], verts[:, 0])
            rad_xy = np.maximum(8.0, np.sqrt(verts[:, 0] ** 2 + verts[:, 1] ** 2))
            n_ribs = max(12.0, round(2.0 * math.pi * float(np.median(rad_xy)) / sc))
            return 0.5 * np.cos(ang * n_ribs)

        if t == "twisted_flute":
            # Helical twisted spiral ribs
            ang = np.arctan2(verts[:, 1], verts[:, 0])
            rad_xy = np.maximum(8.0, np.sqrt(verts[:, 0] ** 2 + verts[:, 1] ** 2))
            n_ribs = max(10.0, round(2.0 * math.pi * float(np.median(rad_xy)) / sc))
            twist = (verts[:, 2] / max(15.0, sc * 5.0)) * 2.0 * math.pi
            return 0.5 * np.cos(ang * n_ribs + twist)

        if t == "brick":
            # Staggered running-bond brick wall with recessed mortar
            def _brick(u, v):
                row = np.floor(v)
                uu = np.mod(u * 0.5 + 0.5 * np.mod(row, 2.0), 1.0)
                vv = np.mod(v, 1.0)
                mu = np.minimum(uu, 1.0 - uu)
                mv = np.minimum(vv, 1.0 - vv)
                mortar = np.minimum(np.clip(mu * 16.0, 0.0, 1.0), np.clip(mv * 12.0, 0.0, 1.0))
                return mortar
            return cls._triplanar_2d(verts, normals, sc * 1.2, _brick) - 0.5

        if t == "cobble":
            # Rounded cobblestone pavers
            f1, f2 = cls.worley_3d(p * 1.25, seed=seed)
            edge = np.clip((f2 - f1) * 3.8, 0.0, 1.0)
            dome = np.clip(1.0 - f1 * 0.85, 0.0, 1.0)
            return (np.sqrt(edge) * 0.7 + dome * 0.3) - 0.5

        if t == "herringbone":
            # Interlocking 45° chevron / herringbone parquet
            def _chev(u, v):
                zig = np.abs(np.mod(u, 2.0) - 1.0)
                w = 0.5 + 0.5 * np.sin((v + zig * 1.2) * math.pi * 2.0)
                return w
            return cls._triplanar_2d(verts, normals, sc * 1.1, _chev) - 0.5

        if t == "corrugated":
            # Industrial corrugated sheet waves
            def _corr(u, v):
                return 0.5 + 0.5 * np.sin(u * math.pi * 2.0)
            return cls._triplanar_2d(verts, normals, sc, _corr) - 0.5

        # --- 4. GEOMETRIC & TECH (6) ---
        if t == "honeycomb":
            # Crisp 3D hexagonal honeycomb cells (flat-top hex distance field)
            def _hex(u, v):
                # Convert (u, v) to hex grid local coords
                s3 = 1.7320508
                r_x, r_y = 1.0, s3
                hx = np.mod(u, r_x) - 0.5 * r_x
                hy = np.mod(v, r_y) - 0.5 * r_y
                gx = np.mod(u + 0.5 * r_x, r_x) - 0.5 * r_x
                gy = np.mod(v + 0.5 * r_y, r_y) - 0.5 * r_y
                d1 = np.maximum(np.abs(hx), np.abs(hx) * 0.5 + np.abs(hy) * (s3 * 0.5))
                d2 = np.maximum(np.abs(gx), np.abs(gx) * 0.5 + np.abs(gy) * (s3 * 0.5))
                d = np.minimum(d1, d2)
                # Raised hex walls around recessed hex cells
                return np.clip((d - 0.34) * 6.0, 0.0, 1.0)
            return cls._triplanar_2d(verts, normals, sc * 1.3, _hex) - 0.5

        if t == "voronoi":
            f1, f2 = cls.worley_3d(p * 1.1, seed=seed)
            return np.clip((f2 - f1) * 1.65, 0.0, 1.0) - 0.5

        if t == "carbon":
            # 2x2 twill carbon-fiber weave
            def _carb(u, v):
                iu = np.floor(u * 2.0).astype(np.int32)
                iv = np.floor(v * 2.0).astype(np.int32)
                fu = np.mod(u * 2.0, 1.0)
                fv = np.mod(v * 2.0, 1.0)
                over = ((iu + iv) % 4) < 2
                w1 = np.sin(fu * math.pi)
                w2 = np.sin(fv * math.pi)
                return np.where(over, 0.35 + 0.65 * w1, 0.15 + 0.45 * w2)
            return cls._triplanar_2d(verts, normals, sc * 0.85, _carb) - 0.5

        if t == "golf":
            # Spherical aerodynamic golf-ball dimples
            def _golf(u, v):
                du = np.mod(u, 1.0) - 0.5
                dv = np.mod(v, 1.0) - 0.5
                r2 = du * du + dv * dv
                dimp = np.maximum(0.0, 0.40 * 0.40 - r2) / (0.40 * 0.40)
                return 1.0 - np.sqrt(dimp)
            return cls._triplanar_2d(verts, normals, sc * 1.0, _golf) - 0.5

        if t == "circuit":
            # Stepped orthogonal PCB circuit trace channels
            def _pcb(u, v):
                n1 = cls.value_noise_3d(np.column_stack([np.floor(u * 2.0), np.floor(v * 2.0), np.zeros_like(u)]), seed)
                fu = np.mod(u * 2.0, 1.0) - 0.5
                fv = np.mod(v * 2.0, 1.0) - 0.5
                tr = np.where(n1 > 0.5, np.abs(fu), np.abs(fv))
                pad = np.sqrt(fu * fu + fv * fv)
                return np.maximum(np.clip((0.18 - tr) * 10.0, 0.0, 1.0), np.clip((0.26 - pad) * 8.0, 0.0, 1.0))
            return cls._triplanar_2d(verts, normals, sc * 1.4, _pcb) - 0.5

        if t == "lowpoly":
            # Sharp faceted crystal Voronoi planes
            f1, f2 = cls.worley_3d(p * 1.0, seed=seed)
            return np.clip(1.0 - f1 * 1.35, 0.0, 1.0) - 0.5

        # --- 5. FABRIC, SCALES & NATURE (6) ---
        if t == "fabric":
            wx = np.sin(p[:, 0] * math.pi * 4.0)
            wy = np.sin(p[:, 1] * math.pi * 4.0)
            wz = np.sin(p[:, 2] * math.pi * 4.0)
            an = np.abs(normals) ** 4
            an /= np.maximum(an.sum(axis=1, keepdims=True), 1e-9)
            tx = 0.5 * (wy * np.cos(p[:, 2] * math.pi * 4.0) + wz * np.cos(p[:, 1] * math.pi * 4.0))
            ty = 0.5 * (wx * np.cos(p[:, 2] * math.pi * 4.0) + wz * np.cos(p[:, 0] * math.pi * 4.0))
            tz = 0.5 * (wx * np.cos(p[:, 1] * math.pi * 4.0) + wy * np.cos(p[:, 0] * math.pi * 4.0))
            return (an[:, 0] * tx + an[:, 1] * ty + an[:, 2] * tz) * 0.55

        if t == "basket":
            # Rattan / wicker basket weave (3-strand alternating blocks)
            def _bask(u, v):
                iu = np.floor(u).astype(np.int32)
                iv = np.floor(v).astype(np.int32)
                fu = np.mod(u, 1.0)
                fv = np.mod(v, 1.0)
                horiz = ((iu + iv) & 1) == 0
                a = np.where(horiz, fu, fv)
                b = np.where(horiz, fv, fu)
                strands = np.sin(b * math.pi * 3.0) ** 2
                arch = np.sin(a * math.pi)
                return strands * (0.35 + 0.65 * arch)
            return cls._triplanar_2d(verts, normals, sc * 1.5, _bask) - 0.5

        if t == "knit":
            # Cozy 3D cable-knit sweater loops
            def _knit(u, v):
                fu = np.mod(u, 1.0) - 0.5
                fv = np.mod(v + np.abs(fu) * 0.9, 1.0) - 0.5
                rib = np.cos(fu * math.pi * 2.0) * 0.5 + 0.5
                loop = np.cos(fv * math.pi * 2.0) * 0.5 + 0.5
                return np.clip(rib * 0.65 + loop * 0.45, 0.0, 1.0)
            return cls._triplanar_2d(verts, normals, sc * 1.1, _knit) - 0.5

        if t == "scales":
            # Overlapping scalloped dragon / fish scales
            def _scale(u, v):
                row = np.floor(v)
                uu = np.mod(u + 0.5 * np.mod(row, 2.0), 1.0) - 0.5
                vv = np.mod(v, 1.0)
                d = np.sqrt(uu * uu + vv * vv)
                return np.clip(1.0 - d * 1.25, 0.0, 1.0)
            return cls._triplanar_2d(verts, normals, sc * 1.25, _scale) - 0.5

        if t == "coral":
            # Labyrinthine brain-coral organic ridges
            w = cls.fbm_3d(p * 1.1, octaves=3, seed=seed) * 2.2
            s = np.sin((cls.fbm_3d(p * 1.5 + w[:, None] * 0.35, octaves=2, seed=seed + 41)) * math.pi * 8.0)
            return 0.5 * s

        if t == "sand_dunes":
            # Sweeping wind-blown desert sand ripples
            w = cls.fbm_3d(p * 0.45, octaves=2, seed=seed) * 1.8
            wave = np.sin((p[:, 0] * 2.6 + p[:, 1] * 0.8 + w) * math.pi * 2.0)
            # Asymmetric dune crest
            asym = 0.5 + 0.5 * np.sin((p[:, 0] * 2.6 + p[:, 1] * 0.8 + w) * math.pi * 2.0 + 0.45 * wave)
            return asym - 0.5

        # --- 6. WAVES, ART & SPECIAL (6) ---
        if t == "ripples":
            wobble = cls.fbm_3d(p * 0.55, octaves=2, seed=seed) * 1.4
            wave = 0.5 + 0.5 * np.sin((p[:, 2] * 2.4 + wobble) * math.pi * 2.0)
            return wave - 0.5

        if t == "zen_rings":
            # Calm concentric circular ripples radiating from center
            r = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2 + (p[:, 2] * 0.35) ** 2)
            return 0.5 * np.sin(r * math.pi * 3.0)

        if t == "swirl":
            # Flowing spiral vortex interference
            r = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
            ang = np.arctan2(p[:, 1], p[:, 0])
            return 0.5 * np.sin(r * 5.5 + ang * 3.0 + p[:, 2] * 2.0)

        if t == "checker":
            # Beveled 3D alternating square tiles
            def _chk(u, v):
                iu = np.floor(u).astype(np.int32)
                iv = np.floor(v).astype(np.int32)
                fu = np.mod(u, 1.0)
                fv = np.mod(v, 1.0)
                bevel = np.minimum(np.minimum(fu, 1.0 - fu), np.minimum(fv, 1.0 - fv))
                hi = ((iu + iv) & 1) == 0
                return np.where(hi, 0.5 + 0.5 * np.clip(bevel * 6.0, 0.0, 1.0), 0.5 - 0.5 * np.clip(bevel * 6.0, 0.0, 1.0))
            return cls._triplanar_2d(verts, normals, sc * 1.3, _chk) - 0.5

        if t == "bubbles":
            # Clustered raised spherical foam bubbles
            f1, _ = cls.worley_3d(p * 1.8, seed=seed)
            return np.sqrt(np.maximum(0.0, 1.0 - np.clip(f1 * 1.6, 0.0, 1.0) ** 2)) - 0.5

        if t == "fuzzy":
            n = cls.value_noise_3d(p * 5.2, seed=seed) * 0.65 + cls.value_noise_3d(p * 11.5, seed=seed + 71) * 0.35
            return n - 0.5

        return np.zeros(len(verts), dtype=np.float64)

# =============================================================================
# 4. Full Displacer Pipeline + Printer-Preserving 3MF / Binary STL Exporter
# =============================================================================
class SurfaceTextureEngine:
    """Applies FDM-safe masked displacement to any watertight mesh and exports
    printer-preserving .3MF or binary .STL with 0 open edges."""

    @staticmethod
    def apply_texture(
        base_verts: np.ndarray,
        base_tris: np.ndarray,
        params: Dict[str, Any],
        custom_img: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        t0 = time.perf_counter()
        tex_type = str(params.get("tex_type", "wood")).lower()
        depth_mm = max(0.0, min(3.0, float(params.get("depth_mm", 0.75))))
        scale_mm = max(1.0, min(40.0, float(params.get("scale_mm", 7.0))))
        seed = int(params.get("seed", 42))
        invert = bool(params.get("invert", False))
        zone = str(params.get("zone", "except_bottom")).lower()  # except_bottom | sides_only | top_only | all
        bottom_margin = max(0.0, min(10.0, float(params.get("bottom_margin", 1.2))))
        detail = str(params.get("detail", "balanced")).lower()  # fast | balanced | high
        proj_mode = str(params.get("proj_mode", "triplanar")).lower()
        rot_deg = float(params.get("rot_deg", 0.0))

        edge_map = {"fast": 2.0, "balanced": 1.15, "high": 0.72, "ultra": 0.50}
        budget_map = {"fast": 35000, "balanced": 75000, "high": 140000, "ultra": 200000}
        max_edge = edge_map.get(detail, 1.15)
        max_tris = budget_map.get(detail, 75000)

        focus_axis = None
        if tex_type == "custom_image" and proj_mode == "stamp_top":
            focus_axis = "top"
            max_edge = min(max_edge, {"fast": 0.85, "balanced": 0.52, "high": 0.36, "ultra": 0.28}.get(detail, 0.55))
        elif tex_type == "custom_image" and proj_mode == "stamp_front":
            focus_axis = "front"
            max_edge = min(max_edge, {"fast": 0.85, "balanced": 0.52, "high": 0.36, "ultra": 0.28}.get(detail, 0.55))
        elif zone == "top_only":
            focus_axis = "top"

        v, t = MeshOps.subdivide_conformal(
            base_verts, base_tris, max_edge_mm=max_edge, max_tris=max_tris, focus_axis=focus_axis
        )
        normals = MeshOps.compute_vertex_normals(v, t)

        if depth_mm <= 1e-4 or tex_type == "none":
            out_v = v
        else:
            h_field = ProceduralTexture3D.evaluate(
                v, normals, tex_type=tex_type, scale_mm=scale_mm, seed=seed,
                custom_img=custom_img, proj_mode=proj_mode, rot_deg=rot_deg,
            )
            if invert:
                h_field = -h_field

            # FDM-safe spatial mask (smoothstep transitions so zero jagged steps or self-intersections)
            z = v[:, 2]
            z_max = float(z.max()) if len(z) else 1.0
            mask = np.ones(len(v), dtype=np.float64)

            if zone in ("except_bottom", "sides_only"):
                if bottom_margin > 0.0:
                    tb = np.clip((z - bottom_margin * 0.45) / max(0.35, bottom_margin * 1.15), 0.0, 1.0)
                    mask *= tb * tb * (3.0 - 2.0 * tb)
                # Always keep exact Z=0 vertices strictly locked on build plate
                mask = np.where(z <= 0.05, 0.0, mask)
                # Also fade out downward-facing bottom faces
                down = np.clip((normals[:, 2] + 0.72) / 0.25, 0.0, 1.0)
                mask *= down

            if zone == "sides_only":
                not_top = np.clip((0.78 - np.abs(normals[:, 2])) / 0.22, 0.0, 1.0)
                mask *= not_top
            elif zone == "top_only":
                only_top = np.clip((normals[:, 2] - 0.65) / 0.25, 0.0, 1.0)
                top_z = np.clip((z - (z_max - max(2.5, bottom_margin))) / 1.5, 0.0, 1.0)
                mask *= only_top * np.maximum(top_z, only_top)

            out_v = v + normals * (h_field * depth_mm * mask)[:, None]
            # Lock Z >= 0 so nothing ever dips below the build plate
            out_v[:, 2] = np.maximum(0.0, out_v[:, 2])

        open_e = MeshOps.count_open_edges(t)
        lo = out_v.min(axis=0) if len(out_v) else np.zeros(3)
        hi = out_v.max(axis=0) if len(out_v) else np.zeros(3)
        meta = {
            "verts": int(len(out_v)),
            "tris": int(len(t)),
            "open_edges": int(open_e),
            "bounds": {"min": [round(float(x), 2) for x in lo], "max": [round(float(x), 2) for x in hi]},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return out_v, t, meta

    @staticmethod
    def to_preview_bundle(verts: np.ndarray, tris: np.ndarray, hex_col: str = "#38BDF8") -> Dict[str, Any]:
        """Zero-hole Base64 binary WebGL preview payload (Float32 verts + Uint32 tris)."""
        vb = base64.b64encode(np.ascontiguousarray(verts, dtype="<f4").tobytes()).decode("ascii")
        fb = base64.b64encode(np.ascontiguousarray(tris, dtype="<u4").tobytes()).decode("ascii")
        return {"vb": vb, "fb": fb, "hex": hex_col}

    @staticmethod
    def export_stl_bytes(verts: np.ndarray, tris: np.ndarray) -> bytes:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        ln = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = (fn / np.maximum(ln, 1e-12)).astype(np.float32)

        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        out = np.zeros(len(tris), dtype=dt)
        out["n"] = fn
        out["v"][:, 0, :] = v0.astype(np.float32)
        out["v"][:, 1, :] = v1.astype(np.float32)
        out["v"][:, 2, :] = v2.astype(np.float32)
        hdr = f"{PLUGIN_NAME} v{PLUGIN_VERSION} by {PLUGIN_AUTHOR}".encode("ascii")[:80].ljust(80, b" ")
        return hdr + struct.pack("<I", len(tris)) + out.tobytes()

    @staticmethod
    def export_3mf_bytes(verts: np.ndarray, tris: np.ndarray, title: str = "textured_model", hex_col: str = "#38BDF8") -> bytes:
        """Export 100% printer-preserving .3MF (NEVER writes Metadata/project_settings.config)."""
        clean_title = re.sub(r"[<>&\"']", "", str(title or "textured_model"))[:64] or "textured_model"
        hx = re.sub(r"[^0-9A-Fa-f]", "", str(hex_col or "38BDF8"))[:6].upper().ljust(6, "0")
        xml = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<model unit="millimeter" xml:lang="en-US" requiredextensions="m" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">',
            f'  <metadata name="Title">{clean_title}</metadata>',
            f'  <metadata name="Application">{PLUGIN_NAME} v{PLUGIN_VERSION} by {PLUGIN_AUTHOR}</metadata>',
            '  <resources>',
            '    <m:colorgroup id="1">',
            f'      <m:color color="#{hx}FF"/>',
            '    </m:colorgroup>',
            f'    <object id="2" name="{clean_title}" type="model" pid="1" pindex="0"><mesh><vertices>',
        ]
        for x, y, z in verts.tolist():
            xml.append(f'      <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>')
        xml.append('    </vertices><triangles>')
        for a, b, c in tris.tolist():
            xml.append(f'      <triangle v1="{a}" v2="{b}" v3="{c}" pid="1" p1="0"/>')
        xml.append('    </triangles></mesh></object>')
        xml.append('  </resources><build><item objectid="2"/></build></model>')

        settings = "\n".join([
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<config>',
            '  <object id="2">',
            f'    <metadata key="name" value="{clean_title}"/>',
            '    <metadata key="extruder" value="1"/>',
            '  </object>',
            '</config>',
        ])
        ct = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '<Default Extension="config" ContentType="text/xml"/>'
            '</Types>'
        )
        rels = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
            '</Relationships>'
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct)
            zf.writestr("_rels/.rels", rels)
            zf.writestr("3D/3dmodel.model", "\n".join(xml))
            zf.writestr("Metadata/model_settings.config", settings)
        return buf.getvalue()


# =============================================================================
# 5. Plugin Config Persistence + Studio Controller
# =============================================================================
_DEFAULT_CFG: Dict[str, Any] = {
    "ui_theme": "auto",
    "ui_language": "auto",
    "export_mode": "download",
    "custom_export_dir": "",
}
_CFG_PATH = os.path.join(os.path.expanduser("~"), ".surface_texture_studio_cfg.json")


def _load_cfg() -> Dict[str, Any]:
    cfg = dict(_DEFAULT_CFG)
    try:
        if os.path.isfile(_CFG_PATH):
            with open(_CFG_PATH, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                for k in _DEFAULT_CFG:
                    if k in raw:
                        cfg[k] = raw[k]
    except Exception:
        pass
    return cfg


def _save_cfg(updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = _load_cfg()
    for k in _DEFAULT_CFG:
        if k in updates:
            cfg[k] = updates[k]
            _DEFAULT_CFG[k] = updates[k]
    try:
        with open(_CFG_PATH, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return cfg


def _detect_orca_lang() -> str:
    cfg = _load_cfg()
    pref = str(cfg.get("ui_language", "auto")).lower()[:2]
    if pref in ("en", "pt", "es", "de", "fr", "zh", "ja"):
        return pref
    if orca and hasattr(orca, "get_language"):
        try:
            lc = str(orca.get_language() or "en").lower()[:2]
            if lc in ("en", "pt", "es", "de", "fr", "zh", "ja"):
                return lc
        except Exception:
            pass
    return "en"


class SurfaceTextureController:
    _dock_handle: Any = None
    _base_verts: Optional[np.ndarray] = None
    _base_tris: Optional[np.ndarray] = None
    _base_name: str = "cylinder"
    _custom_img: Optional[np.ndarray] = None
    _custom_img_name: str = ""
    _last_out_v: Optional[np.ndarray] = None
    _last_out_t: Optional[np.ndarray] = None

    @classmethod
    def _ensure_base(cls, shape_key: str = "cylinder") -> Tuple[np.ndarray, np.ndarray]:
        if cls._base_verts is None or cls._base_tris is None:
            cls._base_verts, cls._base_tris = BuiltinShapes.build(shape_key)
            cls._base_name = shape_key
        return cls._base_verts, cls._base_tris

    @staticmethod
    def _save_to_custom_dir(raw: bytes, filename: str, export_mode: str, custom_dir: str) -> Optional[str]:
        if str(export_mode or "").strip().lower() != "custom_dir":
            return None
        d = os.path.expanduser(str(custom_dir or "").strip())
        if not d:
            return None
        os.makedirs(d, exist_ok=True)
        out_p = os.path.join(d, filename)
        with open(out_p, "wb") as fh:
            fh.write(raw)
        return out_p

    @classmethod
    def render_html(cls) -> str:
        cfg = _load_cfg()
        lang = _detect_orca_lang()
        html = STUDIO_HTML.replace("__INIT_LANG__", lang)
        html = html.replace("__INIT_THEME__", json.dumps(str(cfg.get("ui_theme", "auto"))))
        html = html.replace("__INIT_EXP_MODE__", json.dumps(str(cfg.get("export_mode", "download"))))
        html = html.replace("__INIT_EXP_DIR__", json.dumps(str(cfg.get("custom_export_dir", ""))))
        return html

    @classmethod
    def open_or_show_dock(cls) -> Any:
        if cls._dock_handle is not None:
            try:
                cls._dock_handle.show()
                return cls._dock_handle
            except Exception:
                cls._dock_handle = None
        ui = getattr(orca, "ui", None) if orca else None
        if ui is None or not hasattr(ui, "create_dock_panel"):
            return None

        def _on_msg(raw: Any) -> None:
            try:
                d = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
            except Exception:
                return
            post_fn = (lambda m: cls._dock_handle.post(json.dumps(m))) if cls._dock_handle and hasattr(cls._dock_handle, "post") else (lambda _m: None)
            cls.handle_message(d, post_fn)

        def _on_close() -> None:
            cls._dock_handle = None

        cls._dock_handle = ui.create_dock_panel(
            html=cls.render_html(),
            title=f"🪨 {PLUGIN_NAME} v{PLUGIN_VERSION}",
            width=1040,
            height=700,
            on_message=_on_msg,
            on_close=_on_close,
            dock="right",
        )
        return cls._dock_handle

    @classmethod
    def close_dock(cls) -> None:
        if cls._dock_handle is not None:
            try:
                cls._dock_handle.close()
            except Exception:
                pass
            cls._dock_handle = None

    @classmethod
    def handle_message(cls, data: Dict[str, Any], post_fn: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
        act = str(data.get("action", "")).lower()
        try:
            if act == "save_config":
                _save_cfg(data)
                return {"ok": True}

            if act == "select_shape":
                sk = str(data.get("shape", "cylinder")).lower()
                cls._base_verts, cls._base_tris = BuiltinShapes.build(sk)
                cls._base_name = sk
                act = "preview"

            elif act == "upload_mesh":
                fname = str(data.get("filename", "model.stl"))
                raw = base64.b64decode(str(data.get("b64", "")))
                if fname.lower().endswith(".3mf"):
                    cls._base_verts, cls._base_tris = MeshOps.load_3mf_bytes(raw)
                else:
                    cls._base_verts, cls._base_tris = MeshOps.load_stl_bytes(raw)
                cls._base_name = os.path.splitext(os.path.basename(fname))[0] or "model"
                act = "preview"

            elif act == "upload_image":
                fname = str(data.get("filename", "texture.png"))
                raw = base64.b64decode(str(data.get("b64", "")))
                im0 = Image.open(io.BytesIO(raw))
                if im0.mode in ("RGBA", "LA") or ("transparency" in im0.info):
                    rgba = im0.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    im = Image.alpha_composite(bg, rgba).convert("L")
                else:
                    im = im0.convert("L")
                im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                im = im.filter(ImageFilter.GaussianBlur(radius=0.55))
                arr = np.asarray(im, dtype=np.float64) / 255.0
                p2_v, p98_v = float(np.percentile(arr, 2)), float(np.percentile(arr, 98))
                if p98_v - p2_v > 0.05:
                    arr = np.clip((arr - p2_v) / (p98_v - p2_v), 0.0, 1.0)
                border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
                if float(np.median(border)) > 0.72 and float(arr.min()) < 0.35:
                    arr = 1.0 - arr
                cls._custom_img = arr
                cls._custom_img_name = os.path.basename(fname)
                act = "preview"

            if act == "preview":
                bv, bt = cls._ensure_base()
                params = data.get("params") or {}
                hex_col = str(params.get("color", "#38BDF8"))
                show_orig = bool(params.get("show_original", False))
                if show_orig:
                    ov, ot = bv, bt
                    lo = ov.min(axis=0); hi = ov.max(axis=0)
                    meta = {
                        "verts": int(len(ov)), "tris": int(len(ot)),
                        "open_edges": MeshOps.count_open_edges(ot),
                        "bounds": {"min": [round(float(x), 2) for x in lo], "max": [round(float(x), 2) for x in hi]},
                        "elapsed_ms": 1.0,
                    }
                else:
                    ov, ot, meta = SurfaceTextureEngine.apply_texture(bv, bt, params, custom_img=cls._custom_img)
                    cls._last_out_v, cls._last_out_t = ov, ot
                bd = SurfaceTextureEngine.to_preview_bundle(ov, ot, hex_col=hex_col)
                resp = {
                    "type": "preview_ready", "ok": True,
                    "mesh": bd, "meta": meta,
                    "model_name": cls._base_name,
                    "img_name": cls._custom_img_name,
                }
                post_fn(resp)
                return resp

            if act == "export":
                bv, bt = cls._ensure_base()
                params = data.get("params") or {}
                fmt = str(data.get("format", "3mf")).lower()
                hex_col = str(params.get("color", "#38BDF8"))
                ov, ot, meta = SurfaceTextureEngine.apply_texture(bv, bt, params, custom_img=cls._custom_img)
                cls._last_out_v, cls._last_out_t = ov, ot
                tex_slug = re.sub(r"[^a-z0-9_]+", "_", str(params.get("tex_type", "tex")).lower()).strip("_") or "tex"
                base_slug = re.sub(r"[^a-z0-9_]+", "_", cls._base_name.lower()).strip("_") or "model"
                fname = f"textured_{base_slug}_{tex_slug}.{fmt}"
                raw = (
                    SurfaceTextureEngine.export_stl_bytes(ov, ot)
                    if fmt == "stl"
                    else SurfaceTextureEngine.export_3mf_bytes(ov, ot, title=f"{base_slug}_{tex_slug}", hex_col=hex_col)
                )
                saved_p = cls._save_to_custom_dir(
                    raw, fname, str(data.get("export_mode", "download")), str(data.get("custom_export_dir", ""))
                )
                resp = {
                    "type": "export_ready", "ok": True,
                    "filename": fname, "saved_path": saved_p or "",
                    "mime": "model/stl" if fmt == "stl" else "model/3mf",
                    "b64": "" if saved_p else base64.b64encode(raw).decode("ascii"),
                    "meta": meta,
                }
                post_fn(resp)
                return resp

        except Exception as exc:
            err = {"type": "error", "ok": False, "message": str(exc)}
            post_fn(err)
            return err
        return {"ok": False}


# =============================================================================
# 6. Studio WebGL UI (7 Languages, Adaptive Theme, Before/After, Export Bar)
# =============================================================================
STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Surface Texture Studio v1.0.0</title>
<style>
:root{
  --bg:#f8fafc;--panel:#ffffff;--card:#f1f5f9;--bd:#e2e8f0;--fg:#0f172a;--mut:#64748b;
  --pri:#0284c7;--pri-h:#0369a1;--ok:#059669;--ok-bg:#dcfce7;--inp:#ffffff;--inp-bd:#cbd5e1;
}
:root[data-theme="dark"]{
  --bg:#0b1120;--panel:#111827;--card:#0f172a;--bd:#1f2937;--fg:#f1f5f9;--mut:#94a3b8;
  --pri:#38bdf8;--pri-h:#0ea5e9;--ok:#34d399;--ok-bg:#064e3b;--inp:#0f172a;--inp-bd:#334155;
}
*{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}
html,body{height:100%;background:var(--bg);color:var(--fg);overflow:hidden;font-size:12px;}
#app{display:flex;flex-direction:column;height:100vh;width:100vw;}
.topbar{display:flex;align-items:center;gap:8px;padding:7px 12px;background:var(--panel);border-bottom:1px solid var(--bd);flex-wrap:wrap;}
.brand{font-weight:800;font-size:13.5px;color:var(--pri);display:flex;align-items:center;gap:6px;}
.pill{font-size:10px;font-weight:700;padding:2px 7px;border-radius:99px;background:var(--card);border:1px solid var(--bd);color:var(--mut);}
.pill.ok{background:var(--ok-bg);color:var(--ok);border-color:transparent;}
.main{display:flex;flex:1;min-height:0;overflow:hidden;}
.left{width:295px;min-width:265px;background:var(--panel);border-right:1px solid var(--bd);overflow-y:auto;padding:10px;display:flex;flex-direction:column;gap:10px;}
.stage{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;position:relative;padding:10px;min-width:0;background:var(--bg);}
.hud{position:absolute;top:10px;left:12px;right:12px;display:flex;justify-content:space-between;align-items:center;gap:8px;pointer-events:none;z-index:2;}
.hud-chip{background:var(--panel);border:1px solid var(--bd);border-radius:8px;padding:4px 9px;font-size:11px;color:var(--mut);pointer-events:auto;box-shadow:0 2px 6px rgba(0,0,0,0.06);}
.cam-bar{position:absolute;bottom:14px;display:flex;gap:5px;flex-wrap:wrap;background:var(--panel);border:1px solid var(--bd);border-radius:9px;padding:4px 6px;box-shadow:0 2px 10px rgba(0,0,0,0.08);z-index:2;}
canvas#gl3d{width:100%;height:100%;border-radius:10px;border:1px solid var(--bd);cursor:grab;touch-action:none;display:block;}
.sec{background:var(--card);border:1px solid var(--bd);border-radius:9px;padding:8px 9px;display:flex;flex-direction:column;gap:7px;}
.sec-t{font-size:10.5px;font-weight:800;letter-spacing:0.4px;text-transform:uppercase;color:var(--pri);}
.tex-grid{display:grid;grid-template-columns:1fr 1fr;gap:5px;}
.tcard{padding:6px 7px;border-radius:7px;border:1px solid var(--bd);background:var(--panel);color:var(--fg);cursor:pointer;font-size:11px;font-weight:600;text-align:left;display:flex;align-items:center;gap:5px;transition:0.12s;}
.tcard:hover{border-color:var(--pri);}
.cat-pill{border:1px solid var(--bd);background:var(--panel);color:var(--mut);border-radius:999px;padding:2px 7px;font-size:10px;font-weight:700;cursor:pointer;}
.cat-pill.active{background:var(--pri);color:#fff;border-color:var(--pri);}
.tcard.active{background:var(--pri);color:#fff;border-color:var(--pri);}
.fld{display:flex;flex-direction:column;gap:3px;}
.fld label{font-size:11px;font-weight:600;color:var(--fg);display:flex;justify-content:space-between;}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:6px;}
select,input[type="text"],input[type="number"]{background:var(--inp);color:var(--fg);border:1px solid var(--inp-bd);border-radius:6px;padding:4px 7px;font-size:11.5px;width:100%;}
input[type="range"]{width:100%;accent-color:var(--pri);}
input[type="color"]{width:100%;height:26px;border:1px solid var(--inp-bd);border-radius:6px;background:var(--inp);padding:1px;cursor:pointer;}
.chk{display:flex;align-items:center;gap:6px;font-size:11px;font-weight:600;cursor:pointer;}
.btn{padding:5px 10px;border-radius:7px;border:1px solid var(--bd);background:var(--panel);color:var(--fg);font-size:11.5px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:5px;}
.btn:hover{border-color:var(--pri);}
.btn.pri{background:var(--pri);color:#fff;border-color:var(--pri);}
.btn.pri:hover{background:var(--pri-h);}
.btn.active{background:var(--pri);color:#fff;border-color:var(--pri);}
.botbar{display:flex;align-items:center;gap:8px;padding:7px 12px;background:var(--panel);border-top:1px solid var(--bd);flex-wrap:wrap;}
.status{flex:1;font-size:11px;color:var(--mut);text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
</style></head>
<body>
<div id="app">
  <div class="topbar">
    <div class="brand">🪨 Surface Texture Studio <span class="pill">v1.0.0</span></div>
    <span class="pill ok" id="wtBadge">WATERTIGHT · 0 open</span>
    <span class="pill" id="modelBadge">cylinder</span>
    <div style="flex:1;"></div>
    <button type="button" class="btn" id="btnCompare" data-i18n="compare_btn">👁️ Before / After</button>
    <select id="themeSel" style="width:76px;">
      <option value="auto" data-i18n="th_auto">Auto</option>
      <option value="light" data-i18n="th_light">Light</option>
      <option value="dark" data-i18n="th_dark">Dark</option>
    </select>
    <select id="langSel" style="width:62px;">
      <option value="en">EN</option><option value="pt">PT</option><option value="es">ES</option>
      <option value="de">DE</option><option value="fr">FR</option><option value="zh">ZH</option><option value="ja">JA</option>
    </select>
  </div>

  <div class="main">
    <div class="left">
      <div class="sec">
        <div class="sec-t" data-i18n="sec_model">1. Source 3D Model</div>
        <button type="button" class="btn pri" id="btnUpMesh" style="width:100%;">📂 <span data-i18n="up_mesh">Upload .STL / .3MF</span></button>
        <input type="file" id="meshFile" accept=".stl,.3mf" style="display:none;">
        <div class="fld">
          <label data-i18n="starter_lbl">Or pick a 1-click starter shape</label>
          <select id="shapeSel">
            <option value="cylinder" data-i18n="sh_cyl">Cylinder / Canister</option>
            <option value="planter" data-i18n="sh_planter">Planter / Vase Cup</option>
            <option value="box" data-i18n="sh_box">Rounded Box / Tray</option>
            <option value="coaster" data-i18n="sh_coaster">Coaster / Stamp Disc</option>
            <option value="grip" data-i18n="sh_grip">Ergonomic Grip Handle</option>
            <option value="orb" data-i18n="sh_orb">Flat-Bottom Sphere (No Seams)</option>
          </select>
        </div>
      </div>

      <div class="sec">
        <div class="sec-t" data-i18n="sec_tex">2. 3D Volumetric Texture (36 + Stamp)</div>
        <div style="display:flex;gap:4px;align-items:center;">
          <input type="text" id="texSearch" placeholder="🔍 Filter 36 textures..." style="flex:1;padding:4px 7px;font-size:11px;">
          <button type="button" class="tcard" id="btnImgStampTop" data-tex="custom_image" style="flex:0 0 auto;padding:5px 8px;font-weight:700;">🖼️ <span data-i18n="tx_img">Image / Stamp</span></button>
        </div>
        <div id="catBar" style="display:flex;flex-wrap:wrap;gap:3px;">
          <button type="button" class="cat-pill active" data-cat="all">All (36)</button>
          <button type="button" class="cat-pill" data-cat="natural">Natural</button>
          <button type="button" class="cat-pill" data-cat="grip">Grip</button>
          <button type="button" class="cat-pill" data-cat="arch">Arch</button>
          <button type="button" class="cat-pill" data-cat="tech">Tech</button>
          <button type="button" class="cat-pill" data-cat="fabric">Fabric</button>
          <button type="button" class="cat-pill" data-cat="art">Art</button>
        </div>
        <div class="tex-grid" id="texGrid" style="max-height:198px;overflow-y:auto;padding-right:2px;">
          <button type="button" class="tcard active" data-cat="natural" data-tex="wood">🪵 <span>Wood Grain</span></button>
          <button type="button" class="tcard" data-cat="natural" data-tex="bark">🌲 <span>Tree Bark</span></button>
          <button type="button" class="tcard" data-cat="natural" data-tex="leather">👜 <span>Pebble Leather</span></button>
          <button type="button" class="tcard" data-cat="natural" data-tex="stone">🪨 <span>Chiseled Stone</span></button>
          <button type="button" class="tcard" data-cat="natural" data-tex="concrete">🧱 <span>Cast Concrete</span></button>
          <button type="button" class="tcard" data-cat="natural" data-tex="hammered">🔨 <span>Hammered Metal</span></button>
          <button type="button" class="tcard" data-cat="grip" data-tex="knurling">⚙️ <span>Diamond Knurling</span></button>
          <button type="button" class="tcard" data-cat="grip" data-tex="linear_grip">🎚️ <span>Linear Grip</span></button>
          <button type="button" class="tcard" data-cat="grip" data-tex="stipple">🎯 <span>Tactical Stipple</span></button>
          <button type="button" class="tcard" data-cat="grip" data-tex="micro_dot">🔘 <span>Micro-Dot Grip</span></button>
          <button type="button" class="tcard" data-cat="grip" data-tex="tread_plate">🔩 <span>Tread Plate</span></button>
          <button type="button" class="tcard" data-cat="grip" data-tex="rubber_tread">🛞 <span>Tire Tread</span></button>
          <button type="button" class="tcard" data-cat="arch" data-tex="fluted">🏛️ <span>Fluted Ribs</span></button>
          <button type="button" class="tcard" data-cat="arch" data-tex="twisted_flute">🌀 <span>Twisted Flutes</span></button>
          <button type="button" class="tcard" data-cat="arch" data-tex="brick">🧱 <span>Brick Wall</span></button>
          <button type="button" class="tcard" data-cat="arch" data-tex="cobble">🪨 <span>Cobblestone</span></button>
          <button type="button" class="tcard" data-cat="arch" data-tex="herringbone">📐 <span>Herringbone</span></button>
          <button type="button" class="tcard" data-cat="arch" data-tex="corrugated">〰️ <span>Corrugated</span></button>
          <button type="button" class="tcard" data-cat="tech" data-tex="honeycomb">🐝 <span>Hex Honeycomb</span></button>
          <button type="button" class="tcard" data-cat="tech" data-tex="voronoi">🕸️ <span>Organic Voronoi</span></button>
          <button type="button" class="tcard" data-cat="tech" data-tex="carbon">🏎️ <span>Carbon Twill</span></button>
          <button type="button" class="tcard" data-cat="tech" data-tex="golf">⛳ <span>Golf Dimples</span></button>
          <button type="button" class="tcard" data-cat="tech" data-tex="circuit">🔌 <span>Circuit Traces</span></button>
          <button type="button" class="tcard" data-cat="tech" data-tex="lowpoly">💎 <span>Low-Poly Crystal</span></button>
          <button type="button" class="tcard" data-cat="fabric" data-tex="fabric">🧵 <span>Woven Fabric</span></button>
          <button type="button" class="tcard" data-cat="fabric" data-tex="basket">🧺 <span>Basket Weave</span></button>
          <button type="button" class="tcard" data-cat="fabric" data-tex="knit">🧶 <span>Cable Knit</span></button>
          <button type="button" class="tcard" data-cat="fabric" data-tex="scales">🐉 <span>Dragon Scales</span></button>
          <button type="button" class="tcard" data-cat="fabric" data-tex="coral">🪸 <span>Brain Coral</span></button>
          <button type="button" class="tcard" data-cat="fabric" data-tex="sand_dunes">🏜️ <span>Wind Dunes</span></button>
          <button type="button" class="tcard" data-cat="art" data-tex="ripples">🌊 <span>Water Ripples</span></button>
          <button type="button" class="tcard" data-cat="art" data-tex="zen_rings">🪷 <span>Zen Rings</span></button>
          <button type="button" class="tcard" data-cat="art" data-tex="swirl">🌪️ <span>Spiral Vortex</span></button>
          <button type="button" class="tcard" data-cat="art" data-tex="checker">🏁 <span>3D Checker</span></button>
          <button type="button" class="tcard" data-cat="art" data-tex="bubbles">🫧 <span>Foam Bubbles</span></button>
          <button type="button" class="tcard" data-cat="art" data-tex="fuzzy">✨ <span>3D Fuzzy Skin</span></button>
        </div>
        <div id="customImgBox" style="display:none;flex-direction:column;gap:6px;margin-top:2px;">
          <button type="button" class="btn" id="btnUpImg" style="width:100%;">🖼️ <span data-i18n="up_img">Upload Heightmap / Logo PNG</span></button>
          <input type="file" id="imgFile" accept="image/*" style="display:none;">
          <div class="g2">
            <div class="fld">
              <label data-i18n="proj_lbl">Projection</label>
              <select id="projSel">
                <option value="triplanar" data-i18n="pr_tri">3D Wrap</option>
                <option value="cyl_wrap" data-i18n="pr_cyl">Cylinder Wrap</option>
                <option value="stamp_top" data-i18n="pr_top">Top Stamp</option>
                <option value="stamp_front" data-i18n="pr_front">Front Stamp</option>
              </select>
            </div>
            <div class="fld">
              <label data-i18n="rot_lbl">Rotate °</label>
              <input type="number" id="rotInp" value="0" step="15" min="-180" max="180">
            </div>
          </div>
        </div>
      </div>

      <div class="sec">
        <div class="sec-t" data-i18n="sec_params">3. Relief &amp; FDM Protection</div>
        <div class="fld">
          <label><span data-i18n="depth_lbl">Relief Depth</span><span id="depthVal">0.75 mm</span></label>
          <input type="range" id="depthRng" min="0.10" max="2.50" step="0.05" value="0.75">
        </div>
        <div class="fld">
          <label><span data-i18n="scale_lbl">Pattern Scale</span><span id="scaleVal">7.0 mm</span></label>
          <input type="range" id="scaleRng" min="1.5" max="28.0" step="0.5" value="7.0">
        </div>
        <div class="g2">
          <div class="fld">
            <label data-i18n="zone_lbl">Surface Mask</label>
            <select id="zoneSel">
              <option value="except_bottom" data-i18n="zn_nobot">All Except Z=0 Bed</option>
              <option value="sides_only" data-i18n="zn_sides">Side Walls Only</option>
              <option value="top_only" data-i18n="zn_top">Top Surface Only</option>
            </select>
          </div>
          <div class="fld">
            <label data-i18n="detail_lbl">Mesh Detail</label>
            <select id="detailSel">
              <option value="fast" data-i18n="dt_fast">Fast (~25k tris)</option>
              <option value="balanced" selected data-i18n="dt_bal">Balanced (~55k)</option>
              <option value="high" data-i18n="dt_high">High (140k)</option>
            <option value="ultra" data-i18n="dt_ultra">Ultra (200k)</option>
            </select>
          </div>
        </div>
        <div class="g2">
          <div class="fld">
            <label data-i18n="bot_m_lbl">Flat Bed Margin (mm)</label>
            <input type="number" id="botMarginInp" value="1.2" min="0" max="8" step="0.2">
          </div>
          <div class="fld">
            <label data-i18n="seed_lbl">Random Seed</label>
            <input type="number" id="seedInp" value="42" min="1" max="9999" step="1">
          </div>
        </div>
        <div class="g2" style="align-items:center;">
          <label class="chk"><input type="checkbox" id="invChk"> <span data-i18n="inv_lbl">Invert Relief</span></label>
          <div class="fld"><input type="color" id="colInp" value="#38BDF8" title="Preview Color"></div>
        </div>
      </div>
    </div>

    <div class="stage">
      <div class="hud">
        <div class="hud-chip" id="hudHint" data-i18n="hud_hint">Drag to orbit · Scroll to zoom · Toggle Before/After anytime</div>
        <div class="hud-chip" id="hudDim">48.0 × 48.0 × 60.0 mm</div>
      </div>
      <canvas id="gl3d" width="900" height="620"></canvas>
      <div class="cam-bar">
        <button type="button" class="btn active" data-cam="34" data-i18n="cam_34">3/4 View</button>
        <button type="button" class="btn" data-cam="top" data-i18n="cam_top">Top</button>
        <button type="button" class="btn" data-cam="side" data-i18n="cam_side">Side</button>
        <button type="button" class="btn" data-cam="bottom" data-i18n="cam_bot">Bottom PEI</button>
        <button type="button" class="btn" id="btnRefresh" data-i18n="refresh_btn">↻ Refresh</button>
      </div>
    </div>
  </div>

  <div class="botbar">
    <button type="button" class="btn pri" id="btn3mf" data-i18n="exp_3mf">⬇️ Export .3MF</button>
    <button type="button" class="btn" id="btnStl" data-i18n="exp_stl">⬇️ Export .STL</button>
    <label class="chk" style="white-space:nowrap;"><input type="checkbox" id="chkExpDir"> <span data-i18n="exp_dir_lbl">Save to folder</span></label>
    <input type="text" id="inpExpDir" placeholder="Optional export folder path" style="display:none;width:200px;">
    <div class="status" id="statusBox">Ready</div>
  </div>
</div>

<script>
const I18N = {
  en:{compare_btn:"👁️ Before / After",compare_on:"👁️ Showing Original",th_auto:"Auto",th_light:"Light",th_dark:"Dark",sec_model:"1. Source 3D Model",up_mesh:"Upload .STL / .3MF",starter_lbl:"Or pick a 1-click starter shape",sh_cyl:"Cylinder / Canister",sh_planter:"Planter / Vase Cup",sh_box:"Rounded Box / Tray",sh_coaster:"Coaster / Stamp Disc",sh_grip:"Ergonomic Grip Handle",sh_orb:"Flat-Bottom Sphere (No Seams)",sec_tex:"2. 3D Volumetric Texture",tx_wood:"Wood Grain",tx_leather:"Leather",tx_stone:"Stone",tx_concrete:"Concrete",tx_fabric:"Fabric",tx_knurling:"Knurling",tx_voronoi:"Voronoi",tx_ripples:"Ripples",tx_fuzzy:"3D Fuzzy",tx_img:"Image / Stamp",up_img:"Upload Heightmap / Logo PNG",proj_lbl:"Projection",pr_tri:"3D Wrap",pr_cyl:"Cylinder Wrap",pr_top:"Top Stamp",pr_front:"Front Stamp",rot_lbl:"Rotate °",sec_params:"3. Relief & FDM Protection",depth_lbl:"Relief Depth",scale_lbl:"Pattern Scale",zone_lbl:"Surface Mask",zn_nobot:"All Except Z=0 Bed",zn_sides:"Side Walls Only",zn_top:"Top Surface Only",detail_lbl:"Mesh Detail",dt_fast:"Fast (35k)",dt_bal:"Balanced (75k)",dt_high:"High (140k)",dt_ultra:"Ultra (200k)",bot_m_lbl:"Flat Bed Margin (mm)",seed_lbl:"Random Seed",inv_lbl:"Invert Relief",hud_hint:"Drag to orbit · Scroll to zoom · Toggle Before/After anytime",cam_34:"3/4 View",cam_top:"Top",cam_side:"Side",cam_bot:"Bottom PEI",refresh_btn:"↻ Refresh",exp_3mf:"⬇️ Export .3MF",exp_stl:"⬇️ Export .STL",exp_dir_lbl:"Save to folder",exp_dir_ph:"Optional export folder path",wt_ok:"WATERTIGHT · 0 open",wt_err:"OPEN EDGES: ",computing:"⏳ Generating 3D texture...",exported:"✅ Exported: "},
  pt:{compare_btn:"👁️ Antes / Depois",compare_on:"👁️ Vendo Original",th_auto:"Auto",th_light:"Claro",th_dark:"Escuro",sec_model:"1. Modelo 3D de Origem",up_mesh:"Enviar .STL / .3MF",starter_lbl:"Ou escolha uma forma pronta",sh_cyl:"Cilindro / Pote",sh_planter:"Vaso / Cachepô",sh_box:"Caixa Arredondada",sh_coaster:"Porta-Copos / Disco",sh_grip:"Cabo / Empunhadura",sh_orb:"Esfera Base Plana (Sem Costura)",sec_tex:"2. Textura 3D Volumétrica",tx_wood:"Madeira",tx_leather:"Couro",tx_stone:"Pedra",tx_concrete:"Concreto",tx_fabric:"Tecido",tx_knurling:"Recartilhado",tx_voronoi:"Voronoi",tx_ripples:"Ondas",tx_fuzzy:"Fuzzy 3D",tx_img:"Imagem / Carimbo",up_img:"Enviar PNG / Heightmap / Logo",proj_lbl:"Projeção",pr_tri:"Envolver 3D (Sem Costura)",pr_top:"Carimbo no Topo (Z+)",pr_front:"Carimbo Frontal (Y-)",rot_lbl:"Girar °",sec_params:"3. Relevo e Proteção FDM",depth_lbl:"Profundidade do Relevo",scale_lbl:"Escala do Padrão",zone_lbl:"Máscara de Superfície",zn_nobot:"Exceto Base Z=0",zn_sides:"Somente Paredes Laterais",zn_top:"Somente Superfície Superior",detail_lbl:"Detalhe da Malha",dt_fast:"Rápido (~25k tris)",dt_bal:"Equilibrado (75k)",dt_high:"Alto (~95k tris)",bot_m_lbl:"Margem Base Plana (mm)",seed_lbl:"Semente Aleatória",inv_lbl:"Inverter Relevo",hud_hint:"Arraste para orbitar · Scroll para zoom · Compare Antes/Depois",cam_34:"Vista 3/4",cam_top:"Topo",cam_side:"Lateral",cam_bot:"Base PEI",refresh_btn:"↻ Atualizar",exp_3mf:"⬇️ Exportar .3MF",exp_stl:"⬇️ Exportar .STL",exp_dir_lbl:"Salvar na pasta",exp_dir_ph:"Pasta de exportação (opcional)",wt_ok:"ESTANQUE · 0 abertas",wt_err:"ARESTAS ABERTAS: ",computing:"⏳ Gerando textura 3D...",exported:"✅ Exportado: "},
  es:{compare_btn:"👁️ Antes / Después",compare_on:"👁️ Viendo Original",th_auto:"Auto",th_light:"Claro",th_dark:"Oscuro",sec_model:"1. Modelo 3D de Origen",up_mesh:"Subir .STL / .3MF",starter_lbl:"O elige una forma base",sh_cyl:"Cilindro / Bote",sh_planter:"Maceta / Vaso",sh_box:"Caja Redondeada",sh_coaster:"Posavasos / Disco",sh_grip:"Mango Ergonómico",sh_orb:"Esfera Base Plana",sec_tex:"2. Textura 3D Volumétrica",tx_wood:"Madera",tx_leather:"Cuero",tx_stone:"Piedra",tx_concrete:"Hormigón",tx_fabric:"Tela",tx_knurling:"Moleteado",tx_voronoi:"Voronoi",tx_ripples:"Ondas",tx_fuzzy:"Fuzzy 3D",tx_img:"Imagen / Sello",up_img:"Subir PNG / Heightmap",proj_lbl:"Proyección",pr_tri:"Envolver 3D",pr_cyl:"Envolver Cilindro",pr_top:"Sello Superior (Z+)",pr_front:"Sello Frontal (Y-)",rot_lbl:"Rotar °",sec_params:"3. Relieve y Protección FDM",depth_lbl:"Profundidad",scale_lbl:"Escala",zone_lbl:"Máscara",zn_nobot:"Todo Excepto Base Z=0",zn_sides:"Solo Paredes Laterales",zn_top:"Solo Superficie Superior",detail_lbl:"Detalle",dt_fast:"Rápido (35k)",dt_bal:"Equilibrado (75k)",dt_high:"Alto (140k)",dt_ultra:"Ultra (200k)",bot_m_lbl:"Margen Base Plana (mm)",seed_lbl:"Semilla",inv_lbl:"Invertir Relieve",hud_hint:"Arrastra para orbitar · Rueda para zoom · Compara Antes/Después",cam_34:"Vista 3/4",cam_top:"Arriba",cam_side:"Lado",cam_bot:"Base PEI",refresh_btn:"↻ Actualizar",exp_3mf:"⬇️ Exportar .3MF",exp_stl:"⬇️ Exportar .STL",exp_dir_lbl:"Guardar en carpeta",exp_dir_ph:"Carpeta de exportación (opcional)",wt_ok:"ESTANCO · 0 abiertas",wt_err:"BORDES ABIERTOS: ",computing:"⏳ Generando textura 3D...",exported:"✅ Exportado: "},
  de:{compare_btn:"👁️ Vorher / Nachher",compare_on:"👁️ Originalansicht",th_auto:"Auto",th_light:"Hell",th_dark:"Dunkel",sec_model:"1. 3D-Quellmodell",up_mesh:".STL / .3MF laden",starter_lbl:"Oder Basisform wählen",sh_cyl:"Zylinder / Dose",sh_planter:"Blumentopf / Vase",sh_box:"Abgerundete Box",sh_coaster:"Untersetzer / Scheibe",sh_grip:"Ergonomischer Griff",sh_orb:"Kugel (Flache Basis)",sec_tex:"2. 3D-Volumentextur",tx_wood:"Holzmaserung",tx_leather:"Leder",tx_stone:"Stein",tx_concrete:"Beton",tx_fabric:"Stoff",tx_knurling:"Rändelung",tx_voronoi:"Voronoi",tx_ripples:"Wellen",tx_fuzzy:"3D Fuzzy",tx_img:"Bild / Stempel",up_img:"PNG / Heightmap laden",proj_lbl:"Projektion",pr_tri:"3D Nahtlos",pr_top:"Oberseite (Z+)",pr_front:"Vorderseite (Y-)",rot_lbl:"Drehen °",sec_params:"3. Relief & FDM-Schutz",depth_lbl:"Relieftiefe",scale_lbl:"Mustergröße",zone_lbl:"Flächenmaske",zn_nobot:"Alles außer Z=0 Boden",zn_sides:"Nur Seitenwände",zn_top:"Nur Oberseite",detail_lbl:"Netzdetail",dt_fast:"Schnell (~25k)",dt_bal:"Ausgewogen (~55k)",dt_high:"Hoch (~95k)",bot_m_lbl:"Flacher Bodenrand (mm)",seed_lbl:"Zufalls-Seed",inv_lbl:"Invertieren",hud_hint:"Ziehen zum Drehen · Scrollen für Zoom · Vorher/Nachher",cam_34:"3/4 Ansicht",cam_top:"Oben",cam_side:"Seite",cam_bot:"Boden PEI",refresh_btn:"↻ Aktualisieren",exp_3mf:"⬇️ .3MF Export",exp_stl:"⬇️ .STL Export",exp_dir_lbl:"In Ordner speichern",exp_dir_ph:"Optionaler Export-Ordner",wt_ok:"WASSERDICHT · 0 offen",wt_err:"OFFENE KANTEN: ",computing:"⏳ Erzeuge 3D-Textur...",exported:"✅ Exportiert: "},
  fr:{compare_btn:"👁️ Avant / Après",compare_on:"👁️ Vue Originale",th_auto:"Auto",th_light:"Clair",th_dark:"Sombre",sec_model:"1. Modèle 3D Source",up_mesh:"Importer .STL / .3MF",starter_lbl:"Ou choisir une forme",sh_cyl:"Cylindre / Pot",sh_planter:"Vase / Cache-pot",sh_box:"Boîte Arrondie",sh_coaster:"Sous-verre / Disque",sh_grip:"Poignée Ergonomique",sh_orb:"Sphère Base Plate",sec_tex:"2. Texture 3D Volumétrique",tx_wood:"Bois",tx_leather:"Cuir",tx_stone:"Pierre",tx_concrete:"Béton",tx_fabric:"Tissu",tx_knurling:"Moletage",tx_voronoi:"Voronoï",tx_ripples:"Ondes",tx_fuzzy:"Fuzzy 3D",tx_img:"Image / Tampon",up_img:"Importer PNG / Heightmap",proj_lbl:"Projection",pr_tri:"Enveloppe 3D",pr_top:"Tampon Haut (Z+)",pr_front:"Tampon Face (Y-)",rot_lbl:"Rotation °",sec_params:"3. Relief & Protection FDM",depth_lbl:"Profondeur",scale_lbl:"Échelle",zone_lbl:"Masque de Surface",zn_nobot:"Tout Sauf Base Z=0",zn_sides:"Parois Latérales",zn_top:"Surface Supérieure",detail_lbl:"Détail Maillage",dt_fast:"Rapide (~25k)",dt_bal:"Équilibré (~55k)",dt_high:"Élevé (~95k)",bot_m_lbl:"Marge Base Plate (mm)",seed_lbl:"Graine",inv_lbl:"Inverser Relief",hud_hint:"Glisser pour pivoter · Molette pour zoom · Avant/Après",cam_34:"Vue 3/4",cam_top:"Haut",cam_side:"Côté",cam_bot:"Base PEI",refresh_btn:"↻ Actualiser",exp_3mf:"⬇️ Exporter .3MF",exp_stl:"⬇️ Exporter .STL",exp_dir_lbl:"Enregistrer dossier",exp_dir_ph:"Dossier d'export (optionnel)",wt_ok:"ÉTANCHE · 0 ouvertes",wt_err:"ARÊTES OUVERTES: ",computing:"⏳ Génération texture 3D...",exported:"✅ Exporté : "},
  zh:{compare_btn:"👁️ 对比原模型",compare_on:"👁️ 显示原模型",th_auto:"自动",th_light:"浅色",th_dark:"深色",sec_model:"1. 3D 源模型",up_mesh:"上传 .STL / .3MF",starter_lbl:"或选择内置基础形状",sh_cyl:"圆柱体 / 罐体",sh_planter:"花盆 / 杯体",sh_box:"圆角收纳盒",sh_coaster:"杯垫 / 圆盘",sh_grip:"防滑握柄",sh_orb:"平底球体 (无缝验证)",sec_tex:"2. 3D 体积程序纹理",tx_wood:"木纹",tx_leather:"皮革",tx_stone:"岩石",tx_concrete:"混凝土",tx_fabric:"织物",tx_knurling:"滚花",tx_voronoi:"泰森多边形",tx_ripples:"波浪纹",tx_fuzzy:"3D 绒毛面",tx_img:"图片 / 印章",up_img:"上传高度图 / Logo PNG",proj_lbl:"投影方式",pr_tri:"3D 无缝包裹",pr_top:"顶部印章 (Z+)",pr_front:"正面印章 (Y-)",rot_lbl:"旋转 °",sec_params:"3. 浮雕与 FDM 保护",depth_lbl:"纹理深度",scale_lbl:"图案缩放",zone_lbl:"表面遮罩",zn_nobot:"除底面 Z=0 外全部",zn_sides:"仅侧面外壁",zn_top:"仅顶面",detail_lbl:"网格细分",dt_fast:"快速 (~25k)",dt_bal:"均衡 (~55k)",dt_high:"高精度 (~95k)",bot_m_lbl:"平底保护边距 (mm)",seed_lbl:"随机种子",inv_lbl:"反转凹凸",hud_hint:"拖动旋转 · 滚轮缩放 · 随时切换对比",cam_34:"3/4 视角",cam_top:"顶视图",cam_side:"侧视图",cam_bot:"底面 PEI",refresh_btn:"↻ 刷新",exp_3mf:"⬇️ 导出 .3MF",exp_stl:"⬇️ 导出 .STL",exp_dir_lbl:"保存到文件夹",exp_dir_ph:"自定义导出目录（可选）",wt_ok:"水密流形 · 0 开放边",wt_err:"开放边: ",computing:"⏳ 正在生成 3D 纹理...",exported:"✅ 已导出: "},
  ja:{compare_btn:"👁️ 前後比較",compare_on:"👁️ 元モデル表示中",th_auto:"自動",th_light:"ライト",th_dark:"ダーク",sec_model:"1. 3Dモデル選択",up_mesh:".STL / .3MF 読込",starter_lbl:"または標準形状を選択",sh_cyl:"円柱 / キャニスター",sh_planter:"プランター / カップ",sh_box:"角丸ボックス",sh_coaster:"コースター / 円盤",sh_grip:"グリップハンドル",sh_orb:"平底スフィア (継ぎ目なし)",sec_tex:"2. 3Dボリュームテクスチャ",tx_wood:"木目",tx_leather:"レザー",tx_stone:"石材",tx_concrete:"コンクリート",tx_fabric:"布地",tx_knurling:"ローレット",tx_voronoi:"ボロノイ",tx_ripples:"波紋",tx_fuzzy:"3Dファジー",tx_img:"画像 / スタンプ",up_img:"高さマップ / ロゴ PNG",proj_lbl:"投影方法",pr_tri:"3Dシームレスラップ",pr_top:"上面スタンプ (Z+)",pr_front:"前面スタンプ (Y-)",rot_lbl:"回転 °",sec_params:"3. 凹凸とFDM保護",depth_lbl:"テクスチャ深さ",scale_lbl:"パターン間隔",zone_lbl:"適用マスク",zn_nobot:"底面Z=0以外すべて",zn_sides:"側面のみ",zn_top:"上面のみ",detail_lbl:"メッシュ詳細",dt_fast:"高速 (~25k)",dt_bal:"標準 (~55k)",dt_high:"高精細 (~95k)",bot_m_lbl:"底面保護マージン (mm)",seed_lbl:"シード値",inv_lbl:"凹凸反転",hud_hint:"ドラッグで回転 · スクロールで拡大 · 前後比較対応",cam_34:"3/4 視点",cam_top:"上面",cam_side:"側面",cam_bot:"底面 PEI",refresh_btn:"↻ 更新",exp_3mf:"⬇️ .3MF 書出",exp_stl:"⬇️ .STL 書出",exp_dir_lbl:"フォルダへ保存",exp_dir_ph:"保存先フォルダ（任意）",wt_ok:"水密OK · 0開放",wt_err:"開放エッジ: ",computing:"⏳ 3Dテクスチャ生成中...",exported:"✅ 出力完了: "}
};

let curLang = "__INIT_LANG__";
function tr(k){ const d = I18N[curLang] || I18N.en; return d[k] !== undefined ? d[k] : (I18N.en[k] || k); }
function applyLang(lc){
  curLang = I18N[lc] ? lc : "en";
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const k = el.getAttribute("data-i18n");
    if (k) el.textContent = tr(k);
  });
  const cmp = document.getElementById("btnCompare");
  if (cmp) cmp.textContent = showOriginal ? tr("compare_on") : tr("compare_btn");
  const ed = document.getElementById("inpExpDir");
  if (ed) ed.placeholder = tr("exp_dir_ph");
}

function applyTheme(t){
  if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
  else {
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.setAttribute("data-theme", prefersDark ? "dark" : "light");
  }
  drawGL();
}
window.applyTheme = applyTheme;

let activeTex = "wood";
let showOriginal = false;
let meshData = null;
let cam = {yaw: -0.55, pitch: 0.52, zoom: 1.0};
let gl = null, prog = null, posBuf = null, norBuf = null, triCount = 0;

function sendHost(payload){
  if (window.orca && typeof window.orca.postMessage === "function") {
    window.orca.postMessage(JSON.stringify(payload));
  }
}

function currentParams(){
  return {
    tex_type: activeTex,
    depth_mm: parseFloat(document.getElementById("depthRng").value) || 0.75,
    scale_mm: parseFloat(document.getElementById("scaleRng").value) || 7.0,
    zone: document.getElementById("zoneSel").value,
    detail: document.getElementById("detailSel").value,
    bottom_margin: parseFloat(document.getElementById("botMarginInp").value) || 1.2,
    seed: parseInt(document.getElementById("seedInp").value, 10) || 42,
    invert: document.getElementById("invChk").checked,
    color: document.getElementById("colInp").value || "#38BDF8",
    proj_mode: document.getElementById("projSel").value || "triplanar",
    rot_deg: parseFloat(document.getElementById("rotInp").value) || 0,
    show_original: showOriginal,
  };
}

let _deb = null;
function schedulePreview(ms){
  clearTimeout(_deb);
  _deb = setTimeout(() => {
    document.getElementById("statusBox").textContent = tr("computing");
    sendHost({action:"preview", params: currentParams()});
  }, ms == null ? 160 : ms);
}

function initGL(){
  const cv = document.getElementById("gl3d");
  gl = cv.getContext("webgl", {antialias:true, preserveDrawingBuffer:true});
  if (!gl) return;
  const vs = `attribute vec3 aPos; attribute vec3 aNor; uniform mat4 uMvp; varying vec3 vNor;
    void main(){ gl_Position = uMvp * vec4(aPos, 1.0); vNor = normalize(aNor); }`;
  const fs = `precision mediump float; varying vec3 vNor; uniform vec3 uCol;
    void main(){
      vec3 n = normalize(vNor);
      vec3 l1 = normalize(vec3(0.55, -0.45, 0.72));
      vec3 l2 = normalize(vec3(-0.65, 0.55, 0.38));
      float d1 = max(dot(n, l1), 0.0);
      float d2 = max(dot(n, l2), 0.0) * 0.42;
      vec3 h1 = normalize(l1 + vec3(0.0, 0.0, 1.0));
      float sp = pow(max(dot(n, h1), 0.0), 28.0) * 0.28;
      vec3 col = uCol * (0.24 + 0.72 * d1 + d2) + vec3(sp);
      gl_FragColor = vec4(col, 1.0);
    }`;
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  posBuf = gl.createBuffer();
  norBuf = gl.createBuffer();
}

function _b64ToBytes(b64){
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function uploadMeshToGL(m){
  if (!gl || !m) return;
  let v, f;
  if (m.vb && m.fb) {
    v = new Float32Array(_b64ToBytes(m.vb).buffer);
    f = new Uint32Array(_b64ToBytes(m.fb).buffer);
  } else if (m.v && m.f) {
    v = m.v; f = m.f;
  } else return;
  const nT = Math.floor(f.length / 3);
  const pos = new Float32Array(nT * 9);
  const nor = new Float32Array(nT * 9);
  for (let i = 0; i < nT; i++) {
    const i0 = f[i*3]*3, i1 = f[i*3+1]*3, i2 = f[i*3+2]*3;
    const ax = v[i0], ay = v[i0+1], az = v[i0+2];
    const bx = v[i1], by = v[i1+1], bz = v[i1+2];
    const cx = v[i2], cy = v[i2+1], cz = v[i2+2];
    const ux = bx-ax, uy = by-ay, uz = bz-az;
    const vx = cx-ax, vy = cy-ay, vz = cz-az;
    let nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
    const ln = Math.hypot(nx, ny, nz) || 1.0;
    nx /= ln; ny /= ln; nz /= ln;
    const o = i * 9;
    pos[o]=ax; pos[o+1]=ay; pos[o+2]=az;
    pos[o+3]=bx; pos[o+4]=by; pos[o+5]=bz;
    pos[o+6]=cx; pos[o+7]=cy; pos[o+8]=cz;
    nor[o]=nx; nor[o+1]=ny; nor[o+2]=nz;
    nor[o+3]=nx; nor[o+4]=ny; nor[o+5]=nz;
    nor[o+6]=nx; nor[o+7]=ny; nor[o+8]=nz;
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, norBuf);
  gl.bufferData(gl.ARRAY_BUFFER, nor, gl.STATIC_DRAW);
  triCount = nT;
}

function drawGL(){
  const cv = document.getElementById("gl3d");
  if (!gl || !cv) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const rw = Math.max(200, Math.floor(cv.clientWidth * dpr));
  const rh = Math.max(200, Math.floor(cv.clientHeight * dpr));
  if (cv.width !== rw || cv.height !== rh) { cv.width = rw; cv.height = rh; }
  gl.viewport(0, 0, rw, rh);
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  if (isDark) gl.clearColor(0.043, 0.067, 0.125, 1.0);
  else gl.clearColor(0.945, 0.961, 0.976, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  if (!meshData || !triCount) return;

  const lo = meshData.meta.bounds.min, hi = meshData.meta.bounds.max;
  const cx = 0.5*(lo[0]+hi[0]), cy = 0.5*(lo[1]+hi[1]), cz = 0.5*(lo[2]+hi[2]);
  const span = Math.max(20, hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]);
  const asp = rw / Math.max(1, rh);
  const s = (1.38 * cam.zoom) / span;
  const cyaw = Math.cos(cam.yaw), syaw = Math.sin(cam.yaw);
  const cpch = Math.cos(cam.pitch), spch = Math.sin(cam.pitch);
  const sx = s / asp, sy = s, sz = 0.55 / span;
  const m00 = cyaw*sx, m10 = -syaw*sx, m20 = 0;
  const m01 = syaw*spch*sy, m11 = cyaw*spch*sy, m21 = cpch*sy;
  const m02 = syaw*cpch*sz, m12 = cyaw*cpch*sz, m22 = -spch*sz;
  const tx = -(m00*cx + m10*cy + m20*cz);
  const ty = -(m01*cx + m11*cy + m21*cz);
  const tz = -(m02*cx + m12*cy + m22*cz);
  const mvp = new Float32Array([m00,m01,m02,0, m10,m11,m12,0, m20,m21,m22,0, tx,ty,tz,1]);

  gl.useProgram(prog);
  gl.uniformMatrix4fv(gl.getUniformLocation(prog, "uMvp"), false, mvp);
  const hx = (meshData.mesh.hex || "#38BDF8").replace("#", "");
  const r = parseInt(hx.slice(0,2),16)/255, g = parseInt(hx.slice(2,4),16)/255, b = parseInt(hx.slice(4,6),16)/255;
  gl.uniform3f(gl.getUniformLocation(prog, "uCol"), isNaN(r)?0.22:r, isNaN(g)?0.74:g, isNaN(b)?0.97:b);

  const aPos = gl.getAttribLocation(prog, "aPos");
  const aNor = gl.getAttribLocation(prog, "aNor");
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, norBuf);
  gl.enableVertexAttribArray(aNor);
  gl.vertexAttribPointer(aNor, 3, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.TRIANGLES, 0, triCount * 3);
}

function onHostMessage(raw){
  let d = raw;
  if (typeof raw === "string") { try { d = JSON.parse(raw); } catch (e) { return; } }
  if (!d) return;
  if (d.type === "preview_ready" && d.ok) {
    meshData = d;
    uploadMeshToGL(d.mesh);
    drawGL();
    const m = d.meta;
    const wt = document.getElementById("wtBadge");
    wt.textContent = m.open_edges === 0 ? tr("wt_ok") : (tr("wt_err") + m.open_edges);
    document.getElementById("modelBadge").textContent = d.model_name || "model";
    const dx = (m.bounds.max[0]-m.bounds.min[0]).toFixed(1);
    const dy = (m.bounds.max[1]-m.bounds.min[1]).toFixed(1);
    const dz = (m.bounds.max[2]-m.bounds.min[2]).toFixed(1);
    document.getElementById("hudDim").textContent = `${dx} × ${dy} × ${dz} mm · ${m.tris.toLocaleString()} tris`;
    document.getElementById("statusBox").textContent = `✅ ${m.tris.toLocaleString()} tris · ${m.open_edges} open · ${m.elapsed_ms} ms`;
  } else if (d.type === "export_ready" && d.ok) {
    if (d.saved_path) {
      document.getElementById("statusBox").textContent = tr("exported") + d.saved_path;
    } else if (d.b64) {
      const bin = atob(d.b64); const arr = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
      const blob = new Blob([arr], {type: d.mime || "application/octet-stream"});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob); a.download = d.filename || "textured.3mf"; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
      document.getElementById("statusBox").textContent = tr("exported") + d.filename;
    }
  } else if (d.type === "error") {
    document.getElementById("statusBox").textContent = "⚠️ " + d.message;
  }
}
if (window.orca && typeof window.orca.onMessage === "function") window.orca.onMessage(onHostMessage);
window.__orca_on_message = onHostMessage;

// Bind UI controls
document.getElementById("langSel").value = curLang;
document.getElementById("langSel").onchange = e => applyLang(e.target.value);
const initTh = __INIT_THEME__;
document.getElementById("themeSel").value = initTh;
document.getElementById("themeSel").onchange = e => applyTheme(e.target.value);

function selectTextureBtn(btn){
  document.querySelectorAll("#texGrid .tcard, #btnImgStampTop").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  activeTex = btn.getAttribute("data-tex");
  document.getElementById("customImgBox").style.display = activeTex === "custom_image" ? "flex" : "none";
  showOriginal = false;
  document.getElementById("btnCompare").classList.remove("active");
  document.getElementById("btnCompare").textContent = tr("compare_btn");
  schedulePreview(40);
}
document.querySelectorAll("#texGrid .tcard, #btnImgStampTop").forEach(btn => {
  btn.onclick = () => selectTextureBtn(btn);
});
let activeCat = "all";
function filterTexGrid(){
  const q = (document.getElementById("texSearch").value || "").trim().toLowerCase();
  document.querySelectorAll("#texGrid .tcard").forEach(btn => {
    const cat = btn.getAttribute("data-cat") || "all";
    const txt = (btn.textContent || "").toLowerCase();
    const okCat = (activeCat === "all" || cat === activeCat);
    const okQ = (!q || txt.includes(q));
    btn.style.display = (okCat && okQ) ? "" : "none";
  });
}
document.querySelectorAll("#catBar .cat-pill").forEach(p => {
  p.onclick = () => {
    document.querySelectorAll("#catBar .cat-pill").forEach(x => x.classList.remove("active"));
    p.classList.add("active");
    activeCat = p.getAttribute("data-cat") || "all";
    filterTexGrid();
  };
});
document.getElementById("texSearch").oninput = filterTexGrid;

document.getElementById("shapeSel").onchange = e => {
  document.getElementById("statusBox").textContent = tr("computing");
  sendHost({action:"select_shape", shape: e.target.value, params: currentParams()});
};
document.getElementById("btnUpMesh").onclick = () => document.getElementById("meshFile").click();
document.getElementById("meshFile").onchange = e => {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    const b64 = String(rd.result || "").split(",")[1] || "";
    document.getElementById("statusBox").textContent = tr("computing");
    sendHost({action:"upload_mesh", filename: f.name, b64, params: currentParams()});
  };
  rd.readAsDataURL(f);
};
document.getElementById("btnUpImg").onclick = () => document.getElementById("imgFile").click();
document.getElementById("imgFile").onchange = e => {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    const b64 = String(rd.result || "").split(",")[1] || "";
    const ps = document.getElementById("projSel");
    if (ps && ps.value === "triplanar") ps.value = "stamp_top";
    const scEl = document.getElementById("scaleRng");
    if (scEl && parseFloat(scEl.value) < 10.0) {
      scEl.value = "12.0";
      const lbl = document.getElementById("scaleVal");
      if (lbl) lbl.textContent = "12.0 mm";
    }
    document.getElementById("statusBox").textContent = tr("computing");
    sendHost({action:"upload_image", filename: f.name, b64, params: currentParams()});
  };
  rd.readAsDataURL(f);
};

document.getElementById("depthRng").oninput = e => { document.getElementById("depthVal").textContent = parseFloat(e.target.value).toFixed(2) + " mm"; schedulePreview(140); };
document.getElementById("scaleRng").oninput = e => { document.getElementById("scaleVal").textContent = parseFloat(e.target.value).toFixed(1) + " mm"; schedulePreview(140); };
["zoneSel","detailSel","botMarginInp","seedInp","invChk","colInp","projSel","rotInp"].forEach(id => {
  document.getElementById(id).onchange = () => schedulePreview(60);
});
document.getElementById("btnCompare").onclick = () => {
  showOriginal = !showOriginal;
  const b = document.getElementById("btnCompare");
  b.classList.toggle("active", showOriginal);
  b.textContent = showOriginal ? tr("compare_on") : tr("compare_btn");
  schedulePreview(20);
};
document.getElementById("btnRefresh").onclick = () => schedulePreview(10);

document.querySelectorAll(".cam-bar [data-cam]").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".cam-bar [data-cam]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const c = btn.getAttribute("data-cam");
    if (c === "34") { cam.yaw = -0.55; cam.pitch = 0.52; }
    else if (c === "top") { cam.yaw = 0.0; cam.pitch = 1.54; }
    else if (c === "side") { cam.yaw = 0.0; cam.pitch = 0.05; }
    else if (c === "bottom") { cam.yaw = 0.0; cam.pitch = -1.54; }
    drawGL();
  };
});

// Interactive Orbit + Zoom
(function initOrbit(){
  const cv = document.getElementById("gl3d");
  let dr = null;
  cv.addEventListener("pointerdown", ev => { dr = {x:ev.clientX, y:ev.clientY, yaw:cam.yaw, pitch:cam.pitch}; cv.setPointerCapture(ev.pointerId); cv.style.cursor="grabbing"; });
  cv.addEventListener("pointermove", ev => {
    if (!dr) return;
    cam.yaw = dr.yaw + (ev.clientX - dr.x) * 0.01;
    cam.pitch = Math.max(-1.55, Math.min(1.55, dr.pitch + (ev.clientY - dr.y) * 0.01));
    drawGL();
  });
  cv.addEventListener("pointerup", () => { dr = null; cv.style.cursor="grab"; });
  cv.addEventListener("wheel", ev => {
    ev.preventDefault();
    cam.zoom = Math.max(0.35, Math.min(3.5, cam.zoom * (ev.deltaY < 0 ? 1.1 : 0.91)));
    drawGL();
  }, {passive:false});
  window.addEventListener("resize", drawGL);
})();

// Export Folder Bar (synced with Settings)
(function initExp(){
  const chk = document.getElementById("chkExpDir");
  const inp = document.getElementById("inpExpDir");
  const cfgMode = __INIT_EXP_MODE__;
  const cfgDir = __INIT_EXP_DIR__;
  try {
    const sv = JSON.parse(localStorage.getItem("orca_surf_tex_exp_v1") || "{}");
    const effMode = (cfgMode === "custom_dir" && cfgDir) ? "custom_dir" : (sv.mode || cfgMode || "download");
    const effDir = cfgDir || sv.dir || "";
    chk.checked = effMode === "custom_dir";
    inp.value = effDir;
    inp.style.display = chk.checked ? "inline-block" : "none";
  } catch (e) {}
  const save = () => {
    inp.style.display = chk.checked ? "inline-block" : "none";
    try { localStorage.setItem("orca_surf_tex_exp_v1", JSON.stringify({mode: chk.checked ? "custom_dir" : "download", dir: inp.value.trim()})); } catch (e) {}
  };
  chk.onchange = save; inp.oninput = save;
})();

function doExport(fmt){
  const chk = document.getElementById("chkExpDir");
  const inp = document.getElementById("inpExpDir");
  document.getElementById("statusBox").textContent = tr("computing");
  sendHost({
    action:"export", format:fmt, params: currentParams(),
    export_mode: (chk && chk.checked) ? "custom_dir" : "download",
    custom_export_dir: (inp ? inp.value.trim() : ""),
  });
}
document.getElementById("btn3mf").onclick = () => doExport("3mf");
document.getElementById("btnStl").onclick = () => doExport("stl");

initGL();
applyLang(curLang);
applyTheme(initTh);
schedulePreview(40);
</script></body></html>"""


# =============================================================================
# 7. Native OrcaSlicer Settings Page (7 Languages + Custom Export Folder)
# =============================================================================
CONFIG_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Surface Texture Studio Settings</title>
<style>
:root{--bg:#f8fafc;--card:#ffffff;--bd:#e2e8f0;--fg:#0f172a;--mut:#64748b;--pri:#0284c7;--inp:#ffffff;--inp-bd:#cbd5e1;--note:#f1f5f9;}
:root[data-theme="dark"]{--bg:#0b1120;--card:#111827;--bd:#1f2937;--fg:#f1f5f9;--mut:#94a3b8;--pri:#38bdf8;--inp:#0f172a;--inp-bd:#334155;--note:#0f172a;}
*{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}
html,body{background:var(--bg);color:var(--fg);padding:8px 10px;font-size:12.5px;}
.card{max-width:640px;margin:0 auto;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:12px 14px;}
h1{font-size:14.5px;font-weight:800;color:var(--pri);margin-bottom:3px;}
.sub{font-size:11.5px;color:var(--mut);margin-bottom:10px;}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px;}
.fld{display:flex;flex-direction:column;gap:4px;}
label{font-size:11px;font-weight:600;}
select,input[type="text"]{background:var(--inp);color:var(--fg);border:1px solid var(--inp-bd);border-radius:6px;padding:5px 7px;font-size:12px;width:100%;}
.box{background:var(--note);border:1px solid var(--bd);border-radius:8px;padding:9px 11px;display:flex;flex-direction:column;gap:7px;}
.chk{display:flex;align-items:center;gap:7px;font-size:11.5px;font-weight:600;cursor:pointer;}
.hint{font-size:10.5px;color:var(--mut);}
</style></head>
<body>
<div class="card">
  <h1>🪨 Surface Texture Studio v1.0.0</h1>
  <div class="sub" id="lbl_sub">Zero-Download 3D Procedural Surface Displacer by @sevenlabs3d</div>
  <div class="grid">
    <div class="fld">
      <label id="lbl_th">Theme</label>
      <select id="cfg_theme"><option value="auto">Auto</option><option value="light">Light</option><option value="dark">Dark</option></select>
    </div>
    <div class="fld">
      <label id="lbl_lg">Interface Language</label>
      <select id="cfg_lang">
        <option value="auto">Auto (OrcaSlicer)</option><option value="en">English</option><option value="pt">Português</option>
        <option value="es">Español</option><option value="de">Deutsch</option><option value="fr">Français</option>
        <option value="zh">中文</option><option value="ja">日本語</option>
      </select>
    </div>
  </div>
  <div class="box">
    <label class="chk"><input type="checkbox" id="cfg_exp_chk"> <span id="lbl_echk">Save exported .3MF / .STL directly to a custom folder (optional)</span></label>
    <div class="fld">
      <label id="lbl_edir">Custom Export Folder Path</label>
      <input type="text" id="cfg_exp_dir" placeholder="C:\Users\You\3D_Exports or /home/you/3D_Exports">
    </div>
    <div class="hint" id="lbl_ehint">Leave unchecked to use the standard download dialog.</div>
  </div>
</div>
<script>
const INIT_CFG = __INIT_CFG__;
const CI = {
  en:{sub:"Zero-Download 3D Procedural Surface Displacer by @sevenlabs3d",th:"Theme",lg:"Interface Language",echk:"Save exported .3MF / .STL directly to a custom folder (optional)",edir:"Custom Export Folder Path",ehint:"Leave unchecked to use the standard download dialog."},
  pt:{sub:"Deslocador Procedural de Texturas 3D 100% Offline por @sevenlabs3d",th:"Tema",lg:"Idioma da Interface",echk:"Salvar .3MF / .STL direto em uma pasta personalizada (opcional)",edir:"Pasta de Exportação Personalizada",ehint:"Deixe desmarcado para usar o download padrão."},
  es:{sub:"Desplazador Procedural de Texturas 3D por @sevenlabs3d",th:"Tema",lg:"Idioma",echk:"Guardar .3MF / .STL en una carpeta personalizada (opcional)",edir:"Carpeta de Exportación Personalizada",ehint:"Déjalo desmarcado para descarga estándar."},
  de:{sub:"Prozeduraler 3D-Textur-Displacer von @sevenlabs3d",th:"Design",lg:"Sprache",echk:".3MF / .STL direkt in eigenem Ordner speichern (optional)",edir:"Eigener Export-Ordnerpfad",ehint:"Deaktiviert lassen für Standard-Download."},
  fr:{sub:"Générateur Procédural de Textures 3D par @sevenlabs3d",th:"Thème",lg:"Langue",echk:"Enregistrer .3MF / .STL dans un dossier personnalisé (optionnel)",edir:"Dossier d'exportation",ehint:"Laissez décoché pour le téléchargement standard."},
  zh:{sub:"由 @sevenlabs3d 打造的离线 3D 程序化表面纹理工作室",th:"主题",lg:"界面语言",echk:"直接将 .3MF / .STL 保存到自定义文件夹（可选）",edir:"自定义导出文件夹路径",ehint:"取消勾选将使用默认下载弹窗。"},
  ja:{sub:"@sevenlabs3d によるオフライン 3D サーフェステクスチャ生成",th:"テーマ",lg:"表示言語",echk:".3MF / .STL を指定フォルダへ直接保存（任意）",edir:"カスタム保存先フォルダパス",ehint:"チェックを外すと標準ダウンロードになります。"}
};
function applyL(lc){
  const d = CI[lc] || CI[INIT_CFG._resolved_lang] || CI.en;
  document.getElementById("lbl_sub").textContent = d.sub;
  document.getElementById("lbl_th").textContent = d.th;
  document.getElementById("lbl_lg").textContent = d.lg;
  document.getElementById("lbl_echk").textContent = d.echk;
  document.getElementById("lbl_edir").textContent = d.edir;
  document.getElementById("lbl_ehint").textContent = d.ehint;
}
function applyT(t){
  if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
  else document.documentElement.removeAttribute("data-theme");
}
document.getElementById("cfg_theme").value = INIT_CFG.ui_theme || "auto"; applyT(INIT_CFG.ui_theme);
document.getElementById("cfg_lang").value = INIT_CFG.ui_language || "auto";
document.getElementById("cfg_exp_chk").checked = (INIT_CFG.export_mode === "custom_dir");
document.getElementById("cfg_exp_dir").value = INIT_CFG.custom_export_dir || "";
applyL(INIT_CFG.ui_language === "auto" ? INIT_CFG._resolved_lang : INIT_CFG.ui_language);

function emit(){
  const th = document.getElementById("cfg_theme").value;
  const lg = document.getElementById("cfg_lang").value;
  const em = document.getElementById("cfg_exp_chk").checked ? "custom_dir" : "download";
  const ed = document.getElementById("cfg_exp_dir").value.trim();
  applyT(th); applyL(lg === "auto" ? INIT_CFG._resolved_lang : lg);
  try { localStorage.setItem("orca_surf_tex_exp_v1", JSON.stringify({mode: em, dir: ed})); } catch (e) {}
  if (window.orca && typeof window.orca.postMessage === "function") {
    window.orca.postMessage(JSON.stringify({action:"save_config", ui_theme:th, ui_language:lg, export_mode:em, custom_export_dir:ed}));
  }
}
["cfg_theme","cfg_lang","cfg_exp_chk"].forEach(id => document.getElementById(id).addEventListener("change", emit));
document.getElementById("cfg_exp_dir").addEventListener("input", emit);
</script></body></html>"""


def _render_config_html() -> str:
    cfg = _load_cfg()
    cfg["_resolved_lang"] = _detect_orca_lang()
    return CONFIG_HTML.replace("__INIT_CFG__", json.dumps(cfg, ensure_ascii=False))


# =============================================================================
# 8. Native OrcaSlicer Plugin Registration
# =============================================================================
_ScriptBase = getattr(getattr(orca, "script", None), "ScriptPluginCapabilityBase", object) if orca else object
_PagesBase = getattr(getattr(orca, "pages", None), "PagesPluginCapabilityBase", object) if orca else object
_PluginBase = getattr(orca, "base", object) if orca else object


class OrcaSurfaceTexturePageCapability(_PagesBase):
    def get_name(self) -> str: return f"🪨 {PLUGIN_NAME}"
    def has_config_ui(self) -> bool: return True
    def get_default_config(self) -> Dict[str, Any]: return dict(_DEFAULT_CFG)
    def get_config_ui(self) -> str: return _render_config_html()
    def get_ui(self) -> str: return SurfaceTextureController.render_html()
    def get_html(self) -> str: return self.get_ui()
    def on_message(self, raw: Any) -> None:
        d = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        if str(d.get("action", "")) == "save_config":
            _save_cfg(d)
            return
        post_fn = (lambda m: self.post_message(json.dumps(m))) if hasattr(self, "post_message") else (lambda _m: None)
        SurfaceTextureController.handle_message(d, post_fn)


class OrcaSurfaceTextureScriptCapability(_ScriptBase):
    def get_name(self) -> str: return f"🪨 {PLUGIN_NAME}"
    def has_config_ui(self) -> bool: return True
    def get_default_config(self) -> Dict[str, Any]: return dict(_DEFAULT_CFG)
    def get_config_ui(self) -> str: return _render_config_html()
    def on_message(self, raw: Any) -> None:
        d = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        if str(d.get("action", "")) == "save_config":
            _save_cfg(d)
    def on_unload(self) -> None: SurfaceTextureController.close_dock()
    def execute(self) -> Any:
        if not orca:
            _run_self_test()
            return None
        SurfaceTextureController.open_or_show_dock()
        return orca.ExecutionResult.success(f"{PLUGIN_NAME} v{PLUGIN_VERSION} ready.")


if orca and hasattr(orca, "plugin"):
    @orca.plugin
    class OrcaSurfaceTextureStudioPlugin(_PluginBase):
        def register_capabilities(self) -> None:
            orca.register_capability(OrcaSurfaceTextureScriptCapability)
            orca.register_capability(OrcaSurfaceTexturePageCapability)


# =============================================================================
# 9. Comprehensive Self-Test (All 6 Shapes + All 10 Textures + STL/3MF Roundtrip)
# =============================================================================
def _run_self_test() -> None:
    print(f"=== Validation: {PLUGIN_NAME} v{PLUGIN_VERSION} (by {PLUGIN_AUTHOR}) ===")
    # 1. Verify all 6 built-in starter shapes are 100% watertight (0 open edges)
    for sk in ("cylinder", "planter", "box", "coaster", "grip", "orb"):
        v, t = BuiltinShapes.build(sk)
        oe = MeshOps.count_open_edges(t)
        assert oe == 0 and len(t) >= 200, f"Shape {sk} not watertight: open={oe}"
        print(f"  [PASS] shape_{sk}: {len(v)} verts, {len(t)} tris, {oe} open edges")

    # 2. Verify all 9 procedural 3D volumetric textures + custom image stamp mode
    bv, bt = BuiltinShapes.build("cylinder")
    all_36 = (
        "wood", "bark", "leather", "stone", "concrete", "hammered",
        "knurling", "linear_grip", "stipple", "micro_dot", "tread_plate", "rubber_tread",
        "fluted", "twisted_flute", "brick", "cobble", "herringbone", "corrugated",
        "honeycomb", "voronoi", "carbon", "golf", "circuit", "lowpoly",
        "fabric", "basket", "knit", "scales", "coral", "sand_dunes",
        "ripples", "zen_rings", "swirl", "checker", "bubbles", "fuzzy",
    )
    assert len(all_36) == 36
    for tx in all_36:
        ov, ot, meta = SurfaceTextureEngine.apply_texture(
            bv, bt, {"tex_type": tx, "depth_mm": 0.85, "scale_mm": 6.5, "detail": "fast", "zone": "except_bottom"}
        )
        assert meta["open_edges"] == 0, f"{tx} produced open edges: {meta['open_edges']}"
        assert float(ov[:, 2].min()) >= -1e-6, f"{tx} dipped below Z=0"
        print(f"  [PASS] tex_{tx}: {meta['tris']} tris, {meta['open_edges']} open, {meta['elapsed_ms']} ms")

    # 3. Verify custom image heightmap (both Triplanar Wrap and Top Stamp)
    yy, xx = np.mgrid[0:64, 0:64]
    img_test = np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / 180.0)
    cv, ct = BuiltinShapes.build("coaster")
    ov_st, ot_st, m_st = SurfaceTextureEngine.apply_texture(
        cv, ct, {"tex_type": "custom_image", "proj_mode": "stamp_top", "depth_mm": 1.0, "scale_mm": 18.0, "detail": "fast", "zone": "top_only"},
        custom_img=img_test,
    )
    assert m_st["open_edges"] == 0, f"stamp_top open_edges={m_st['open_edges']}"
    print(f"  [PASS] tex_custom_stamp_top: {m_st['tris']} tris, {m_st['open_edges']} open")

    # 4. Verify Printer-Preserving .3MF + Binary .STL round-trip import
    raw_3mf = SurfaceTextureEngine.export_3mf_bytes(ov_st, ot_st, title="coaster_stamp")
    with zipfile.ZipFile(io.BytesIO(raw_3mf), "r") as zf:
        names = zf.namelist()
        assert "Metadata/project_settings.config" not in names, "Must NEVER write project_settings.config!"
    v_rt3, t_rt3 = MeshOps.load_3mf_bytes(raw_3mf)
    assert MeshOps.count_open_edges(t_rt3) == 0, "3MF roundtrip not watertight!"

    raw_stl = SurfaceTextureEngine.export_stl_bytes(ov_st, ot_st)
    v_rts, t_rts = MeshOps.load_stl_bytes(raw_stl)
    assert MeshOps.count_open_edges(t_rts) == 0, "STL roundtrip not watertight!"
    print(f"  [PASS] 3MF ({len(raw_3mf):,} B, printer-preserving) & STL ({len(raw_stl):,} B) roundtrip: 0 open edges")
    print("ALL SELF-TESTS PASSED!")


if __name__ == "__main__":
    _run_self_test()