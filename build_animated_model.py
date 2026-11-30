#!/usr/bin/env python3
"""
Splits and rigs the static DualShock 4 GLB model into individually movable
physical input nodes with accurate local pivot points and embedded glTF
AnimationClips, and writes three texture-resolution quality variants:

- Low (512x512):    model/Dualshock_4_animated_low.glb    (~22 MB RAM)
- Medium (1024x1024): model/Dualshock_4_animated_medium.glb (~88 MB RAM)
- High (4096x4096): model/Dualshock_4_animated.glb        (~1.4 GB RAM)
"""

import copy
import io
import json
import math
import os
import struct

import numpy as np
from PIL import Image

SOURCE_GLB = (
    "/home/stefano/Projects/dualshock4-3d-animated/model/source/Dualshock_4.glb"
)
OUTPUT_HIGH_GLB = (
    "/home/stefano/Projects/dualshock4-3d-animated/model/Dualshock_4_animated.glb"
)
OUTPUT_MEDIUM_GLB = "/home/stefano/Projects/dualshock4-3d-animated/model/Dualshock_4_animated_medium.glb"
OUTPUT_LOW_GLB = (
    "/home/stefano/Projects/dualshock4-3d-animated/model/Dualshock_4_animated_low.glb"
)

DTYPE_MAP = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
NUM_COMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load_glb(path):
    with open(path, "rb") as f:
        magic, version, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF" and version == 2
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON"
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))
        bin_len, bin_type = struct.unpack("<I4s", f.read(8))
        assert bin_type == b"BIN\x00"
        bin_data = f.read(bin_len)
    return gltf, bytearray(bin_data)


def read_accessor(gltf, bin_data, idx):
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    dtype = DTYPE_MAP[acc["componentType"]]
    num_comp = NUM_COMP[acc["type"]]
    itemsize = np.dtype(dtype).itemsize
    stride = bv.get("byteStride", itemsize * num_comp)
    arr = np.ndarray(
        shape=(count, num_comp),
        dtype=dtype,
        buffer=bin_data,
        offset=offset,
        strides=(stride, itemsize),
    ).copy()
    return arr if num_comp > 1 else arr[:, 0]


def get_connected_components(pos, indices):
    """Clusters vertices by quantized 3D position and finds connected triangle islands."""
    pos_rounded = np.round(pos, 5)
    _, inv = np.unique(pos_rounded, axis=0, return_inverse=True)
    n_uniq = int(inv.max() + 1)
    parent = list(range(n_uniq))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    tris = indices.reshape(-1, 3)
    for t in tris:
        u, v, w = int(inv[t[0]]), int(inv[t[1]]), int(inv[t[2]])
        union(u, v)
        union(v, w)

    comp_tris = {}
    for t_idx, t in enumerate(tris):
        root = find(int(inv[t[0]]))
        comp_tris.setdefault(root, []).append(t_idx)

    components = []
    for root, t_indices in comp_tris.items():
        sub_tris = tris[t_indices]
        used_verts = np.unique(sub_tris)
        components.append((used_verts, sub_tris))
    return components


def append_to_bin(bin_data, raw_bytes, align=4):
    while len(bin_data) % align != 0:
        bin_data.append(0)
    offset = len(bin_data)
    bin_data.extend(raw_bytes)
    return offset, len(raw_bytes)


def add_accessor(gltf, bin_data, arr, component_type, acc_type, target=None):
    raw = arr.tobytes()
    offset, byte_len = append_to_bin(bin_data, raw, align=4)
    bv = {"buffer": 0, "byteOffset": offset, "byteLength": byte_len}
    if target is not None:
        bv["target"] = target
    bv_idx = len(gltf["bufferViews"])
    gltf["bufferViews"].append(bv)

    acc = {
        "bufferView": bv_idx,
        "byteOffset": 0,
        "componentType": component_type,
        "count": int(len(arr)),
        "type": acc_type,
    }
    if acc_type == "SCALAR":
        acc["min"] = [float(arr.min())] if component_type == 5126 else [int(arr.min())]
        acc["max"] = [float(arr.max())] if component_type == 5126 else [int(arr.max())]
    else:
        acc["min"] = [float(x) for x in arr.min(axis=0)]
        acc["max"] = [float(x) for x in arr.max(axis=0)]

    acc_idx = len(gltf["accessors"])
    gltf["accessors"].append(acc)
    return acc_idx


def create_submesh_primitive(
    gltf, bin_data, orig_prim, vert_indices, tris, pivot, rest_offset=None
):
    """Creates a new mesh primitive with vertices shifted by -pivot (and optional rest_offset)."""
    remap = {int(old_idx): new_idx for new_idx, old_idx in enumerate(vert_indices)}
    new_tris = np.vectorize(remap.get)(tris).astype(np.uint16).reshape(-1)

    orig_pos = read_accessor(gltf, bin_data, orig_prim["attributes"]["POSITION"])
    sub_pos = (orig_pos[vert_indices] - np.array(pivot, dtype=np.float32)).astype(
        np.float32
    )
    if rest_offset is not None:
        sub_pos = (sub_pos + np.array(rest_offset, dtype=np.float32)).astype(np.float32)

    new_attrs = {}
    new_attrs["POSITION"] = add_accessor(
        gltf, bin_data, sub_pos, 5126, "VEC3", target=34962
    )

    for attr_name, acc_idx in orig_prim["attributes"].items():
        if attr_name == "POSITION":
            continue
        acc = gltf["accessors"][acc_idx]
        arr = read_accessor(gltf, bin_data, acc_idx)[vert_indices]
        new_attrs[attr_name] = add_accessor(
            gltf, bin_data, arr, acc["componentType"], acc["type"], target=34962
        )

    ind_acc = add_accessor(gltf, bin_data, new_tris, 5123, "SCALAR", target=34963)
    return {
        "attributes": new_attrs,
        "indices": ind_acc,
        "material": orig_prim["material"],
        "mode": orig_prim.get("mode", 4),
    }


def create_trigger_hinge_primitive(gltf, bin_data, orig_prim, side, pivot):
    """Creates an outward-facing pitch-black flat-curtain hinge baffle spanning the full trigger width."""
    sign = -1.0 if side == "L" else 1.0
    x_center = sign * 9.304
    x_half = 1.88
    x_min, x_max = (x_center - x_half, x_center + x_half)
    nx = 20
    ntheta = 32
    xs = np.linspace(x_min, x_max, nx)
    thetas = np.linspace(0.0, 2.0 * math.pi, ntheta, endpoint=False)

    pos_list = []
    norm_list = []
    tan_list = []
    uv_list = []

    for x in xs:
        dx = (x - x_center) / x_half
        cy = 17.64 - 0.05 * (dx**2)
        cz = -1.24
        ry = 0.14 - 0.02 * (dx**2)
        rz = 0.22 - 0.02 * (dx**2)
        for th in thetas:
            c_th = math.cos(th)
            s_th = math.sin(th)
            y = cy + ry * c_th
            z = cz + rz * s_th
            ny = c_th / ry
            nz = s_th / rz
            n_len = math.hypot(ny, nz)
            pos_list.append([x - pivot[0], y - pivot[1], z - pivot[2]])
            norm_list.append([0.0, ny / n_len, nz / n_len])
            tan_list.append([1.0, 0.0, 0.0, 1.0])
            uv_list.append([0.17508, 0.11608])

    tris = []
    for i in range(nx - 1):
        for j in range(ntheta):
            jn = (j + 1) % ntheta
            v00 = i * ntheta + j
            v01 = i * ntheta + jn
            v10 = (i + 1) * ntheta + j
            v11 = (i + 1) * ntheta + jn
            tris.append([v00, v11, v10])
            tris.append([v00, v01, v11])

    # Add outward-facing end caps at x_min and x_max
    for cap_idx, (i_ring, nx_dir) in enumerate([(0, -1.0), (nx - 1, 1.0)]):
        x_cap = xs[i_ring]
        dx = (x_cap - x_center) / x_half
        cy = 17.64 - 0.05 * (dx**2)
        cz = -1.24
        center_v = len(pos_list)
        pos_list.append([x_cap - pivot[0], cy - pivot[1], cz - pivot[2]])
        norm_list.append([nx_dir, 0.0, 0.0])
        tan_list.append([0.0, 1.0, 0.0, 1.0])
        uv_list.append([0.17508, 0.11608])
        for j in range(ntheta):
            jn = (j + 1) % ntheta
            v0 = i_ring * ntheta + j
            v1 = i_ring * ntheta + jn
            if nx_dir < 0:
                tris.append([center_v, v0, v1])
            else:
                tris.append([center_v, v1, v0])

    pos_arr = np.array(pos_list, dtype=np.float32)
    norm_arr = np.array(norm_list, dtype=np.float32)
    tan_arr = np.array(tan_list, dtype=np.float32)
    uv_arr = np.array(uv_list, dtype=np.float32)
    ind_arr = np.array(tris, dtype=np.uint16).reshape(-1)

    new_attrs = {
        "POSITION": add_accessor(gltf, bin_data, pos_arr, 5126, "VEC3", target=34962),
        "NORMAL": add_accessor(gltf, bin_data, norm_arr, 5126, "VEC3", target=34962),
        "TANGENT": add_accessor(gltf, bin_data, tan_arr, 5126, "VEC4", target=34962),
        "TEXCOORD_0": add_accessor(gltf, bin_data, uv_arr, 5126, "VEC2", target=34962),
    }
    ind_acc = add_accessor(gltf, bin_data, ind_arr, 5123, "SCALAR", target=34963)

    # Use a dedicated non-glossy dark matte black material so the recessed hinge never catches specular glare
    hinge_mat_idx = None
    for m_idx, m in enumerate(gltf.get("materials", [])):
        if m.get("name") == "MAT_Trigger_Hinge":
            hinge_mat_idx = m_idx
            break
    if hinge_mat_idx is None:
        hinge_mat_idx = len(gltf["materials"])
        gltf["materials"].append(
            {
                "name": "MAT_Trigger_Hinge",
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.002, 0.002, 0.003, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
            }
        )

    return {
        "attributes": new_attrs,
        "indices": ind_acc,
        "material": hinge_mat_idx,
        "mode": orig_prim.get("mode", 4),
    }


def quat_from_axis_angle(axis, angle_rad):
    ax = np.array(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    s = math.sin(angle_rad / 2.0)
    c = math.cos(angle_rad / 2.0)
    return [float(ax[0] * s), float(ax[1] * s), float(ax[2] * s), float(c)]


def classify_button(center):
    x, y, z = center
    if abs(x) < 1.0 and y < 10.0:
        # PS button sits on an angled bezel (normal ~ [0, -0.31, 0.95]); sticks out slightly more at rest
        # and presses in to a medium depth without sinking too deep below the top rim
        return (
            "Button_PS",
            [0.0, 8.508, 2.021],
            {
                "type": "translate",
                "rest_offset": [0.0, -0.014, 0.045],
                "delta": [0.0, 0.036, -0.125],
            },
        )
    if x < -5.0 and y > 15.5:
        return (
            "Button_Share",
            [-6.248, 16.011, 2.901],
            {"type": "translate", "delta": [0.0, 0.011, -0.08]},
        )
    if x > 5.0 and x < 7.0 and y > 15.5:
        return (
            "Button_Options",
            [6.248, 16.011, 2.901],
            {"type": "translate", "delta": [0.0, 0.011, -0.08]},
        )
    # Unified D-Pad (all 4 directional caps merged into a single rocking piece)
    if x < -7.0 and y < 15.5:
        return (
            "DPad",
            [-9.608, 12.933, 2.986],
            {"type": "dpad"},
        )
    # Face buttons (right side, center around X=9.612, Y=12.932)
    # Border rim top sits at Z=3.3183; button cap front sits at Z=3.5535 -> delta -0.19 stops slightly above rim
    if x > 6.5 and x < 8.5:
        return (
            "Button_Square",
            [7.415, 12.932, 3.430],
            {"type": "translate", "delta": [0.0, 0.0, -0.19]},
        )
    if x > 10.7:
        return (
            "Button_Circle",
            [11.809, 12.932, 3.428],
            {"type": "translate", "delta": [0.0, 0.0, -0.19]},
        )
    if x > 8.5 and y < 11.8:
        return (
            "Button_Cross",
            [9.612, 10.735, 3.428],
            {"type": "translate", "delta": [0.0, 0.0, -0.19]},
        )
    if x > 8.5 and y > 14.0:
        return (
            "Button_Triangle",
            [9.612, 15.129, 3.428],
            {"type": "translate", "delta": [0.0, 0.0, -0.19]},
        )
    raise ValueError(f"Unrecognized button component at {center}")


def classify_trigger(center, num_verts):
    x, y, z = center
    side = "L" if x < 0 else "R"
    sign = -1.0 if x < 0 else 1.0
    if num_verts > 1000:
        # L2 / R2 analog trigger hinged inside housing at [Y=17.100, Z=-1.050]
        name = f"Trigger_{side}2"
        pivot = [sign * 9.304, 17.100, -1.050]
        motion = {"type": "rotate", "axis": [1.0, 0.0, 0.0], "angle_deg": -31.0}
        return name, pivot, motion
    elif z > 0.0:
        # L1 / R1 shoulder bumper pressing inward while rotating a few degrees toward the face (+Z)
        name = f"Bumper_{side}1"
        pivot = [sign * 9.363, 18.213, 0.989]
        motion = {
            "type": "bumper",
            "delta": [0.0, -0.22, 0.0],
            "axis": [1.0, 0.0, 0.0],
            "angle_deg": 4.0,
        }
        return name, pivot, motion
    else:
        # Static divider strip between L1/R1 and L2/R2
        name = f"Trigger_Divider_{side}"
        pivot = [sign * 9.346, 18.100, -0.600]
        motion = None
        return name, pivot, motion


def classify_joystick(center):
    x, y, z = center
    if x < 0:
        return "Stick_Left", [-4.889, 8.692, 1.099]
    else:
        return "Stick_Right", [4.889, 8.692, 1.099]


def classify_touchpad(center):
    return "Touchpad", [0.0, 14.701, 2.043]


def add_animation(gltf, bin_data, name, channels_spec):
    """
    channels_spec: list of dicts:
      {
        "node": node_idx,
        "path": "translation" | "rotation",
        "times": [0.0, 0.5, 1.0],
        "values": [[...], [...], [...]]
      }
    """
    samplers = []
    channels = []
    for ch in channels_spec:
        times_arr = np.array(ch["times"], dtype=np.float32)
        vals_arr = np.array(ch["values"], dtype=np.float32)
        t_acc = add_accessor(gltf, bin_data, times_arr, 5126, "SCALAR")
        v_type = "VEC3" if ch["path"] == "translation" else "VEC4"
        v_acc = add_accessor(gltf, bin_data, vals_arr, 5126, v_type)
        s_idx = len(samplers)
        samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": v_acc})
        channels.append(
            {"sampler": s_idx, "target": {"node": ch["node"], "path": ch["path"]}}
        )

    if "animations" not in gltf or gltf["animations"] is None:
        gltf["animations"] = []
    gltf["animations"].append(
        {"name": name, "samplers": samplers, "channels": channels}
    )


def write_glb(path, gltf, bin_data):
    gltf_out = copy.deepcopy(gltf)
    bin_out = bytearray(bin_data)
    while len(bin_out) % 4 != 0:
        bin_out.append(0)
    gltf_out["buffers"][0]["byteLength"] = len(bin_out)

    json_bytes = json.dumps(gltf_out, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_out)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(bin_out), b"BIN\x00"))
        f.write(bin_out)

    print(f"Successfully wrote {path} ({total_len / (1024 * 1024):.2f} MB)")


def export_rescaled_glb(gltf, bin_data, max_dim, out_path):
    """Repacks the GLB with all embedded images downscaled to max_dim x max_dim."""
    gltf_copy = copy.deepcopy(gltf)
    new_bin = bytearray()

    image_bv_indices = set()
    for img in gltf_copy.get("images", []):
        if "bufferView" in img:
            image_bv_indices.add(img["bufferView"])

    for bv_idx, bv in enumerate(gltf_copy["bufferViews"]):
        old_offset = bv.get("byteOffset", 0)
        old_len = bv["byteLength"]
        raw_chunk = bytes(bin_data[old_offset : old_offset + old_len])

        if bv_idx in image_bv_indices and max_dim is not None:
            with Image.open(io.BytesIO(raw_chunk)) as pil_img:
                w, h = pil_img.size
                if w > max_dim or h > max_dim:
                    pil_resized = pil_img.resize(
                        (min(w, max_dim), min(h, max_dim)), Image.Resampling.LANCZOS
                    )
                    buf = io.BytesIO()
                    pil_resized.save(buf, format="PNG", optimize=True)
                    raw_chunk = buf.getvalue()

        new_offset, new_len = append_to_bin(new_bin, raw_chunk, align=4)
        bv["byteOffset"] = new_offset
        bv["byteLength"] = new_len

    write_glb(out_path, gltf_copy, new_bin)


def main():
    gltf, bin_data = load_glb(SOURCE_GLB)

    # Identify original meshes:
    # 2: Touch_pad (Node 6 -> child 7)
    # 3: Joysticks (Node 8 -> child 9)
    # 4: Buttons   (Node 10 -> child 11)
    # 5: Triggers  (Node 12 -> child 13)
    node_Specs = {
        2: ("Touch_pad", 6, classify_touchpad),
        3: ("Joysticks", 8, classify_joystick),
        4: ("Buttons", 10, classify_button),
        5: ("Triggers", 12, classify_trigger),
    }

    created_nodes = {}  # name -> (node_idx, pivot, motion)

    for mesh_idx, (group_name, group_node_idx, classifier) in node_Specs.items():
        orig_mesh = gltf["meshes"][mesh_idx]
        orig_prim = orig_mesh["primitives"][0]
        pos = read_accessor(gltf, bin_data, orig_prim["attributes"]["POSITION"])
        indices = read_accessor(gltf, bin_data, orig_prim["indices"])
        comps = get_connected_components(pos, indices)

        # Group components by their classified part_name (so all 4 D-Pad caps merge into a single DPad mesh)
        grouped_parts = {}
        for vert_indices, tris in comps:
            c_pos = pos[vert_indices]
            center = (c_pos.min(axis=0) + c_pos.max(axis=0)) / 2.0
            if group_name == "Triggers":
                part_name, pivot, motion = classifier(center, len(vert_indices))
            elif group_name == "Joysticks":
                part_name, pivot = classifier(center)
                motion = {"type": "joystick"}
            elif group_name == "Touch_pad":
                part_name, pivot = classifier(center)
                motion = {"type": "touchpad", "delta": [0.0, 0.0, -0.06]}
            else:
                part_name, pivot, motion = classifier(center)

            if part_name not in grouped_parts:
                grouped_parts[part_name] = {
                    "pivot": pivot,
                    "motion": motion,
                    "tris_list": [],
                }
            grouped_parts[part_name]["tris_list"].append(tris)

        group_children = []
        for part_name, info in grouped_parts.items():
            pivot = info["pivot"]
            motion = info["motion"]
            merged_tris = np.vstack(info["tris_list"])
            merged_verts = np.unique(merged_tris)

            assert part_name not in created_nodes, f"Duplicate part name: {part_name}"

            rest_offset = motion.get("rest_offset") if motion else None
            new_prim = create_submesh_primitive(
                gltf,
                bin_data,
                orig_prim,
                merged_verts,
                merged_tris,
                pivot,
                rest_offset=rest_offset,
            )
            new_mesh_idx = len(gltf["meshes"])
            gltf["meshes"].append({"name": part_name, "primitives": [new_prim]})

            new_node_idx = len(gltf["nodes"])
            gltf["nodes"].append(
                {
                    "name": part_name,
                    "mesh": new_mesh_idx,
                    "translation": [round(float(x), 4) for x in pivot],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                }
            )
            group_children.append(new_node_idx)
            created_nodes[part_name] = (new_node_idx, pivot, motion)
            print(
                f"Created node {new_node_idx:2d}: {part_name:18s} pivot={np.round(pivot, 3)} verts={len(merged_verts)}"
            )

            # Add static inner hinge baffle behind Trigger_L2 / Trigger_R2
            if part_name in ("Trigger_L2", "Trigger_R2"):
                side = "L" if "L2" in part_name else "R"
                hinge_name = f"Trigger_Hinge_{side}"
                hinge_prim = create_trigger_hinge_primitive(
                    gltf, bin_data, orig_prim, side, pivot
                )
                hinge_mesh_idx = len(gltf["meshes"])
                gltf["meshes"].append({"name": hinge_name, "primitives": [hinge_prim]})
                hinge_node_idx = len(gltf["nodes"])
                gltf["nodes"].append(
                    {
                        "name": hinge_name,
                        "mesh": hinge_mesh_idx,
                        "translation": [round(float(x), 4) for x in pivot],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                    }
                )
                group_children.append(hinge_node_idx)

        # Replace group node's children with the newly split nodes
        gltf["nodes"][group_node_idx]["children"] = sorted(
            group_children, key=lambda idx: gltf["nodes"][idx]["name"]
        )

    # Strip redundant AO maps and keep every material <= 3 WebGL texture units:
    # - Every occlusionTexture in this model has R=255 everywhere (no-op AO).
    # - In Three.js GLTFLoader, metallicRoughnessTexture binds TWO WebGL texture units
    #   (roughnessMap + metalnessMap). Combined with baseColorTexture + normalTexture +
    #   emissiveTexture on MAT_2 (Back), that reaches 5 texture units and fails on 4-unit GPUs.
    for mat in gltf.get("materials", []):
        if "occlusionTexture" in mat:
            del mat["occlusionTexture"]
        pbr = mat.get("pbrMetallicRoughness", {})
        if mat.get("name") == "MAT_2" and "metallicRoughnessTexture" in pbr:
            del pbr["metallicRoughnessTexture"]
            pbr["metallicFactor"] = 0.0
            pbr["roughnessFactor"] = 0.42

    # Create glTF AnimationClips for every movable input
    gltf["animations"] = []

    for part_name, (node_idx, pivot, motion) in sorted(created_nodes.items()):
        if motion is None:
            continue
        p0 = [round(float(x), 4) for x in pivot]
        if motion["type"] in ("translate", "touchpad"):
            dx, dy, dz = motion["delta"]
            p1 = [round(p0[0] + dx, 4), round(p0[1] + dy, 4), round(p0[2] + dz, 4)]
            add_animation(
                gltf,
                bin_data,
                f"{part_name}_Press",
                [
                    {
                        "node": node_idx,
                        "path": "translation",
                        "times": [0.0, 0.5, 1.0],
                        "values": [p0, p1, p0],
                    }
                ],
            )
        elif motion["type"] == "bumper":
            dx, dy, dz = motion["delta"]
            p1 = [round(p0[0] + dx, 4), round(p0[1] + dy, 4), round(p0[2] + dz, 4)]
            q0 = [0.0, 0.0, 0.0, 1.0]
            q1 = quat_from_axis_angle(motion["axis"], math.radians(motion["angle_deg"]))
            add_animation(
                gltf,
                bin_data,
                f"{part_name}_Press",
                [
                    {
                        "node": node_idx,
                        "path": "translation",
                        "times": [0.0, 0.5, 1.0],
                        "values": [p0, p1, p0],
                    },
                    {
                        "node": node_idx,
                        "path": "rotation",
                        "times": [0.0, 0.5, 1.0],
                        "values": [q0, q1, q0],
                    },
                ],
            )
        elif motion["type"] == "rotate":
            q0 = [0.0, 0.0, 0.0, 1.0]
            q1 = quat_from_axis_angle(motion["axis"], math.radians(motion["angle_deg"]))
            add_animation(
                gltf,
                bin_data,
                f"{part_name}_Press",
                [
                    {
                        "node": node_idx,
                        "path": "rotation",
                        "times": [0.0, 0.5, 1.0],
                        "values": [q0, q1, q0],
                    }
                ],
            )
        elif motion["type"] == "dpad":
            # Unified D-Pad tilts toward the pressed direction (3.5 deg) and shifts slightly
            # in that direction (+/-0.03 XY, -0.04 Z) while staying above the front shell surface.
            q0 = [0.0, 0.0, 0.0, 1.0]
            tilt_rad = math.radians(3.5)
            d_xy = 0.03
            d_z = -0.04
            dpad_dirs = [
                ("Up", [1.0, 0.0, 0.0], -tilt_rad, [0.0, d_xy, d_z]),
                ("Down", [1.0, 0.0, 0.0], tilt_rad, [0.0, -d_xy, d_z]),
                ("Left", [0.0, 1.0, 0.0], -tilt_rad, [-d_xy, 0.0, d_z]),
                ("Right", [0.0, 1.0, 0.0], tilt_rad, [d_xy, 0.0, d_z]),
            ]
            for dir_name, axis, angle, delta in dpad_dirs:
                p1 = [
                    round(p0[0] + delta[0], 4),
                    round(p0[1] + delta[1], 4),
                    round(p0[2] + delta[2], 4),
                ]
                q1 = quat_from_axis_angle(axis, angle)
                add_animation(
                    gltf,
                    bin_data,
                    f"DPad_{dir_name}_Press",
                    [
                        {
                            "node": node_idx,
                            "path": "translation",
                            "times": [0.0, 0.5, 1.0],
                            "values": [p0, p1, p0],
                        },
                        {
                            "node": node_idx,
                            "path": "rotation",
                            "times": [0.0, 0.5, 1.0],
                            "values": [q0, q1, q0],
                        },
                    ],
                )
        elif motion["type"] == "joystick":
            # 1. Click (L3 / R3 press down along -Z: 33% depth = -0.058 units)
            p_click = [p0[0], p0[1], round(p0[2] - 0.058, 4)]
            click_label = "L3" if "Left" in part_name else "R3"
            add_animation(
                gltf,
                bin_data,
                f"{part_name}_Click_{click_label}",
                [
                    {
                        "node": node_idx,
                        "path": "translation",
                        "times": [0.0, 0.5, 1.0],
                        "values": [p0, p_click, p0],
                    }
                ],
            )
            # 2. Tilt X (Left -> Right -> Center): 20 deg per axis
            q0 = [0.0, 0.0, 0.0, 1.0]
            q_left = quat_from_axis_angle([0.0, 1.0, 0.0], math.radians(-20.0))
            q_right = quat_from_axis_angle([0.0, 1.0, 0.0], math.radians(20.0))
            add_animation(
                gltf,
                bin_data,
                f"{part_name}_Tilt_X",
                [
                    {
                        "node": node_idx,
                        "path": "rotation",
                        "times": [0.0, 0.25, 0.75, 1.0],
                        "values": [q0, q_left, q_right, q0],
                    }
                ],
            )
            # 3. Tilt Y (Up -> Down -> Center): 20 deg per axis
            q_up = quat_from_axis_angle([1.0, 0.0, 0.0], math.radians(-20.0))
            q_down = quat_from_axis_angle([1.0, 0.0, 0.0], math.radians(20.0))
            add_animation(
                gltf,
                bin_data,
                f"{part_name}_Tilt_Y",
                [
                    {
                        "node": node_idx,
                        "path": "rotation",
                        "times": [0.0, 0.25, 0.75, 1.0],
                        "values": [q0, q_up, q_down, q0],
                    }
                ],
            )

    print(f"Total animations created: {len(gltf['animations'])}")

    # Write High (4K original), Medium (1K), and Low (512px) quality variants
    write_glb(OUTPUT_HIGH_GLB, gltf, bin_data)
    export_rescaled_glb(gltf, bin_data, 1024, OUTPUT_MEDIUM_GLB)
    export_rescaled_glb(gltf, bin_data, 512, OUTPUT_LOW_GLB)


if __name__ == "__main__":
    main()
