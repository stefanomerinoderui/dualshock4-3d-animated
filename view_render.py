#!/usr/bin/env python3
"""
Native Vulkan 3D Renderer for the rigged & animated PlayStation DualShock 4 (.glb).

- Uses QtQuick3D directly on the native Vulkan RHI backend (QSGRendererInterface.GraphicsApi.VulkanRhi)
  — no browser, no HTML/JS, no WebEngine.
- Parses the binary glTF 2.0 (.glb) directly in Python and uploads all 23 mesh nodes,
  PBR textures (BaseColor, MetallicRoughness, Normal, Emissive), and 22 embedded glTF
  AnimationClips directly to Vulkan GPU buffers via QQuick3DGeometry & QQuick3DTextureData.
- Supports all special procedural animations (L2/R2 -31 deg triggers + pitch-black hinge baffle,
  L1/R1 inward press + 4 deg rotation toward the controller face, unified 3.5 deg rocking D-Pad,
  2-finger center-of-pressure tilting Touchpad, 20 deg 2-axis sticks + 33% depth L3/R3 click,
  rim-calibrated -0.19 face buttons, and bezel-aligned PS/Share/Options buttons).
- Supports live Linux DualShock 4 input via /dev/hidraw* (including native 2-finger capacitive
  touchpad reports) or /dev/input/js*, gated behind a top-left "Use Controller: Off / On"
  switch (Off by default).
"""

import argparse
import glob
import io
import json
import math
import os
import select
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtCore import (
    QByteArray,
    QObject,
    QSize,
    Qt,
    QTimer,
    pyqtProperty,
    pyqtSignal,
    pyqtSlot,
)
from PyQt6.QtGui import QGuiApplication, QQuaternion, QVector3D
from PyQt6.QtQml import QQmlApplicationEngine
from PyQt6.QtQuick import QQuickWindow, QSGRendererInterface
from PyQt6.QtQuick3D import QQuick3DGeometry, QQuick3DTextureData

PROJECT_DIR = Path(__file__).resolve().parent

QUALITY_FILES = {
    "low": PROJECT_DIR / "model" / "Dualshock_4_animated_low.glb",
    "medium": PROJECT_DIR / "model" / "Dualshock_4_animated_medium.glb",
    "high": PROJECT_DIR / "model" / "Dualshock_4_animated.glb",
}

DTYPE_MAP = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
NUM_COMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

# Active leaf nodes in the rigged GLB (skipping the 4 unsplit legacy meshes)
RENDER_NODE_NAMES = [
    "Front",
    "Back",
    "Headphone_jack",
    "Screws_USB",
    "Touchpad",
    "Stick_Left",
    "Stick_Right",
    "DPad",
    "Button_Cross",
    "Button_Circle",
    "Button_Square",
    "Button_Triangle",
    "Button_PS",
    "Button_Share",
    "Button_Options",
    "Trigger_Divider_L",
    "Trigger_Divider_R",
    "Bumper_L1",
    "Bumper_R1",
    "Trigger_L2",
    "Trigger_R2",
    "Trigger_Hinge_L",
    "Trigger_Hinge_R",
]

# Motion constants matching js/animations.js & build_animated_model.py
BUTTON_TRANSLATIONS = {
    "Button_Cross": (0.0, 0.0, -0.19),
    "Button_Circle": (0.0, 0.0, -0.19),
    "Button_Square": (0.0, 0.0, -0.19),
    "Button_Triangle": (0.0, 0.0, -0.19),
    "Button_PS": (0.0, 0.025, -0.085),
    "Button_Share": (0.0, 0.011, -0.08),
    "Button_Options": (0.0, 0.011, -0.08),
    "Bumper_L1": (0.0, -0.22, 0.0),
    "Bumper_R1": (0.0, -0.22, 0.0),
}

MAX_BUMPER_ANGLE_DEG = 4.0
MAX_TRIGGER_ANGLE_DEG = -31.0
MAX_DPAD_TILT_DEG = 3.5
DPAD_SHIFT_XY = 0.03
DPAD_PRESS_DZ = -0.04
MAX_STICK_TILT_DEG = 20.0
STICK_CLICK_DZ = -0.058
TOUCHPAD_CLICK_DZ = -0.06
MAX_TOUCHPAD_TILT_DEG = 0.7

DEMO_ORDER = [
    "Button_Cross",
    "Button_Circle",
    "Button_Triangle",
    "Button_Square",
    "DPad_Up",
    "DPad_Right",
    "DPad_Down",
    "DPad_Left",
    "Bumper_L1",
    "Bumper_R1",
    "Button_Share",
    "Button_PS",
    "Button_Options",
    "Touchpad_Click",
    "Stick_Left_Click",
    "Stick_Right_Click",
]

INITIAL_INPUT_STATE = {
    "Button_Cross": 0.0,
    "Button_Circle": 0.0,
    "Button_Square": 0.0,
    "Button_Triangle": 0.0,
    "DPad_Up": 0.0,
    "DPad_Down": 0.0,
    "DPad_Left": 0.0,
    "DPad_Right": 0.0,
    "Button_Share": 0.0,
    "Button_PS": 0.0,
    "Button_Options": 0.0,
    "Bumper_L1": 0.0,
    "Bumper_R1": 0.0,
    "Trigger_L2": 0.0,
    "Trigger_R2": 0.0,
    "Stick_Left_Click": 0.0,
    "Stick_Right_Click": 0.0,
    "Stick_Left_X": 0.0,
    "Stick_Left_Y": 0.0,
    "Stick_Right_X": 0.0,
    "Stick_Right_Y": 0.0,
    "Touchpad_Click": 0.0,
    "Touchpad_F1_Active": 0.0,
    "Touchpad_F1_X": 0.0,
    "Touchpad_F1_Y": 0.0,
    "Touchpad_F2_Active": 0.0,
    "Touchpad_F2_X": 0.0,
    "Touchpad_F2_Y": 0.0,
}


def load_glb(path: Path):
    with open(path, "rb") as f:
        magic, version, _ = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF" and version == 2
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON"
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))
        bin_len, bin_type = struct.unpack("<I4s", f.read(8))
        assert bin_type == b"BIN\x00"
        bin_data = f.read(bin_len)
    return gltf, bin_data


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


def euler_xyz_to_quat(rx_rad: float, ry_rad: float, rz_rad: float) -> QQuaternion:
    """Matches Three.js Euler('XYZ') intrinsic rotation: Q = Qx * Qy * Qz."""
    cx, sx = math.cos(rx_rad * 0.5), math.sin(rx_rad * 0.5)
    cy, sy = math.cos(ry_rad * 0.5), math.sin(ry_rad * 0.5)
    cz, sz = math.cos(rz_rad * 0.5), math.sin(rz_rad * 0.5)

    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * sy * cz
    w = cx * cy * cz - sx * sy * sz
    return QQuaternion(w, x, y, z)


class GLBSceneAssets:
    """Holds QQuick3DGeometry and QQuick3DTextureData objects uploaded to Vulkan."""

    def __init__(self):
        self.geometries = {}
        self.textures = {}
        self.rest_pos = {}
        self.rest_quat = {}
        self.clips = []

        # Pre-allocate persistent QQuick3DGeometry and QQuick3DTextureData instances
        # so hot-swapping quality tiers updates Vulkan buffers in-place.
        for name in RENDER_NODE_NAMES:
            self.geometries[name] = QQuick3DGeometry()
        for img_idx in range(21):
            self.textures[img_idx] = QQuick3DTextureData()

    def load_tier(self, glb_path: Path):
        t0 = time.perf_counter()
        gltf, bin_data = load_glb(glb_path)

        # 1. Decode embedded PNG textures into RGBA8 QQuick3DTextureData
        for img_idx, img_info in enumerate(gltf.get("images", [])):
            bv = gltf["bufferViews"][img_info["bufferView"]]
            off = bv.get("byteOffset", 0)
            raw_png = bin_data[off : off + bv["byteLength"]]
            with Image.open(io.BytesIO(raw_png)) as pil_img:
                rgba = np.array(pil_img.convert("RGBA"), dtype=np.uint8)
            h, w, _ = rgba.shape
            tex_obj = self.textures[img_idx]
            tex_obj._buf = QByteArray(rgba.tobytes())
            tex_obj.setSize(QSize(w, h))
            tex_obj.setFormat(QQuick3DTextureData.Format.RGBA8)
            tex_obj.setHasTransparency(False)
            tex_obj.setTextureData(tex_obj._buf)
            tex_obj.update()

        # 2. Map active leaf nodes by name
        node_by_name = {}
        node_by_idx = {}
        for idx, n in enumerate(gltf["nodes"]):
            if "mesh" in n and n.get("name") in self.geometries:
                # Avoid parent group nodes that have the same name as their child mesh node
                node_by_name[n["name"]] = (idx, n)
                node_by_idx[idx] = n["name"]

        # 3. Populate QQuick3DGeometry for each of the 23 rendered mesh nodes
        for name in RENDER_NODE_NAMES:
            idx, n = node_by_name[name]
            t = n.get("translation", [0.0, 0.0, 0.0])
            r = n.get("rotation", [0.0, 0.0, 0.0, 1.0])
            self.rest_pos[name] = (float(t[0]), float(t[1]), float(t[2]))
            self.rest_quat[name] = QQuaternion(
                float(r[3]), float(r[0]), float(r[1]), float(r[2])
            )

            mesh = gltf["meshes"][n["mesh"]]
            prim = mesh["primitives"][0]
            attrs = prim["attributes"]

            pos = read_accessor(gltf, bin_data, attrs["POSITION"]).astype(np.float32)
            norm = read_accessor(gltf, bin_data, attrs["NORMAL"]).astype(np.float32)
            tan = read_accessor(gltf, bin_data, attrs["TANGENT"]).astype(np.float32)
            uv = read_accessor(gltf, bin_data, attrs["TEXCOORD_0"]).astype(np.float32)
            indices = read_accessor(gltf, bin_data, prim["indices"])

            # Interleave 12 float32s (48 bytes) per vertex: pos(3), norm(3), tan(4), uv(2)
            v_interleaved = np.hstack([pos, norm, tan, uv]).astype(np.float32)
            p_min = pos.min(axis=0)
            p_max = pos.max(axis=0)

            geom = self.geometries[name]
            geom.clear()
            geom._vbuf = QByteArray(v_interleaved.tobytes())
            geom._ibuf = QByteArray(indices.tobytes())
            geom.setVertexData(geom._vbuf)
            geom.setIndexData(geom._ibuf)
            geom.setStride(48)
            geom.setBounds(
                QVector3D(float(p_min[0]), float(p_min[1]), float(p_min[2])),
                QVector3D(float(p_max[0]), float(p_max[1]), float(p_max[2])),
            )
            geom.setPrimitiveType(QQuick3DGeometry.PrimitiveType.Triangles)
            geom.addAttribute(
                QQuick3DGeometry.Attribute.Semantic.PositionSemantic,
                0,
                QQuick3DGeometry.Attribute.ComponentType.F32Type,
            )
            geom.addAttribute(
                QQuick3DGeometry.Attribute.Semantic.NormalSemantic,
                12,
                QQuick3DGeometry.Attribute.ComponentType.F32Type,
            )
            geom.addAttribute(
                QQuick3DGeometry.Attribute.Semantic.TangentSemantic,
                24,
                QQuick3DGeometry.Attribute.ComponentType.F32Type,
            )
            geom.addAttribute(
                QQuick3DGeometry.Attribute.Semantic.TexCoordSemantic,
                40,
                QQuick3DGeometry.Attribute.ComponentType.F32Type,
            )
            idx_type = (
                QQuick3DGeometry.Attribute.ComponentType.U32Type
                if indices.dtype == np.uint32
                else QQuick3DGeometry.Attribute.ComponentType.U16Type
            )
            geom.addAttribute(
                QQuick3DGeometry.Attribute.Semantic.IndexSemantic,
                0,
                idx_type,
            )
            geom.update()

        # 4. Parse embedded glTF AnimationClips
        self.clips = []
        for anim in gltf.get("animations", []):
            channels = []
            max_t = 0.0
            for ch in anim.get("channels", []):
                target_node_idx = ch["target"]["node"]
                target_name = node_by_idx.get(target_node_idx)
                if not target_name:
                    continue
                sampler = anim["samplers"][ch["sampler"]]
                times = read_accessor(gltf, bin_data, sampler["input"]).astype(
                    np.float32
                )
                vals = read_accessor(gltf, bin_data, sampler["output"]).astype(
                    np.float32
                )
                if len(times) > 0:
                    max_t = max(max_t, float(times[-1]))
                channels.append(
                    {
                        "node_name": target_name,
                        "path": ch["target"]["path"],
                        "times": times,
                        "values": vals,
                    }
                )
            self.clips.append(
                {
                    "name": anim.get("name", f"Clip_{len(self.clips)}"),
                    "duration": max_t,
                    "channels": channels,
                }
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[Vulkan Loader] Loaded {glb_path.name} ({len(self.geometries)} meshes, "
            f"{len(self.textures)} textures, {len(self.clips)} animations) in {dt_ms:.0f} ms"
        )


class LinuxControllerPoller:
    """
    Non-blocking Linux DualShock 4 reader supporting:
    1. /dev/hidraw* (Sony 0x054c:0x05c4 / 0x09cc / 0x0ba0) with full 2-finger capacitive touchpad
    2. /dev/input/js* fallback (standard Linux Joystick API)
    """

    def __init__(self):
        self.hidraw_fd = None
        self.hidraw_path = None
        self.js_fd = None
        self.js_path = None
        self.device_name = "No controller connected"
        self.mode = "none"  # "hidraw" | "js" | "none"
        self._last_scan = 0.0
        self.js_axes = {}
        self.js_buttons = {}

    def scan_devices(self):
        now = time.monotonic()
        if now - self._last_scan < 1.5:
            return
        self._last_scan = now

        # Check if currently open device still exists
        if self.hidraw_fd is not None:
            if not os.path.exists(self.hidraw_path):
                self._close_all()
            else:
                return
        if self.js_fd is not None:
            if not os.path.exists(self.js_path):
                self._close_all()
            else:
                return

        # 1. Look for Sony DualShock 4 on /sys/class/hidraw/hidraw*
        for sys_path in sorted(glob.glob("/sys/class/hidraw/hidraw*")):
            uevent_file = os.path.join(sys_path, "device", "uevent")
            if not os.path.exists(uevent_file):
                continue
            try:
                with open(uevent_file, "r", encoding="utf-8", errors="ignore") as f:
                    uevent = f.read()
                if "0000054C" in uevent.upper():
                    dev_node = "/dev/" + os.path.basename(sys_path)
                    fd = os.open(dev_node, os.O_RDONLY | os.O_NONBLOCK)
                    name = "DualShock 4"
                    for line in uevent.splitlines():
                        if line.startswith("HID_NAME="):
                            name = line.split("=", 1)[1].strip()
                    self.hidraw_fd = fd
                    self.hidraw_path = dev_node
                    self.device_name = f"HIDRAW: {name}"
                    self.mode = "hidraw"
                    return
            except OSError:
                continue

        # 2. Fallback: look for /dev/input/js* (skipping virtual mouse devices)
        for sys_path in sorted(glob.glob("/sys/class/input/js*")):
            name_file = os.path.join(sys_path, "device", "name")
            name = "Gamepad"
            if os.path.exists(name_file):
                try:
                    with open(name_file, "r", encoding="utf-8", errors="ignore") as f:
                        name = f.read().strip()
                except OSError:
                    pass
            if "mouse" in name.lower():
                continue
            dev_node = "/dev/input/" + os.path.basename(sys_path)
            try:
                fd = os.open(dev_node, os.O_RDONLY | os.O_NONBLOCK)
                self.js_fd = fd
                self.js_path = dev_node
                self.device_name = f"JoyDev: {name}"
                self.mode = "js"
                self.js_axes.clear()
                self.js_buttons.clear()
                return
            except OSError:
                continue

        self.mode = "none"
        self.device_name = "No controller connected"

    def _close_all(self):
        if self.hidraw_fd is not None:
            try:
                os.close(self.hidraw_fd)
            except OSError:
                pass
            self.hidraw_fd = None
            self.hidraw_path = None
        if self.js_fd is not None:
            try:
                os.close(self.js_fd)
            except OSError:
                pass
            self.js_fd = None
            self.js_path = None
        self.mode = "none"
        self.device_name = "No controller connected"

    @staticmethod
    def _norm_byte_axis(bval: int, deadzone: float = 0.04) -> float:
        norm = (bval - 128) / 127.5
        clamped = max(-1.0, min(1.0, norm))
        return 0.0 if abs(clamped) < deadzone else clamped

    def poll(self, target_state: dict, apply_inputs: bool) -> bool:
        self.scan_devices()
        updated = False

        if self.hidraw_fd is not None:
            latest_report = None
            try:
                while True:
                    r, _, _ = select.select([self.hidraw_fd], [], [], 0)
                    if not r:
                        break
                    data = os.read(self.hidraw_fd, 128)
                    if not data:
                        self._close_all()
                        break
                    latest_report = data
            except BlockingIOError:
                pass
            except OSError:
                self._close_all()

            if latest_report and apply_inputs:
                self._parse_ds4_hid_report(latest_report, target_state)
                updated = True

        elif self.js_fd is not None:
            got_event = False
            try:
                while True:
                    r, _, _ = select.select([self.js_fd], [], [], 0)
                    if not r:
                        break
                    pkt = os.read(self.js_fd, 8)
                    if not pkt or len(pkt) < 8:
                        self._close_all()
                        break
                    _, val, ev_type, num = struct.unpack("<IhBB", pkt)
                    real_type = ev_type & ~0x80
                    if real_type == 1:  # JS_EVENT_BUTTON
                        self.js_buttons[num] = 1.0 if val else 0.0
                        got_event = True
                    elif real_type == 2:  # JS_EVENT_AXIS
                        norm = max(-1.0, min(1.0, val / 32767.0))
                        self.js_axes[num] = 0.0 if abs(norm) < 0.04 else norm
                        got_event = True
            except BlockingIOError:
                pass
            except OSError:
                self._close_all()

            if got_event and apply_inputs:
                self._apply_js_state(target_state)
                updated = True

        return updated

    def _parse_ds4_hid_report(self, buf: bytes, target_state: dict):
        report_id = buf[0]
        if report_id == 0x01:
            base = 1
        elif 0x11 <= report_id <= 0x19:
            base = 3
        else:
            return
        if len(buf) < base + 9:
            return

        lx, ly, rx, ry, b0, b1, b2, l2, r2 = struct.unpack_from("9B", buf, base)
        target_state["Stick_Left_X"] = self._norm_byte_axis(lx)
        target_state["Stick_Left_Y"] = -self._norm_byte_axis(ly)
        target_state["Stick_Right_X"] = self._norm_byte_axis(rx)
        target_state["Stick_Right_Y"] = -self._norm_byte_axis(ry)

        hat = b0 & 0x0F
        target_state["DPad_Up"] = 1.0 if hat in (0, 1, 7) else 0.0
        target_state["DPad_Right"] = 1.0 if hat in (1, 2, 3) else 0.0
        target_state["DPad_Down"] = 1.0 if hat in (3, 4, 5) else 0.0
        target_state["DPad_Left"] = 1.0 if hat in (5, 6, 7) else 0.0

        target_state["Button_Square"] = 1.0 if (b0 & 0x10) else 0.0
        target_state["Button_Cross"] = 1.0 if (b0 & 0x20) else 0.0
        target_state["Button_Circle"] = 1.0 if (b0 & 0x40) else 0.0
        target_state["Button_Triangle"] = 1.0 if (b0 & 0x80) else 0.0

        target_state["Bumper_L1"] = 1.0 if (b1 & 0x01) else 0.0
        target_state["Bumper_R1"] = 1.0 if (b1 & 0x02) else 0.0
        target_state["Button_Share"] = 1.0 if (b1 & 0x10) else 0.0
        target_state["Button_Options"] = 1.0 if (b1 & 0x20) else 0.0
        target_state["Stick_Left_Click"] = 1.0 if (b1 & 0x40) else 0.0
        target_state["Stick_Right_Click"] = 1.0 if (b1 & 0x80) else 0.0

        target_state["Button_PS"] = 1.0 if (b2 & 0x01) else 0.0
        target_state["Touchpad_Click"] = 1.0 if (b2 & 0x02) else 0.0

        target_state["Trigger_L2"] = l2 / 255.0
        target_state["Trigger_R2"] = r2 / 255.0

        # 2-finger capacitive touchpad coordinates (1920 x 942)
        if len(buf) >= base + 38:
            f1_status = buf[base + 34]
            if (f1_status & 0x80) == 0:
                b1_x_low = buf[base + 35]
                b1_xy = buf[base + 36]
                b1_y_high = buf[base + 37]
                raw_x1 = b1_x_low | ((b1_xy & 0x0F) << 8)
                raw_y1 = (b1_xy >> 4) | (b1_y_high << 4)
                target_state["Touchpad_F1_Active"] = 1.0
                target_state["Touchpad_F1_X"] = max(
                    -1.0, min(1.0, (raw_x1 / 1919.0) * 2.0 - 1.0)
                )
                target_state["Touchpad_F1_Y"] = max(
                    -1.0, min(1.0, 1.0 - (raw_y1 / 941.0) * 2.0)
                )
            else:
                target_state["Touchpad_F1_Active"] = 0.0

            if len(buf) >= base + 42:
                f2_status = buf[base + 38]
                if (f2_status & 0x80) == 0:
                    b2_x_low = buf[base + 39]
                    b2_xy = buf[base + 40]
                    b2_y_high = buf[base + 41]
                    raw_x2 = b2_x_low | ((b2_xy & 0x0F) << 8)
                    raw_y2 = (b2_xy >> 4) | (b2_y_high << 4)
                    target_state["Touchpad_F2_Active"] = 1.0
                    target_state["Touchpad_F2_X"] = max(
                        -1.0, min(1.0, (raw_x2 / 1919.0) * 2.0 - 1.0)
                    )
                    target_state["Touchpad_F2_Y"] = max(
                        -1.0, min(1.0, 1.0 - (raw_y2 / 941.0) * 2.0)
                    )
                else:
                    target_state["Touchpad_F2_Active"] = 0.0

    def _apply_js_state(self, target_state: dict):
        b = self.js_buttons
        a = self.js_axes
        # Linux hid-playstation / hid-sony mapping
        target_state["Button_Cross"] = b.get(0, 0.0)
        target_state["Button_Circle"] = b.get(1, 0.0)
        target_state["Button_Triangle"] = b.get(2, 0.0)
        target_state["Button_Square"] = b.get(3, 0.0)
        target_state["Bumper_L1"] = b.get(4, 0.0)
        target_state["Bumper_R1"] = b.get(5, 0.0)
        target_state["Button_Share"] = b.get(8, 0.0)
        target_state["Button_Options"] = b.get(9, 0.0)
        target_state["Button_PS"] = b.get(10, 0.0)
        target_state["Stick_Left_Click"] = b.get(11, 0.0)
        target_state["Stick_Right_Click"] = b.get(12, 0.0)
        target_state["Touchpad_Click"] = b.get(13, 0.0)

        target_state["Stick_Left_X"] = a.get(0, 0.0)
        target_state["Stick_Left_Y"] = -a.get(1, 0.0)
        if 2 in a:
            target_state["Trigger_L2"] = (a.get(2, -1.0) + 1.0) * 0.5
        target_state["Stick_Right_X"] = a.get(3, 0.0)
        target_state["Stick_Right_Y"] = -a.get(4, 0.0)
        if 5 in a:
            target_state["Trigger_R2"] = (a.get(5, -1.0) + 1.0) * 0.5

        hat_x = a.get(6, 0.0)
        hat_y = a.get(7, 0.0)
        target_state["DPad_Left"] = 1.0 if hat_x < -0.5 else 0.0
        target_state["DPad_Right"] = 1.0 if hat_x > 0.5 else 0.0
        target_state["DPad_Up"] = 1.0 if hat_y < -0.5 else 0.0
        target_state["DPad_Down"] = 1.0 if hat_y > 0.5 else 0.0


class DS4VulkanController(QObject):
    """Bridge between Python procedural/glTF animation engine and the Vulkan QQuick3D scene."""

    stateChanged = pyqtSignal()
    statusChanged = pyqtSignal()
    qualityChanged = pyqtSignal()
    clipsChanged = pyqtSignal()

    def __init__(self, assets: GLBSceneAssets, initial_quality: str = "low"):
        super().__init__()
        self.assets = assets
        self._quality = initial_quality
        self.input_state = dict(INITIAL_INPUT_STATE)
        self.target_state = dict(INITIAL_INPUT_STATE)
        self.scene_nodes = {}

        self.demo_active = False
        self.use_controller = False  # Off by default when controller is detected
        self.active_clip = None
        self.active_clip_time = 0.0

        self.poller = LinuxControllerPoller()
        self._last_device_status = ""
        self._start_time = time.perf_counter()
        self._last_frame_time = self._start_time

        self.timer = QTimer(self)
        self.timer.setInterval(16)  # ~60 FPS animation tick
        self.timer.timeout.connect(self._tick)

    def bind_qml_nodes(self, root_obj: QObject):
        for name in RENDER_NODE_NAMES:
            node = root_obj.findChild(QObject, f"node_{name}")
            if node is not None:
                self.scene_nodes[name] = node
        self._apply_rest_transforms()
        self.timer.start()

    def _apply_rest_transforms(self):
        for name, node in self.scene_nodes.items():
            rx, ry, rz = self.assets.rest_pos.get(name, (0.0, 0.0, 0.0))
            rq = self.assets.rest_quat.get(name, QQuaternion())
            node.setProperty("position", QVector3D(rx, ry, rz))
            node.setProperty("rotation", rq)

    @pyqtProperty(str, notify=qualityChanged)
    def currentQuality(self) -> str:
        return self._quality

    @pyqtProperty(str, notify=statusChanged)
    def controllerStatus(self) -> str:
        return self.poller.device_name

    @pyqtProperty(str, notify=statusChanged)
    def controllerMode(self) -> str:
        return self.poller.mode

    @pyqtProperty(bool, notify=statusChanged)
    def useController(self) -> bool:
        return self.use_controller

    @pyqtProperty(bool, notify=stateChanged)
    def demoActive(self) -> bool:
        return self.demo_active

    @pyqtProperty(list, notify=clipsChanged)
    def clipNames(self) -> list:
        return [f"{c['name']} ({c['duration']:.1f}s)" for c in self.assets.clips]

    @pyqtSlot(str)
    def setQuality(self, tier: str):
        tier = tier.lower()
        if tier not in QUALITY_FILES or tier == self._quality:
            return
        self._quality = tier
        self.active_clip = None
        self.assets.load_tier(QUALITY_FILES[tier])
        self._update_procedural(0.1)
        self.qualityChanged.emit()
        self.clipsChanged.emit()

    @pyqtSlot(bool)
    def setUseController(self, enabled: bool):
        self.use_controller = bool(enabled)
        if self.use_controller:
            self.active_clip = None
            self.demo_active = False
        elif not self.demo_active and self.active_clip is None:
            for k in self.target_state:
                self.target_state[k] = 0.0
        self.statusChanged.emit()
        self.stateChanged.emit()

    @pyqtSlot(str, float)
    def setInput(self, key: str, val: float):
        if key in self.target_state:
            self.active_clip = None
            self.target_state[key] = float(val)
            self.stateChanged.emit()

    @pyqtSlot(str, result=float)
    def getInput(self, key: str) -> float:
        return float(self.target_state.get(key, 0.0))

    @pyqtSlot()
    def toggleFinger1(self):
        self.active_clip = None
        self.target_state["Touchpad_F1_Active"] = (
            0.0 if self.target_state["Touchpad_F1_Active"] > 0.5 else 1.0
        )
        self.stateChanged.emit()

    @pyqtSlot()
    def toggleFinger2(self):
        self.active_clip = None
        self.target_state["Touchpad_F2_Active"] = (
            0.0 if self.target_state["Touchpad_F2_Active"] > 0.5 else 1.0
        )
        self.stateChanged.emit()

    @pyqtSlot()
    def toggleDemo(self):
        self.active_clip = None
        self.demo_active = not self.demo_active
        if not self.demo_active:
            for k in self.target_state:
                self.target_state[k] = 0.0
        self.stateChanged.emit()

    @pyqtSlot()
    def resetAll(self):
        self.demo_active = False
        self.active_clip = None
        for k in self.target_state:
            self.target_state[k] = 0.0
        self._apply_rest_transforms()
        self.stateChanged.emit()

    @pyqtSlot(int)
    def playClip(self, idx: int):
        if 0 <= idx < len(self.assets.clips):
            self.demo_active = False
            self._apply_rest_transforms()
            self.active_clip = self.assets.clips[idx]
            self.active_clip_time = 0.0
            self.stateChanged.emit()

    @pyqtSlot(str, float, float, float, bool)
    def handle3DPick(
        self, obj_name: str, sx: float, sy: float, sz: float, shift_held: bool
    ):
        if not obj_name.startswith("node_"):
            return
        part = obj_name[5:]
        self.active_clip = None
        if part in self.target_state:
            self.target_state[part] = 1.0
        elif part == "DPad":
            dx = sx - (-9.608)
            dy = sy - 12.933
            if abs(dx) > abs(dy):
                key = "DPad_Right" if dx > 0 else "DPad_Left"
            else:
                key = "DPad_Up" if dy > 0 else "DPad_Down"
            self.target_state[key] = 1.0
        elif part == "Stick_Left":
            self.target_state["Stick_Left_Click"] = 1.0
        elif part == "Stick_Right":
            self.target_state["Stick_Right_Click"] = 1.0
        elif part == "Touchpad":
            self.target_state["Touchpad_Click"] = 1.0
            nx = max(-1.0, min(1.0, sx / 5.0))
            ny = max(-1.0, min(1.0, (sy - 14.701) / 2.8))
            if shift_held:
                self.target_state["Touchpad_F2_Active"] = 1.0
                self.target_state["Touchpad_F2_X"] = nx
                self.target_state["Touchpad_F2_Y"] = ny
            else:
                self.target_state["Touchpad_F1_Active"] = 1.0
                self.target_state["Touchpad_F1_X"] = nx
                self.target_state["Touchpad_F1_Y"] = ny
        self.stateChanged.emit()

    @pyqtSlot()
    def release3DPick(self):
        for k in (
            "Button_Cross",
            "Button_Circle",
            "Button_Square",
            "Button_Triangle",
            "Button_PS",
            "Button_Share",
            "Button_Options",
            "Bumper_L1",
            "Bumper_R1",
            "DPad_Up",
            "DPad_Down",
            "DPad_Left",
            "DPad_Right",
            "Stick_Left_Click",
            "Stick_Right_Click",
            "Touchpad_Click",
            "Touchpad_F1_Active",
            "Touchpad_F2_Active",
        ):
            self.target_state[k] = 0.0
        self.stateChanged.emit()

    def _tick(self):
        now = time.perf_counter()
        dt = min(now - self._last_frame_time, 0.1)
        self._last_frame_time = now
        elapsed = now - self._start_time

        # Poll Linux gamepad / hidraw
        can_apply_hw = (
            self.use_controller and not self.demo_active and self.active_clip is None
        )
        hw_updated = self.poller.poll(self.target_state, apply_inputs=can_apply_hw)
        if self.poller.device_name != self._last_device_status:
            self._last_device_status = self.poller.device_name
            self.statusChanged.emit()
        if hw_updated:
            self.stateChanged.emit()

        # Auto-demo wave update
        if self.demo_active:
            self._update_demo_state(elapsed)
            self.stateChanged.emit()

        # Embedded glTF AnimationClip playback
        if self.active_clip is not None:
            self.active_clip_time += dt
            if self.active_clip_time >= self.active_clip["duration"]:
                self.active_clip = None
                self._apply_rest_transforms()
            else:
                self._evaluate_active_clip(self.active_clip_time)
            return

        self._update_procedural(dt)

    def _update_demo_state(self, elapsed: float):
        idx = int(math.floor(elapsed * 2.5)) % len(DEMO_ORDER)
        phase = (elapsed * 2.5) % 1.0
        pulse = math.sin(phase * math.pi)
        for i, key in enumerate(DEMO_ORDER):
            self.target_state[key] = pulse if i == idx else 0.0

        tp_active = self.target_state["Touchpad_Click"] > 0.05
        self.target_state["Touchpad_F1_Active"] = 1.0 if tp_active else 0.0
        self.target_state["Touchpad_F1_X"] = math.sin(elapsed * 3.0) * 0.85
        self.target_state["Touchpad_F1_Y"] = math.cos(elapsed * 2.3) * 0.85
        self.target_state["Touchpad_F2_Active"] = (
            1.0 if (tp_active and phase > 0.45) else 0.0
        )
        self.target_state["Touchpad_F2_X"] = -math.sin(elapsed * 2.4) * 0.75
        self.target_state["Touchpad_F2_Y"] = -math.cos(elapsed * 2.8) * 0.75

        self.target_state["Trigger_L2"] = 0.5 + 0.5 * math.sin(elapsed * 2.2)
        self.target_state["Trigger_R2"] = 0.5 + 0.5 * math.cos(elapsed * 2.2)
        self.target_state["Stick_Left_X"] = math.cos(elapsed * 2.0) * 0.85
        self.target_state["Stick_Left_Y"] = math.sin(elapsed * 2.0) * 0.85
        self.target_state["Stick_Right_X"] = math.sin(elapsed * 1.7) * 0.85
        self.target_state["Stick_Right_Y"] = math.cos(elapsed * 1.7) * 0.85

    def _evaluate_active_clip(self, t: float):
        for ch in self.active_clip["channels"]:
            node = self.scene_nodes.get(ch["node_name"])
            if node is None:
                continue
            times = ch["times"]
            vals = ch["values"]
            idx = int(np.searchsorted(times, t, side="right")) - 1
            idx = max(0, min(idx, len(times) - 2))
            t0, t1 = float(times[idx]), float(times[idx + 1])
            alpha = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            v = (1.0 - alpha) * vals[idx] + alpha * vals[idx + 1]
            if ch["path"] == "translation":
                node.setProperty(
                    "position", QVector3D(float(v[0]), float(v[1]), float(v[2]))
                )
            elif ch["path"] == "rotation":
                q = QQuaternion(
                    float(v[3]), float(v[0]), float(v[1]), float(v[2])
                ).normalized()
                node.setProperty("rotation", q)

    def _update_procedural(self, dt: float):
        lerp_alpha = 1.0 - math.exp(-22.0 * dt)
        for k in self.input_state:
            self.input_state[k] += (
                self.target_state[k] - self.input_state[k]
            ) * lerp_alpha

        # 1. Face buttons, system buttons, and L1/R1 bumper translations
        for name, (dx, dy, dz) in BUTTON_TRANSLATIONS.items():
            node = self.scene_nodes.get(name)
            rpos = self.assets.rest_pos.get(name)
            if node and rpos:
                v = self.input_state[name]
                node.setProperty(
                    "position",
                    QVector3D(rpos[0] + dx * v, rpos[1] + dy * v, rpos[2] + dz * v),
                )

        # 2. L1 / R1 bumper rotation (+4.0 deg around +X toward the face of the controller)
        for bname in ("Bumper_L1", "Bumper_R1"):
            node = self.scene_nodes.get(bname)
            if node:
                v = self.input_state[bname]
                q = euler_xyz_to_quat(math.radians(MAX_BUMPER_ANGLE_DEG * v), 0.0, 0.0)
                node.setProperty("rotation", q)

        # 3. Unified D-Pad rocking & micro-shift
        dpad_node = self.scene_nodes.get("DPad")
        dpad_rpos = self.assets.rest_pos.get("DPad")
        if dpad_node and dpad_rpos:
            dpad_x = self.input_state["DPad_Right"] - self.input_state["DPad_Left"]
            dpad_y = self.input_state["DPad_Up"] - self.input_state["DPad_Down"]
            dpad_press = min(1.0, math.hypot(dpad_x, dpad_y))
            dpad_node.setProperty(
                "position",
                QVector3D(
                    dpad_rpos[0] + dpad_x * DPAD_SHIFT_XY,
                    dpad_rpos[1] + dpad_y * DPAD_SHIFT_XY,
                    dpad_rpos[2] + DPAD_PRESS_DZ * dpad_press,
                ),
            )
            max_dpad_rad = math.radians(MAX_DPAD_TILT_DEG)
            q_dpad = euler_xyz_to_quat(
                -dpad_y * max_dpad_rad, dpad_x * max_dpad_rad, 0.0
            )
            dpad_node.setProperty("rotation", q_dpad)

        # 4. L2 / R2 triggers (-31 deg around +X)
        for tname in ("Trigger_L2", "Trigger_R2"):
            node = self.scene_nodes.get(tname)
            if node:
                v = self.input_state[tname]
                q = euler_xyz_to_quat(math.radians(MAX_TRIGGER_ANGLE_DEG * v), 0.0, 0.0)
                node.setProperty("rotation", q)

        # 5. Touchpad press + 2-finger center-of-pressure tilt
        tp_node = self.scene_nodes.get("Touchpad")
        tp_rpos = self.assets.rest_pos.get("Touchpad")
        if tp_node and tp_rpos:
            press_val = self.input_state["Touchpad_Click"]
            w1 = self.input_state["Touchpad_F1_Active"]
            w2 = self.input_state["Touchpad_F2_Active"]
            w_sum = w1 + w2
            touch_presence = min(1.0, w_sum)
            eff_x = (
                (
                    w1 * self.input_state["Touchpad_F1_X"]
                    + w2 * self.input_state["Touchpad_F2_X"]
                )
                / w_sum
                if w_sum > 1e-4
                else 0.0
            )
            eff_y = (
                (
                    w1 * self.input_state["Touchpad_F1_Y"]
                    + w2 * self.input_state["Touchpad_F2_Y"]
                )
                / w_sum
                if w_sum > 1e-4
                else 0.0
            )
            touch_weight = touch_presence * press_val
            tp_node.setProperty(
                "position",
                QVector3D(
                    tp_rpos[0], tp_rpos[1], tp_rpos[2] + TOUCHPAD_CLICK_DZ * press_val
                ),
            )
            max_tp_rad = math.radians(MAX_TOUCHPAD_TILT_DEG)
            q_tp = euler_xyz_to_quat(
                -eff_y * max_tp_rad * touch_weight,
                eff_x * max_tp_rad * touch_weight,
                0.0,
            )
            tp_node.setProperty("rotation", q_tp)

        # 6. Left & Right analog sticks (20 deg tilt + 33% depth L3/R3 click)
        max_stick_rad = math.radians(MAX_STICK_TILT_DEG)
        for sname, xk, yk, ck in (
            ("Stick_Left", "Stick_Left_X", "Stick_Left_Y", "Stick_Left_Click"),
            ("Stick_Right", "Stick_Right_X", "Stick_Right_Y", "Stick_Right_Click"),
        ):
            node = self.scene_nodes.get(sname)
            rpos = self.assets.rest_pos.get(sname)
            if node and rpos:
                xv = self.input_state[xk]
                yv = self.input_state[yk]
                cv = self.input_state[ck]
                node.setProperty(
                    "position",
                    QVector3D(rpos[0], rpos[1], rpos[2] + STICK_CLICK_DZ * cv),
                )
                q_stick = euler_xyz_to_quat(
                    -yv * max_stick_rad, xv * max_stick_rad, 0.0
                )
                node.setProperty("rotation", q_stick)


QML_SOURCE = """
import QtQuick
import QtQuick.Window
import QtQuick3D

Window {
    id: win
    width: 1440
    height: 900
    visible: true
    color: "#0b0f19"
    title: "DualShock 4 — Native Vulkan 3D Renderer"

    // Orbit camera state
    property vector3d camTarget: Qt.vector3d(0.0, 10.5, 0.0)
    property real camYaw: 0.0
    property real camPitch: -2.0
    property real camDist: 34.0

    function setCameraPreset(preset) {
        if (preset === "front") {
            camTarget = Qt.vector3d(0.0, 10.5, 0.0);
            camYaw = 0.0; camPitch = -2.0; camDist = 34.0;
        } else if (preset === "top") {
            camTarget = Qt.vector3d(0.0, 13.0, 0.0);
            camYaw = 0.0; camPitch = -67.0; camDist = 21.0;
        } else if (preset === "back") {
            camTarget = Qt.vector3d(0.0, 13.0, -1.0);
            camYaw = 180.0; camPitch = -20.0; camDist = 27.0;
        } else if (preset === "side") {
            camTarget = Qt.vector3d(-4.0, 13.0, 0.0);
            camYaw = -81.0; camPitch = -5.0; camDist = 27.0;
        }
    }

    View3D {
        id: view3d
        anchors.fill: parent

        environment: SceneEnvironment {
            clearColor: "#0d1322"
            backgroundMode: SceneEnvironment.Color
            antialiasingMode: SceneEnvironment.MSAA
            antialiasingQuality: SceneEnvironment.High
            tonemapMode: SceneEnvironment.TonemapModeAces
        }

        // Orbit Camera Rig
        Node {
            id: camPivot
            position: win.camTarget
            eulerRotation: Qt.vector3d(win.camPitch, win.camYaw, 0.0)

            PerspectiveCamera {
                id: camera
                position: Qt.vector3d(0.0, 0.0, win.camDist)
                fieldOfView: 38.0
                clipNear: 0.1
                clipFar: 200.0
            }
        }

        // 3-Point + Hemisphere Lighting matching Three.js scene
        DirectionalLight {
            eulerRotation: Qt.vector3d(-42, 32, 0)
            brightness: 2.2
            color: "#ffffff"
            ambientColor: "#334155"
        }
        DirectionalLight {
            eulerRotation: Qt.vector3d(-18, -48, 0)
            brightness: 1.1
            color: "#93c5fd"
        }
        DirectionalLight {
            eulerRotation: Qt.vector3d(-140, 0, 0)
            brightness: 1.5
            color: "#f8fafc"
        }

        // Shared PBR Materials (glTF top-left UV convention matches QQuick3DTextureData directly)
        Node {
            id: materialLibrary

            PrincipledMaterial {
                id: mat0 // MAT_1: Front shell
                baseColorMap: Texture { textureData: tex_0 }
                metalnessMap: Texture { textureData: tex_1 }
                roughnessMap: Texture { textureData: tex_1 }
                metalnessChannel: Material.B
                roughnessChannel: Material.G
                metalness: 1.0
                roughness: 1.0
            }

            PrincipledMaterial {
                id: mat1 // MAT_2: Back shell + lightbar emissive
                baseColorMap: Texture { textureData: tex_2 }
                normalMap: Texture { textureData: tex_4 }
                emissiveMap: Texture { textureData: tex_5 }
                emissiveFactor: Qt.vector3d(1.0, 1.0, 1.0)
                metalness: 0.0
                roughness: 0.42
            }

            PrincipledMaterial {
                id: mat2 // MAT_3: Touchpad
                baseColorMap: Texture { textureData: tex_6 }
                metalnessMap: Texture { textureData: tex_7 }
                roughnessMap: Texture { textureData: tex_7 }
                metalnessChannel: Material.B
                roughnessChannel: Material.G
                metalness: 1.0
                roughness: 1.0
            }

            PrincipledMaterial {
                id: mat3 // MAT_4: Joysticks
                baseColorMap: Texture { textureData: tex_8 }
                metalnessMap: Texture { textureData: tex_9 }
                roughnessMap: Texture { textureData: tex_9 }
                metalnessChannel: Material.B
                roughnessChannel: Material.G
                normalMap: Texture { textureData: tex_10 }
                metalness: 1.0
                roughness: 1.0
            }

            PrincipledMaterial {
                id: mat4 // MAT_5: Face & system buttons + D-Pad
                baseColorMap: Texture { textureData: tex_11 }
                metalnessMap: Texture { textureData: tex_12 }
                roughnessMap: Texture { textureData: tex_12 }
                metalnessChannel: Material.B
                roughnessChannel: Material.G
                metalness: 1.0
                roughness: 1.0
            }

            PrincipledMaterial {
                id: mat5 // MAT_6: Bumpers & Triggers
                baseColorMap: Texture { textureData: tex_13 }
                metalnessMap: Texture { textureData: tex_14 }
                roughnessMap: Texture { textureData: tex_14 }
                metalnessChannel: Material.B
                roughnessChannel: Material.G
                normalMap: Texture { textureData: tex_15 }
                metalness: 1.0
                roughness: 1.0
            }

            PrincipledMaterial {
                id: mat6 // MAT_7: Headphone jack
                baseColorMap: Texture { textureData: tex_16 }
                metalnessMap: Texture { textureData: tex_17 }
                roughnessMap: Texture { textureData: tex_17 }
                metalnessChannel: Material.B
                roughnessChannel: Material.G
                metalness: 0.25
                roughness: 1.0
            }

            PrincipledMaterial {
                id: mat7 // MAT_8: Screws & USB port
                baseColorMap: Texture { textureData: tex_18 }
                metalnessMap: Texture { textureData: tex_19 }
                roughnessMap: Texture { textureData: tex_19 }
                metalnessChannel: Material.B
                roughnessChannel: Material.G
                normalMap: Texture { textureData: tex_20 }
                metalness: 0.35
                roughness: 1.0
            }

            PrincipledMaterial {
                id: mat8 // MAT_Trigger_Hinge: Unlit pitch-black shadow baffle
                lighting: PrincipledMaterial.NoLighting
                baseColor: "#050608"
            }
        }

        // DualShock 4 Scene Graph
        Node {
            id: ds4Root

            Model { objectName: "node_Front"; geometry: geom_Front; materials: [mat0] }
            Model { objectName: "node_Back"; geometry: geom_Back; materials: [mat1] }
            Model { objectName: "node_Headphone_jack"; geometry: geom_Headphone_jack; materials: [mat6] }
            Model { objectName: "node_Screws_USB"; geometry: geom_Screws_USB; materials: [mat7] }

            Model { objectName: "node_Touchpad"; pickable: true; geometry: geom_Touchpad; materials: [mat2] }
            Model { objectName: "node_Stick_Left"; pickable: true; geometry: geom_Stick_Left; materials: [mat3] }
            Model { objectName: "node_Stick_Right"; pickable: true; geometry: geom_Stick_Right; materials: [mat3] }
            Model { objectName: "node_DPad"; pickable: true; geometry: geom_DPad; materials: [mat4] }

            Model { objectName: "node_Button_Cross"; pickable: true; geometry: geom_Button_Cross; materials: [mat4] }
            Model { objectName: "node_Button_Circle"; pickable: true; geometry: geom_Button_Circle; materials: [mat4] }
            Model { objectName: "node_Button_Square"; pickable: true; geometry: geom_Button_Square; materials: [mat4] }
            Model { objectName: "node_Button_Triangle"; pickable: true; geometry: geom_Button_Triangle; materials: [mat4] }
            Model { objectName: "node_Button_PS"; pickable: true; geometry: geom_Button_PS; materials: [mat4] }
            Model { objectName: "node_Button_Share"; pickable: true; geometry: geom_Button_Share; materials: [mat4] }
            Model { objectName: "node_Button_Options"; pickable: true; geometry: geom_Button_Options; materials: [mat4] }

            Model { objectName: "node_Trigger_Divider_L"; geometry: geom_Trigger_Divider_L; materials: [mat5] }
            Model { objectName: "node_Trigger_Divider_R"; geometry: geom_Trigger_Divider_R; materials: [mat5] }
            Model { objectName: "node_Bumper_L1"; pickable: true; geometry: geom_Bumper_L1; materials: [mat5] }
            Model { objectName: "node_Bumper_R1"; pickable: true; geometry: geom_Bumper_R1; materials: [mat5] }
            Model { objectName: "node_Trigger_L2"; pickable: true; geometry: geom_Trigger_L2; materials: [mat5] }
            Model { objectName: "node_Trigger_R2"; pickable: true; geometry: geom_Trigger_R2; materials: [mat5] }
            Model { objectName: "node_Trigger_Hinge_L"; geometry: geom_Trigger_Hinge_L; materials: [mat8] }
            Model { objectName: "node_Trigger_Hinge_R"; geometry: geom_Trigger_Hinge_R; materials: [mat8] }
        }
    }

    // Mouse Orbit / Pan / Zoom + 3D Raycast Button Picking
    MouseArea {
        id: viewportMouse
        anchors.fill: parent
        acceptedButtons: Qt.LeftButton | Qt.RightButton | Qt.MiddleButton
        property real lastX: 0
        property real lastY: 0
        property bool picked3D: false

        onPressed: function(mouse) {
            lastX = mouse.x;
            lastY = mouse.y;
            picked3D = false;
            if (mouse.button === Qt.LeftButton) {
                var hit = view3d.pick(mouse.x, mouse.y);
                if (hit.objectHit && hit.objectHit.objectName !== "") {
                    picked3D = true;
                    var sp = hit.scenePosition;
                    var shiftHeld = (mouse.modifiers & Qt.ShiftModifier) !== 0;
                    ds4.handle3DPick(hit.objectHit.objectName, sp.x, sp.y, sp.z, shiftHeld);
                }
            }
        }

        onPositionChanged: function(mouse) {
            var dx = mouse.x - lastX;
            var dy = mouse.y - lastY;
            lastX = mouse.x;
            lastY = mouse.y;

            if (picked3D) {
                var hit = view3d.pick(mouse.x, mouse.y);
                if (hit.objectHit && hit.objectHit.objectName === "node_Touchpad") {
                    var sp = hit.scenePosition;
                    var shiftHeld = (mouse.modifiers & Qt.ShiftModifier) !== 0;
                    ds4.handle3DPick("node_Touchpad", sp.x, sp.y, sp.z, shiftHeld);
                }
                return;
            }

            if (mouse.buttons & Qt.LeftButton) {
                win.camYaw -= dx * 0.35;
                win.camPitch = Math.max(-89.0, Math.min(89.0, win.camPitch - dy * 0.35));
            } else if (mouse.buttons & (Qt.RightButton | Qt.MiddleButton)) {
                win.camTarget = Qt.vector3d(
                    win.camTarget.x - dx * 0.03,
                    win.camTarget.y + dy * 0.03,
                    win.camTarget.z
                );
            }
        }

        onReleased: function(mouse) {
            if (picked3D) {
                picked3D = false;
                ds4.release3DPick();
            }
        }

        onWheel: function(wheel) {
            var delta = wheel.angleDelta.y / 120.0;
            win.camDist = Math.max(8.0, Math.min(90.0, win.camDist - delta * 2.2));
        }
    }

    // =========================================================================
    // Top-Left HUD: Vulkan Badge, Controller Status, and Use Controller Switch
    // =========================================================================
    Row {
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.margins: 16
        spacing: 10

        Rectangle {
            height: 36
            width: vulkanText.implicitWidth + 24
            radius: 18
            color: "#d9111827"
            border.color: "#3b82f6"
            border.width: 1
            Text {
                id: vulkanText
                anchors.centerIn: parent
                text: "VULKAN RHI"
                color: "#60a5fa"
                font.pixelSize: 12
                font.bold: true
            }
        }

        Rectangle {
            height: 36
            width: statusRow.implicitWidth + 24
            radius: 18
            color: "#d9111827"
            border.color: "#26ffffff"
            border.width: 1
            Row {
                id: statusRow
                anchors.centerIn: parent
                spacing: 8
                Rectangle {
                    width: 10; height: 10; radius: 5
                    anchors.verticalCenter: parent.verticalCenter
                    color: ds4.controllerMode === "hidraw" ? "#38bdf8" : (ds4.controllerMode === "js" ? "#22c55e" : "#ef4444")
                }
                Text {
                    text: ds4.controllerStatus
                    color: "#e2e8f0"
                    font.pixelSize: 12
                    anchors.verticalCenter: parent.verticalCenter
                }
            }
        }

        // Top-Left Switch: "Use Controller: Off / On" (Off by default)
        Rectangle {
            height: 36
            width: switchRow.implicitWidth + 24
            radius: 18
            color: "#d9111827"
            border.color: ds4.useController ? "#3b82f6" : "#26ffffff"
            border.width: 1

            Row {
                id: switchRow
                anchors.centerIn: parent
                spacing: 8

                Rectangle {
                    width: 34; height: 18; radius: 9
                    anchors.verticalCenter: parent.verticalCenter
                    color: ds4.useController ? "#2563eb" : "#334155"
                    border.color: ds4.useController ? "#60a5fa" : "#475569"
                    border.width: 1

                    Rectangle {
                        width: 12; height: 12; radius: 6
                        y: 3
                        x: ds4.useController ? 19 : 3
                        color: ds4.useController ? "#ffffff" : "#cbd5e1"
                        Behavior on x { NumberAnimation { duration: 140 } }
                    }
                }

                Text {
                    text: ds4.useController ? "Use Controller: On" : "Use Controller: Off"
                    color: "#e2e8f0"
                    font.pixelSize: 12
                    font.bold: ds4.useController
                    anchors.verticalCenter: parent.verticalCenter
                }
            }

            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: ds4.setUseController(!ds4.useController)
            }
        }

        // Quality Tier Switcher (Low / Medium / High)
        Rectangle {
            height: 36
            width: qualRow.implicitWidth + 16
            radius: 18
            color: "#d9111827"
            border.color: "#26ffffff"
            border.width: 1

            Row {
                id: qualRow
                anchors.centerIn: parent
                spacing: 4

                Repeater {
                    model: ["low", "medium", "high"]
                    delegate: Rectangle {
                        height: 26
                        width: qLabel.implicitWidth + 18
                        radius: 13
                        color: ds4.currentQuality === modelData ? "#2563eb" : "transparent"
                        Text {
                            id: qLabel
                            anchors.centerIn: parent
                            text: modelData.toUpperCase()
                            color: ds4.currentQuality === modelData ? "#ffffff" : "#94a3b8"
                            font.pixelSize: 11
                            font.bold: true
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: ds4.setQuality(modelData)
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // Right Control Panel: Interactive Buttons, Analog Sliders & Camera Presets
    // =========================================================================
    Rectangle {
        width: 320
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.right: parent.right
        anchors.margins: 16
        radius: 14
        color: "#d90f172a"
        border.color: "#26ffffff"
        border.width: 1

        Flickable {
            anchors.fill: parent
            anchors.margins: 14
            contentHeight: panelCol.implicitHeight
            clip: true

            Column {
                id: panelCol
                width: parent.width
                spacing: 12

                Text {
                    text: "DualShock 4 Controls"
                    color: "#f8fafc"
                    font.pixelSize: 16
                    font.bold: true
                }

                // Auto-Demo & Reset
                Row {
                    spacing: 8
                    width: parent.width

                    Rectangle {
                        width: (parent.width - 8) * 0.58
                        height: 32
                        radius: 8
                        color: ds4.demoActive ? "#2563eb" : "#1e293b"
                        border.color: ds4.demoActive ? "#60a5fa" : "#334155"
                        Text {
                            anchors.centerIn: parent
                            text: ds4.demoActive ? "Stop Auto-Demo" : "Auto-Demo Loop"
                            color: "#f8fafc"
                            font.pixelSize: 12
                            font.bold: true
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: ds4.toggleDemo()
                        }
                    }

                    Rectangle {
                        width: (parent.width - 8) * 0.42
                        height: 32
                        radius: 8
                        color: "#1e293b"
                        border.color: "#334155"
                        Text {
                            anchors.centerIn: parent
                            text: "Reset All"
                            color: "#cbd5e1"
                            font.pixelSize: 12
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: ds4.resetAll()
                        }
                    }
                }

                // Camera Presets
                Text { text: "CAMERA VIEW"; color: "#94a3b8"; font.pixelSize: 11; font.bold: true }
                Row {
                    spacing: 6
                    width: parent.width
                    Repeater {
                        model: ["front", "top", "back", "side"]
                        delegate: Rectangle {
                            width: (panelCol.width - 18) / 4
                            height: 28
                            radius: 6
                            color: "#1e293b"
                            border.color: "#334155"
                            Text {
                                anchors.centerIn: parent
                                text: modelData.toUpperCase()
                                color: "#e2e8f0"
                                font.pixelSize: 11
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: win.setCameraPreset(modelData)
                            }
                        }
                    }
                }

                // Holdable Button Grid
                Text { text: "BUTTONS (HOLD OR CLICK 3D)"; color: "#94a3b8"; font.pixelSize: 11; font.bold: true }
                Grid {
                    columns: 4
                    spacing: 6
                    width: parent.width

                    Repeater {
                        model: [
                            { label: "Cross", key: "Button_Cross" },
                            { label: "Circle", key: "Button_Circle" },
                            { label: "Square", key: "Button_Square" },
                            { label: "Triangle", key: "Button_Triangle" },
                            { label: "D-Up", key: "DPad_Up" },
                            { label: "D-Down", key: "DPad_Down" },
                            { label: "D-Left", key: "DPad_Left" },
                            { label: "D-Right", key: "DPad_Right" },
                            { label: "L1", key: "Bumper_L1" },
                            { label: "R1", key: "Bumper_R1" },
                            { label: "L3", key: "Stick_Left_Click" },
                            { label: "R3", key: "Stick_Right_Click" },
                            { label: "Share", key: "Button_Share" },
                            { label: "Options", key: "Button_Options" },
                            { label: "PS", key: "Button_PS" },
                            { label: "TP Click", key: "Touchpad_Click" }
                        ]
                        delegate: Rectangle {
                            width: (panelCol.width - 18) / 4
                            height: 30
                            radius: 6
                            property bool active: {
                                ds4.stateChanged;
                                return ds4.getInput(modelData.key) > 0.5;
                            }
                            color: active ? "#2563eb" : "#1e293b"
                            border.color: active ? "#60a5fa" : "#334155"
                            Text {
                                anchors.centerIn: parent
                                text: modelData.label
                                color: "#f8fafc"
                                font.pixelSize: 11
                            }
                            MouseArea {
                                anchors.fill: parent
                                onPressed: ds4.setInput(modelData.key, 1.0)
                                onReleased: ds4.setInput(modelData.key, 0.0)
                                onCanceled: ds4.setInput(modelData.key, 0.0)
                            }
                        }
                    }
                }

                // Touchpad Finger Toggles
                Row {
                    spacing: 8
                    width: parent.width
                    Rectangle {
                        width: (parent.width - 8) / 2
                        height: 28; radius: 6
                        property bool f1: { ds4.stateChanged; return ds4.getInput("Touchpad_F1_Active") > 0.5; }
                        color: f1 ? "#2563eb" : "#1e293b"
                        border.color: f1 ? "#60a5fa" : "#334155"
                        Text {
                            anchors.centerIn: parent
                            text: parent.f1 ? "Finger 1: On" : "Finger 1: Off"
                            color: "#f8fafc"; font.pixelSize: 11
                        }
                        MouseArea { anchors.fill: parent; onClicked: ds4.toggleFinger1() }
                    }
                    Rectangle {
                        width: (parent.width - 8) / 2
                        height: 28; radius: 6
                        property bool f2: { ds4.stateChanged; return ds4.getInput("Touchpad_F2_Active") > 0.5; }
                        color: f2 ? "#2563eb" : "#1e293b"
                        border.color: f2 ? "#60a5fa" : "#334155"
                        Text {
                            anchors.centerIn: parent
                            text: parent.f2 ? "Finger 2: On" : "Finger 2: Off"
                            color: "#f8fafc"; font.pixelSize: 11
                        }
                        MouseArea { anchors.fill: parent; onClicked: ds4.toggleFinger2() }
                    }
                }

                // Analog Sliders (L2, R2, Sticks, Touchpad X/Y)
                Text { text: "ANALOG TRIGGERS, STICKS & TOUCHPAD"; color: "#94a3b8"; font.pixelSize: 11; font.bold: true }

                Repeater {
                    model: [
                        { label: "L2 Trigger", key: "Trigger_L2", minVal: 0.0, maxVal: 1.0 },
                        { label: "R2 Trigger", key: "Trigger_R2", minVal: 0.0, maxVal: 1.0 },
                        { label: "Left Stick X", key: "Stick_Left_X", minVal: -1.0, maxVal: 1.0 },
                        { label: "Left Stick Y", key: "Stick_Left_Y", minVal: -1.0, maxVal: 1.0 },
                        { label: "Right Stick X", key: "Stick_Right_X", minVal: -1.0, maxVal: 1.0 },
                        { label: "Right Stick Y", key: "Stick_Right_Y", minVal: -1.0, maxVal: 1.0 },
                        { label: "Touch F1 X", key: "Touchpad_F1_X", minVal: -1.0, maxVal: 1.0 },
                        { label: "Touch F1 Y", key: "Touchpad_F1_Y", minVal: -1.0, maxVal: 1.0 },
                        { label: "Touch F2 X", key: "Touchpad_F2_X", minVal: -1.0, maxVal: 1.0 },
                        { label: "Touch F2 Y", key: "Touchpad_F2_Y", minVal: -1.0, maxVal: 1.0 }
                    ]
                    delegate: Column {
                        width: panelCol.width
                        spacing: 3
                        property real curVal: {
                            ds4.stateChanged;
                            return ds4.getInput(modelData.key);
                        }
                        Row {
                            width: parent.width
                            Text {
                                text: modelData.label
                                color: "#cbd5e1"
                                font.pixelSize: 11
                                width: parent.width * 0.65
                            }
                            Text {
                                text: parent.parent.curVal.toFixed(2)
                                color: "#60a5fa"
                                font.pixelSize: 11
                                horizontalAlignment: Text.AlignRight
                                width: parent.width * 0.35
                            }
                        }
                        Rectangle {
                            id: track
                            width: parent.width
                            height: 14
                            radius: 7
                            color: "#1e293b"
                            border.color: "#334155"

                            property real norm: (parent.curVal - modelData.minVal) / (modelData.maxVal - modelData.minVal)

                            Rectangle {
                                width: Math.max(10, Math.min(track.width, track.norm * track.width))
                                height: parent.height
                                radius: 7
                                color: "#2563eb"
                            }

                            MouseArea {
                                anchors.fill: parent
                                function updateFromMouse(mx) {
                                    var ratio = Math.max(0.0, Math.min(1.0, mx / track.width));
                                    var val = modelData.minVal + ratio * (modelData.maxVal - modelData.minVal);
                                    if (modelData.key.indexOf("Touchpad_F1_") === 0) {
                                        ds4.setInput("Touchpad_F1_Active", 1.0);
                                    } else if (modelData.key.indexOf("Touchpad_F2_") === 0) {
                                        ds4.setInput("Touchpad_F2_Active", 1.0);
                                    }
                                    ds4.setInput(modelData.key, val);
                                }
                                onPressed: function(mouse) { updateFromMouse(mouse.x); }
                                onPositionChanged: function(mouse) { if (pressed) updateFromMouse(mouse.x); }
                            }
                        }
                    }
                }

                // Embedded glTF AnimationClips
                Text { text: "EMBEDDED GLTF ANIMATION CLIPS"; color: "#94a3b8"; font.pixelSize: 11; font.bold: true }
                Column {
                    width: parent.width
                    spacing: 4
                    Repeater {
                        model: ds4.clipNames
                        delegate: Rectangle {
                            width: panelCol.width
                            height: 26
                            radius: 6
                            color: "#1e293b"
                            border.color: "#334155"
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                anchors.left: parent.left
                                anchors.leftMargin: 10
                                text: "▶  " + modelData
                                color: "#e2e8f0"
                                font.pixelSize: 11
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: ds4.playClip(index)
                            }
                        }
                    }
                }
            }
        }
    }
}
"""


def main():
    parser = argparse.ArgumentParser(
        description="Native Vulkan 3D Renderer for the animated DualShock 4 (.glb)."
    )
    parser.add_argument(
        "--quality",
        choices=["low", "medium", "high"],
        default="low",
        help="Initial GLB texture quality tier (default: low)",
    )
    args = parser.parse_args()

    # Force Qt Quick 3D onto the native Vulkan RHI backend
    QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.VulkanRhi)

    app = QGuiApplication(sys.argv)
    app.setApplicationName("DualShock 4 — Native Vulkan 3D Renderer")

    assets = GLBSceneAssets()
    assets.load_tier(QUALITY_FILES[args.quality])

    controller = DS4VulkanController(assets, initial_quality=args.quality)

    engine = QQmlApplicationEngine()
    ctx = engine.rootContext()
    ctx.setContextProperty("ds4", controller)
    for name, geom in assets.geometries.items():
        ctx.setContextProperty(f"geom_{name}", geom)
    for img_idx, tex in assets.textures.items():
        ctx.setContextProperty(f"tex_{img_idx}", tex)

    engine.loadData(QML_SOURCE.encode("utf-8"))
    if not engine.rootObjects():
        sys.exit(1)

    root_win = engine.rootObjects()[0]
    api = root_win.rendererInterface().graphicsApi()
    print(f"[Vulkan Renderer] Active Graphics API: {api.name}")
    controller.bind_qml_nodes(root_win)

    exit_code = app.exec()
    del engine
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
