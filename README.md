# DualShock 4 — 3D Rigged & Animated Controller

Interactive 3D PlayStation DualShock 4 controller viewer and multi-quality animated `.glb` asset suite built with **Three.js**, **WebHID**, and the **HTML5 Gamepad API**.

**Live Demo:** https://stefanomerinoderui.github.io/dualshock4-3d-animated/

---

## Model Quality Variants

All three `.glb` files share the exact same scene hierarchy, node names, local pivot points, and 22 embedded glTF `AnimationClip`s:

| Quality Tier      | File                                    | Texture Resolution | File Size | Approx. Texture RAM |
| :---------------- | :-------------------------------------- | :----------------: | :-------: | :-----------------: |
| **Low (Default)** | `model/Dualshock_4_animated_low.glb`    |    `512 × 512`     |  ~4.5 MB  |       ~25 MB        |
| **Medium**        | `model/Dualshock_4_animated_medium.glb` |   `1024 × 1024`    |  ~8.3 MB  |       ~88 MB        |
| **High**          | `model/Dualshock_4_animated.glb`        |   `4096 × 4096`    | ~69.6 MB  |       ~1.4 GB       |

> **4-Texture-Unit GPU Compatibility:** Redundant all-white ambient occlusion maps are stripped and metallic/roughness bindings are optimized so every material stays within `<= 3` WebGL texture units, preventing `MAX_TEXTURE_IMAGE_UNITS` overflows on integrated/mobile GPUs.

---

## Special Movements & Rigging Mechanics

The static source mesh (`model/source/Dualshock_4.glb`) is programmatically split and rigged by `build_animated_model.py` into independent scene nodes with physical pivots, pairing procedural animations in `js/animations.js` with embedded glTF `AnimationClip`s:

### 1. Analog Triggers (`Trigger_L2`, `Trigger_R2`) & Internal Hinge Baffles (`Trigger_Hinge_L`, `Trigger_Hinge_R`)

- **Deep Internal Hinge Pivot:** `Trigger_L2` and `Trigger_R2` pivot around `X = ±9.304, Y = 17.100, Z = -1.050` inside the upper shell housing.
- **Full `-31°` Angular Pull:** Rotating `-31°` around the `+X` axis swings the trigger's curved upper dome smoothly into the shell while the front lip clears `Trigger_Divider_L` / `Trigger_Divider_R` without clipping.
- **Pitch-Black Hinge Curtain (`Trigger_Hinge_L` / `Trigger_Hinge_R`):** A custom outward-facing, unlit matte-black baffle (`MAT_Trigger_Hinge`) spans the full width of each trigger slot (`x_half = 1.88`) right behind the separator (`cy = 17.64 - 0.05 * dx²`, `cz = -1.24`), blocking any see-through gap from top, side, or angled camera views when the triggers are pulled.

### 2. Shoulder Bumpers (`Bumper_L1`, `Bumper_R1`)

- **Dual Translation + Face-Tilting Rotation:** Rather than sliding purely linearly, pressing `L1` or `R1` translates the bumper inward (`ΔY = -0.22`) while simultaneously rotating **`+4.0°` around the `+X` axis** toward the front face of the controller (`+Z`), matching the hinged feel of the real DualShock 4 shoulder buttons and clearing the front shell rim.

### 3. Unified Rocking D-Pad (`DPad`)

- **Single-Piece 4-Way Rocker:** All four directional caps are merged into a unified `DPad` mesh pivoted at its center (`[-9.608, 12.933, 2.986]`).
- **Directional Tilt + Micro-Shift:** Pressing Up, Down, Left, or Right tilts the entire D-Pad **`3.5°`** toward the active direction (or diagonal combination), shifts it slightly in the `XY` plane (`±0.03`), and depresses it (`ΔZ = -0.04`) while keeping the unpressed arms above the front shell bezel.

### 4. Capacitive 2-Finger Multi-Touch & Tilting Touchpad (`Touchpad`)

- **Physical Click (`Touchpad_Click`):** Depresses the touchpad along `-Z` (`ΔZ = -0.06`).
- **2-Finger Center-of-Pressure Inclination:** Tracks up to two simultaneous touch points (`Touchpad_F1_X/Y`, `Touchpad_F2_X/Y` in `[-1..1]`) via WebHID reports, multi-touch screen pointers, `Shift + Click` on the 3D touchpad, or the UI sliders.
  - When clicked while touched, the touchpad calculates the weighted centroid of active fingers and tilts up to **`0.7°`** (`MAX_TOUCHPAD_TILT`) toward the touched side or corner.
  - Two fingers on opposite sides balance out toward their midpoint; clicking without active touch points performs a flat press.

### 5. Dual AnalogThumbsticks (`Stick_Left`, `Stick_Right`) & `L3`/`R3` Click

- **2-Axis Gimbal Tilt:** Pivoted deep inside the analog dome (`[±4.889, 8.692, 1.099]`), tilting up to **`±20°`** on both `X` and `Y` axes.
- **33% Depth `L3` / `R3` Depression:** Clicking the sticks (`Stick_Left_Click`, `Stick_Right_Click`) depresses the stick shaft along `-Z` by **`-0.058` units** (33% of full travel) so the stick skirt never intersects the surrounding dome ring even while tilted at maximum angle.

### 6. Face Buttons (`Button_Cross`, `Button_Circle`, `Button_Square`, `Button_Triangle`)

- **Rim-Calibrated Press Depth:** Travel straight down along `-Z` by **`-0.19` units**, calibrated so the top of each button cap stops just above the surrounding shell border rim (`Z ≈ 3.318`) without sinking flush or disappearing into the housing.

### 7. System Buttons (`Button_PS`, `Button_Share`, `Button_Options`)

- **Bezel-Aligned Travel Vectors:**
  - `Button_PS` sits on the lower angled bezel, shifted outward at rest (`[0.0, -0.025, +0.08]`) so it protrudes further by default, and translates along `[0.0, +0.025, -0.085]` normal to its surface when pressed so it does not sink deep into the housing.
  - `Button_Share` and `Button_Options` translate along `[0.0, +0.011, -0.08]` to match their shallow flush caps.

---

## Interactive Web Viewer Features

- **Controller Input Switch (`Use Controller: Off / On`):** Located in the top-left HUD bar. By default, detected controllers (via **WebHID** or **HTML5 Gamepad API**) are shown in the connection status badge but do **not** override manual UI/3D inputs until you flip the switch **On**.
- **Direct 3D Raycast Interaction:** Click and drag directly on any 3D button, D-Pad arm, analog stick, trigger, or the multi-touch touchpad in the viewport.
- **WebHID DualShock 4 Support:** Connects directly to Sony DualShock 4 controllers (`vendorId: 0x054c`) over USB or Bluetooth to read native 2-finger capacitive touchpad coordinates alongside all buttons, sticks, and analog triggers.
- **Embedded glTF `AnimationClip` Player & Auto-Demo Loop:** Trigger any of the 22 embedded glTF animations individually or run the continuous procedural **Auto-Demo Loop**.

---

## Rebuilding the Animated `.glb` Models

To regenerate all three `.glb` quality variants from `model/source/Dualshock_4.glb`:

```bash
python3 build_animated_model.py
```
