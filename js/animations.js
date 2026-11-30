import * as THREE from "three";

// Initial normalized input state: [0..1] for buttons/triggers, [-1..1] for stick & touchpad axes
export const INITIAL_INPUT_STATE = {
  Button_Cross: 0,
  Button_Circle: 0,
  Button_Square: 0,
  Button_Triangle: 0,
  DPad_Up: 0,
  DPad_Down: 0,
  DPad_Left: 0,
  DPad_Right: 0,
  Button_Share: 0,
  Button_PS: 0,
  Button_Options: 0,
  Bumper_L1: 0,
  Bumper_R1: 0,
  Trigger_L2: 0,
  Trigger_R2: 0,
  Stick_Left_Click: 0,
  Stick_Right_Click: 0,
  Stick_Left_X: 0,
  Stick_Left_Y: 0,
  Stick_Right_X: 0,
  Stick_Right_Y: 0,
  Touchpad_Click: 0,
  Touchpad_F1_Active: 0,
  Touchpad_F1_X: 0,
  Touchpad_F1_Y: 0,
  Touchpad_F2_Active: 0,
  Touchpad_F2_X: 0,
  Touchpad_F2_Y: 0,
};

// Motion specification matching the rigged GLB nodes
export const BUTTON_TRANSLATIONS = {
  Button_Cross: [0, 0, -0.19],
  Button_Circle: [0, 0, -0.19],
  Button_Square: [0, 0, -0.19],
  Button_Triangle: [0, 0, -0.19],
  // PS button sits on an angled bezel; protrudes more at rest and uses a shallower press so it stays proud of the top rim
  Button_PS: [0, 0.025, -0.085],
  Button_Share: [0, 0.011, -0.08],
  Button_Options: [0, 0.011, -0.08],
  Bumper_L1: [0, -0.22, 0.0],
  Bumper_R1: [0, -0.22, 0.0],
};

// Unified D-Pad motion parameters (rotates and shifts slightly toward the pressed direction, keeping cap outside shell)
export const MAX_DPAD_TILT = THREE.MathUtils.degToRad(3.5);
export const DPAD_SHIFT_XY = 0.03;
export const DPAD_PRESS_DZ = -0.04;

// L1 / R1 bumper rotation toward the face of the controller (+Z) when pressed
export const MAX_BUMPER_ANGLE = THREE.MathUtils.degToRad(4.0);
// Full trigger rotation travel (-31 degrees)
export const MAX_TRIGGER_ANGLE = THREE.MathUtils.degToRad(-31);
// Original 20 degrees stick range per axis
export const MAX_STICK_TILT = THREE.MathUtils.degToRad(20);
// L3 / R3 vertical travel (~33% of original: -0.058)
export const STICK_CLICK_DZ = -0.058;
// Touchpad click vertical travel & max inclination angle when touched
export const TOUCHPAD_CLICK_DZ = -0.06;
export const MAX_TOUCHPAD_TILT = THREE.MathUtils.degToRad(0.7);

// Demo animation wave sequence
export const DEMO_ORDER = [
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
];

/**
 * Updates targetState for the auto-demo wave animation.
 */
export function updateDemoState(targetState, elapsed) {
  const idx = Math.floor(elapsed * 2.5) % DEMO_ORDER.length;
  const phase = (elapsed * 2.5) % 1;
  const pulse = Math.sin(phase * Math.PI);
  for (let i = 0; i < DEMO_ORDER.length; i++) {
    targetState[DEMO_ORDER[i]] = i === idx ? pulse : 0;
  }
  const tpDemoActive = targetState.Touchpad_Click > 0.05;
  targetState.Touchpad_F1_Active = tpDemoActive ? 1 : 0;
  targetState.Touchpad_F1_X = Math.sin(elapsed * 3.0) * 0.85;
  targetState.Touchpad_F1_Y = Math.cos(elapsed * 2.3) * 0.85;
  targetState.Touchpad_F2_Active = tpDemoActive && phase > 0.45 ? 1 : 0;
  targetState.Touchpad_F2_X = -Math.sin(elapsed * 2.4) * 0.75;
  targetState.Touchpad_F2_Y = -Math.cos(elapsed * 2.8) * 0.75;
  targetState.Trigger_L2 = 0.5 + 0.5 * Math.sin(elapsed * 2.2);
  targetState.Trigger_R2 = 0.5 + 0.5 * Math.cos(elapsed * 2.2);
  targetState.Stick_Left_X = Math.cos(elapsed * 2.0) * 0.85;
  targetState.Stick_Left_Y = Math.sin(elapsed * 2.0) * 0.85;
  targetState.Stick_Right_X = Math.sin(elapsed * 1.7) * 0.85;
  targetState.Stick_Right_Y = Math.cos(elapsed * 1.7) * 0.85;
}

const eulerTmp = new THREE.Euler();

/**
 * Smoothly interpolates inputState toward targetState and applies all procedural
 * button translations, trigger rotations, unified D-Pad rocking, 2-finger touchpad tilt,
 * and analog stick tilt/click movements to the Three.js scene nodes.
 */
export function updateProceduralAnimations(
  inputState,
  targetState,
  nodes,
  restPos,
  dt,
) {
  // Smoothly interpolate inputState toward targetState
  const lerpAlpha = 1 - Math.exp(-22 * dt);
  for (const k of Object.keys(inputState)) {
    inputState[k] += (targetState[k] - inputState[k]) * lerpAlpha;
  }

  // Apply translations to buttons and bumpers
  for (const [name, delta] of Object.entries(BUTTON_TRANSLATIONS)) {
    const node = nodes[name];
    const rPos = restPos[name];
    if (node && rPos) {
      const v = inputState[name];
      node.position.set(
        rPos.x + delta[0] * v,
        rPos.y + delta[1] * v,
        rPos.z + delta[2] * v,
      );
    }
  }

  // Apply slight rotation toward the face of the controller (+X rotation tilts top toward +Z) for L1 and R1
  for (const bumperName of ["Bumper_L1", "Bumper_R1"]) {
    const node = nodes[bumperName];
    if (node) {
      const v = inputState[bumperName];
      node.rotation.set(MAX_BUMPER_ANGLE * v, 0, 0);
    }
  }

  // Apply unified D-Pad rotation and slight translation toward the pressed direction
  const dpadNode = nodes["DPad"];
  const dpadRestPos = restPos["DPad"];
  if (dpadNode && dpadRestPos) {
    const dpadX = inputState.DPad_Right - inputState.DPad_Left;
    const dpadY = inputState.DPad_Up - inputState.DPad_Down;
    const dpadPress = Math.min(1, Math.hypot(dpadX, dpadY));
    dpadNode.position.set(
      dpadRestPos.x + dpadX * DPAD_SHIFT_XY,
      dpadRestPos.y + dpadY * DPAD_SHIFT_XY,
      dpadRestPos.z + DPAD_PRESS_DZ * dpadPress,
    );
    eulerTmp.set(-dpadY * MAX_DPAD_TILT, dpadX * MAX_DPAD_TILT, 0, "XYZ");
    dpadNode.quaternion.setFromEuler(eulerTmp);
  }

  // Apply rotations to L2 and R2 triggers
  for (const trigName of ["Trigger_L2", "Trigger_R2"]) {
    const node = nodes[trigName];
    if (node) {
      const v = inputState[trigName];
      node.rotation.set(MAX_TRIGGER_ANGLE * v, 0, 0);
    }
  }

  // Apply Touchpad press + multi-touch (up to 2 fingers) inclination
  const tpNode = nodes["Touchpad"];
  const tpRestPos = restPos["Touchpad"];
  if (tpNode && tpRestPos) {
    const pressVal = inputState.Touchpad_Click;
    const w1 = inputState.Touchpad_F1_Active;
    const w2 = inputState.Touchpad_F2_Active;
    const wSum = w1 + w2;
    const touchPresence = Math.min(1, wSum);

    // Effective center of pressure across active fingers (1 finger -> its position; 2 fingers -> weighted centroid)
    const effX =
      wSum > 1e-4
        ? (w1 * inputState.Touchpad_F1_X + w2 * inputState.Touchpad_F2_X) / wSum
        : 0;
    const effY =
      wSum > 1e-4
        ? (w1 * inputState.Touchpad_F1_Y + w2 * inputState.Touchpad_F2_Y) / wSum
        : 0;
    const touchWeight = touchPresence * pressVal;

    tpNode.position.set(
      tpRestPos.x,
      tpRestPos.y,
      tpRestPos.z + TOUCHPAD_CLICK_DZ * pressVal,
    );
    // When pressed while touched by 1 or 2 fingers:
    //   - effX > 0 (right side): right edge dips (-Z), rotating around +Y by +effX * MAX_TOUCHPAD_TILT
    //   - effY > 0 (top side): top edge dips (-Z), rotating around +X by -effY * MAX_TOUCHPAD_TILT
    //   - Two fingers on opposite sides balance out toward their midpoint; two fingers on the same side tilt toward that side.
    // If no fingers are touching (wSum == 0), inclination is 0 (flat press).
    const tiltX = -effY * MAX_TOUCHPAD_TILT * touchWeight;
    const tiltY = effX * MAX_TOUCHPAD_TILT * touchWeight;
    eulerTmp.set(tiltX, tiltY, 0, "XYZ");
    tpNode.quaternion.setFromEuler(eulerTmp);
  }

  // Apply original 20-deg per-axis tilt + halved L3/R3 click to Left and Right analog sticks
  const applyStick = (stickName, xVal, yVal, clickVal) => {
    const node = nodes[stickName];
    const rPos = restPos[stickName];
    if (!node || !rPos) return;
    node.position.set(rPos.x, rPos.y, rPos.z + STICK_CLICK_DZ * clickVal);
    eulerTmp.set(-yVal * MAX_STICK_TILT, xVal * MAX_STICK_TILT, 0, "XYZ");
    node.quaternion.setFromEuler(eulerTmp);
  };

  applyStick(
    "Stick_Left",
    inputState.Stick_Left_X,
    inputState.Stick_Left_Y,
    inputState.Stick_Left_Click,
  );
  applyStick(
    "Stick_Right",
    inputState.Stick_Right_X,
    inputState.Stick_Right_Y,
    inputState.Stick_Right_Click,
  );
}
