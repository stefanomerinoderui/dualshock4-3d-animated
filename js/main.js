import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  INITIAL_INPUT_STATE,
  updateDemoState,
  updateProceduralAnimations,
} from "./animations.js?v=10";

const container = document.getElementById("canvas-container");
const loadingOverlay = document.getElementById("loading-overlay");
const loadingText = document.getElementById("loading-text");

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  38,
  container.clientWidth / container.clientHeight,
  0.1,
  200,
);
camera.position.set(0, 10, 34);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.25));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.25;
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 10.5, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.update();

// Lighting setup
const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.4);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
keyLight.position.set(18, 28, 25);
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0x93c5fd, 1.1);
fillLight.position.set(-20, 10, 18);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xf8fafc, 1.5);
rimLight.position.set(0, 25, -25);
scene.add(rimLight);

const inputState = { ...INITIAL_INPUT_STATE };
const targetState = { ...INITIAL_INPUT_STATE };

const QUALITY_TIERS = {
  low: {
    url: "./model/Dualshock_4_animated_low.glb?v=10",
    fileName: "Dualshock_4_animated_low.glb",
    maxPixelRatio: 1.25,
  },
  medium: {
    url: "./model/Dualshock_4_animated_medium.glb?v=10",
    fileName: "Dualshock_4_animated_medium.glb",
    maxPixelRatio: 1.75,
  },
  high: {
    url: "./model/Dualshock_4_animated.glb?v=10",
    fileName: "Dualshock_4_animated.glb",
    maxPixelRatio: 2.0,
  },
};

let currentQuality = "low";
let currentModel = null;
let loadRequestId = 0;

let nodes = {};
let restPos = {};
let restQuat = {};
let mixer = null;
let clips = [];
let activeClipAction = null;
let demoActive = false;

const loader = new GLTFLoader();
const qualitySelect = document.getElementById("quality-select");
const qualityButtons = document.querySelectorAll(".quality-btn[data-quality]");

function disposeModelResources(root) {
  if (!root) return;
  const disposedTextures = new Set();
  const disposedMaterials = new Set();

  root.traverse((obj) => {
    if (obj.geometry) {
      obj.geometry.dispose();
    }
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (!mat || disposedMaterials.has(mat)) continue;
        disposedMaterials.add(mat);
        for (const val of Object.values(mat)) {
          if (val && val.isTexture && !disposedTextures.has(val)) {
            disposedTextures.add(val);
            val.dispose();
          }
        }
        mat.dispose();
      }
    }
  });
}

function updateQualityUI(tier) {
  if (qualitySelect) qualitySelect.value = tier;
  qualityButtons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.quality === tier);
  });
}

function loadModelQuality(tier, forceReload = false) {
  const spec = QUALITY_TIERS[tier];
  if (!spec) return;
  if (!forceReload && tier === currentQuality && currentModel) return;

  currentQuality = tier;
  updateQualityUI(tier);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, spec.maxPixelRatio));

  const reqId = ++loadRequestId;
  stopClipIfRunning();

  // Dispose previous model & GPU textures before loading new tier to keep RAM usage minimal
  if (currentModel) {
    if (mixer) {
      mixer.stopAllAction();
      mixer.uncacheRoot(currentModel);
      mixer = null;
    }
    scene.remove(currentModel);
    disposeModelResources(currentModel);
    renderer.renderLists.dispose();
    currentModel = null;
    nodes = {};
    restPos = {};
    restQuat = {};
  }

  loadingOverlay.style.display = "flex";
  loadingOverlay.style.opacity = "1";
  loadingText.textContent = `Loading ${spec.fileName}...`;

  loader.load(
    spec.url,
    (gltf) => {
      if (reqId !== loadRequestId) {
        disposeModelResources(gltf.scene);
        return;
      }

      currentModel = gltf.scene;
      scene.add(currentModel);

      nodes = {};
      restPos = {};
      restQuat = {};
      const maxTexUnits = renderer.capabilities.maxTextures || 16;
      const processedMats = new Set();
      currentModel.traverse((child) => {
        if (child.name) {
          nodes[child.name] = child;
          restPos[child.name] = child.position.clone();
          restQuat[child.name] = child.quaternion.clone();
        }
        if (child.material) {
          const mats = Array.isArray(child.material)
            ? child.material
            : [child.material];
          for (const mat of mats) {
            if (!mat || processedMats.has(mat)) continue;
            processedMats.add(mat);
            if (mat.name === "MAT_Trigger_Hinge") {
              // Pitch-black shadow baffle: zero specular reflection so it blends invisibly into the seam
              const basicMat = new THREE.MeshBasicMaterial({ color: 0x050608 });
              basicMat.name = "MAT_Trigger_Hinge";
              child.material = basicMat;
              continue;
            }
            // Redundant AO map (R channel in this model is 255 everywhere)
            if (mat.aoMap) {
              mat.aoMap = null;
            }
            // Three.js GLTFLoader assigns the glTF metallicRoughnessTexture to TWO separate
            // sampler2D uniforms (roughnessMap + metalnessMap), allocating 2 WebGL texture units.
            // Unbinding metalnessMap (or both on 4-texture-unit GPUs when emissiveMap is present)
            // keeps every material <= 3 texture units so 4-unit GPUs never overflow.
            if (mat.metalnessMap) {
              if (mat.emissiveMap) {
                mat.metalnessMap = null;
                mat.roughnessMap = null;
                mat.metalness = 0.0;
                mat.roughness = 0.42;
              } else if (
                maxTexUnits <= 4 ||
                (mat.name !== "MAT_7" && mat.name !== "MAT_8")
              ) {
                mat.metalnessMap = null;
                mat.metalness =
                  mat.name === "MAT_7"
                    ? 0.22
                    : mat.name === "MAT_8"
                      ? 0.28
                      : 0.0;
              }
            }
            mat.needsUpdate = true;
          }
        }
      });

      mixer = new THREE.AnimationMixer(currentModel);
      clips = gltf.animations || [];
      const clipSelect = document.getElementById("clip-select");
      clipSelect.innerHTML = `<option value="">-- Embedded glTF AnimationClips (${clips.length}) --</option>`;
      clips.forEach((clip, idx) => {
        const opt = document.createElement("option");
        opt.value = idx;
        opt.textContent = `${clip.name} (${clip.duration.toFixed(1)}s)`;
        clipSelect.appendChild(opt);
      });

      // Immediately apply current input state so button positions are preserved across quality switches
      updateProceduralAnimations(inputState, targetState, nodes, restPos, 0.1);

      loadingOverlay.style.opacity = "0";
      setTimeout(() => {
        if (reqId === loadRequestId) {
          loadingOverlay.style.display = "none";
        }
      }, 300);

      window.__DS4_READY = true;
      window.__DS4_QUALITY = currentQuality;
      window.__DS4_NODES = Object.keys(nodes);
      window.__DS4_CLIPS = clips.map((c) => c.name);
    },
    (xhr) => {
      if (reqId !== loadRequestId) return;
      if (xhr.total) {
        const pct = Math.min(100, Math.round((xhr.loaded / xhr.total) * 100));
        loadingText.textContent = `Loading ${spec.fileName}... ${pct}%`;
      }
    },
    (err) => {
      if (reqId !== loadRequestId) return;
      console.error("Failed to load GLB:", err);
      loadingText.textContent = "Error loading model. Check console.";
    },
  );
}

if (qualitySelect) {
  qualitySelect.addEventListener("change", (e) => {
    loadModelQuality(e.target.value);
  });
}
qualityButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    loadModelQuality(btn.dataset.quality);
  });
});

// Start with minimum quality ("low": 512px textures, ~4.4 MB file, ~25 MB texture RAM)
loadModelQuality("low", true);

// UI button bindings (multiple buttons can share a data-input key)
const uiButtons = {};
document.querySelectorAll(".ctrl-btn[data-input]").forEach((btn) => {
  const key = btn.dataset.input;
  if (!uiButtons[key]) uiButtons[key] = [];
  uiButtons[key].push(btn);
  const press = (e) => {
    e.preventDefault();
    stopClipIfRunning();
    targetState[key] = 1;
    syncUIFromState();
  };
  const release = () => {
    targetState[key] = 0;
    syncUIFromState();
  };
  btn.addEventListener("pointerdown", press);
  btn.addEventListener("pointerup", release);
  btn.addEventListener("pointerleave", release);
});

const tpF1ToggleBtn = document.getElementById("tp-f1-toggle");
tpF1ToggleBtn.addEventListener("click", () => {
  stopClipIfRunning();
  targetState.Touchpad_F1_Active = targetState.Touchpad_F1_Active > 0.5 ? 0 : 1;
  syncUIFromState();
});

const tpF2ToggleBtn = document.getElementById("tp-f2-toggle");
tpF2ToggleBtn.addEventListener("click", () => {
  stopClipIfRunning();
  targetState.Touchpad_F2_Active = targetState.Touchpad_F2_Active > 0.5 ? 0 : 1;
  syncUIFromState();
});

// Sliders
const bindSlider = (
  id,
  valId,
  stateKey,
  isPercent = false,
  onInputExtra = null,
) => {
  const el = document.getElementById(id);
  const valEl = document.getElementById(valId);
  el.addEventListener("input", () => {
    stopClipIfRunning();
    const v = parseFloat(el.value);
    targetState[stateKey] = v;
    if (onInputExtra) onInputExtra(v);
    valEl.textContent = isPercent ? `${Math.round(v * 100)}%` : v.toFixed(2);
  });
  return { el, valEl };
};

const sliders = {
  Trigger_L2: bindSlider("slider-L2", "val-L2", "Trigger_L2", true),
  Trigger_R2: bindSlider("slider-R2", "val-R2", "Trigger_R2", true),
  Stick_Left_X: bindSlider("slider-LX", "val-LX", "Stick_Left_X", false),
  Stick_Left_Y: bindSlider("slider-LY", "val-LY", "Stick_Left_Y", false),
  Stick_Right_X: bindSlider("slider-RX", "val-RX", "Stick_Right_X", false),
  Stick_Right_Y: bindSlider("slider-RY", "val-RY", "Stick_Right_Y", false),
  Touchpad_F1_X: bindSlider(
    "slider-TP1X",
    "val-TP1X",
    "Touchpad_F1_X",
    false,
    () => {
      targetState.Touchpad_F1_Active = 1;
      syncUIFromState();
    },
  ),
  Touchpad_F1_Y: bindSlider(
    "slider-TP1Y",
    "val-TP1Y",
    "Touchpad_F1_Y",
    false,
    () => {
      targetState.Touchpad_F1_Active = 1;
      syncUIFromState();
    },
  ),
  Touchpad_F2_X: bindSlider(
    "slider-TP2X",
    "val-TP2X",
    "Touchpad_F2_X",
    false,
    () => {
      targetState.Touchpad_F2_Active = 1;
      syncUIFromState();
    },
  ),
  Touchpad_F2_Y: bindSlider(
    "slider-TP2Y",
    "val-TP2Y",
    "Touchpad_F2_Y",
    false,
    () => {
      targetState.Touchpad_F2_Active = 1;
      syncUIFromState();
    },
  ),
};

function syncUIFromState() {
  for (const [key, btns] of Object.entries(uiButtons)) {
    const isActive = targetState[key] > 0.5;
    btns.forEach((b) => b.classList.toggle("active", isActive));
  }
  const f1Active = targetState.Touchpad_F1_Active > 0.5;
  tpF1ToggleBtn.classList.toggle("active", f1Active);
  tpF1ToggleBtn.textContent = f1Active ? "Finger 1: On" : "Finger 1: Off";

  const f2Active = targetState.Touchpad_F2_Active > 0.5;
  tpF2ToggleBtn.classList.toggle("active", f2Active);
  tpF2ToggleBtn.textContent = f2Active ? "Finger 2: On" : "Finger 2: Off";

  sliders.Trigger_L2.el.value = targetState.Trigger_L2;
  sliders.Trigger_L2.valEl.textContent = `${Math.round(targetState.Trigger_L2 * 100)}%`;
  sliders.Trigger_R2.el.value = targetState.Trigger_R2;
  sliders.Trigger_R2.valEl.textContent = `${Math.round(targetState.Trigger_R2 * 100)}%`;

  sliders.Stick_Left_X.el.value = targetState.Stick_Left_X;
  sliders.Stick_Left_X.valEl.textContent = targetState.Stick_Left_X.toFixed(2);
  sliders.Stick_Left_Y.el.value = targetState.Stick_Left_Y;
  sliders.Stick_Left_Y.valEl.textContent = targetState.Stick_Left_Y.toFixed(2);

  sliders.Stick_Right_X.el.value = targetState.Stick_Right_X;
  sliders.Stick_Right_X.valEl.textContent =
    targetState.Stick_Right_X.toFixed(2);
  sliders.Stick_Right_Y.el.value = targetState.Stick_Right_Y;
  sliders.Stick_Right_Y.valEl.textContent =
    targetState.Stick_Right_Y.toFixed(2);

  sliders.Touchpad_F1_X.el.value = targetState.Touchpad_F1_X;
  sliders.Touchpad_F1_X.valEl.textContent =
    targetState.Touchpad_F1_X.toFixed(2);
  sliders.Touchpad_F1_Y.el.value = targetState.Touchpad_F1_Y;
  sliders.Touchpad_F1_Y.valEl.textContent =
    targetState.Touchpad_F1_Y.toFixed(2);

  sliders.Touchpad_F2_X.el.value = targetState.Touchpad_F2_X;
  sliders.Touchpad_F2_X.valEl.textContent =
    targetState.Touchpad_F2_X.toFixed(2);
  sliders.Touchpad_F2_Y.el.value = targetState.Touchpad_F2_Y;
  sliders.Touchpad_F2_Y.valEl.textContent =
    targetState.Touchpad_F2_Y.toFixed(2);
}

function stopClipIfRunning() {
  if (activeClipAction) {
    activeClipAction.stop();
    activeClipAction = null;
  }
}

document.getElementById("reset-all-btn").addEventListener("click", () => {
  demoActive = false;
  document.getElementById("demo-loop-btn").classList.remove("active");
  stopClipIfRunning();
  for (const k of Object.keys(targetState)) targetState[k] = 0;
  syncUIFromState();
});

document.getElementById("demo-loop-btn").addEventListener("click", (e) => {
  stopClipIfRunning();
  demoActive = !demoActive;
  e.currentTarget.classList.toggle("active", demoActive);
  if (!demoActive) {
    for (const k of Object.keys(targetState)) targetState[k] = 0;
    syncUIFromState();
  }
});

document.getElementById("play-clip-btn").addEventListener("click", () => {
  const sel = document.getElementById("clip-select");
  if (sel.value === "" || !mixer) return;
  demoActive = false;
  document.getElementById("demo-loop-btn").classList.remove("active");
  stopClipIfRunning();
  const clip = clips[parseInt(sel.value, 10)];
  activeClipAction = mixer.clipAction(clip);
  activeClipAction.reset();
  activeClipAction.setLoop(THREE.LoopOnce, 1);
  activeClipAction.play();
});

// Camera presets
const CAM_PRESETS = {
  front: { pos: [0, 10.5, 34], target: [0, 10.5, 0] },
  top: { pos: [0, 32, 8], target: [0, 13, 0] },
  back: { pos: [0, 22, -26], target: [0, 13, -1] },
  side: { pos: [-30, 15, 4], target: [-4, 13, 0] },
};
document.querySelectorAll("[data-cam]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = CAM_PRESETS[btn.dataset.cam];
    camera.position.set(...p.pos);
    controls.target.set(...p.target);
    controls.update();
  });
});

// Raycasting: click directly on 3D buttons/triggers/touchpad/dpad on the controller
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let clicked3DInput = null;
const activeTouchpadPointers = new Map(); // pointerId -> 1 (Finger 1) or 2 (Finger 2)

renderer.domElement.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const intersects = raycaster.intersectObjects(scene.children, true);
  if (intersects.length > 0) {
    const hit = intersects[0];
    const hitName = hit.object.name;
    if (hitName in targetState) {
      stopClipIfRunning();
      clicked3DInput = hitName;
      targetState[hitName] = 1;
      controls.enabled = false;
      syncUIFromState();
    } else if (hitName === "DPad") {
      stopClipIfRunning();
      // DPad center is at (-9.608, 12.933)
      const dx = hit.point.x - -9.608;
      const dy = hit.point.y - 12.933;
      if (Math.abs(dx) > Math.abs(dy)) {
        clicked3DInput = dx > 0 ? "DPad_Right" : "DPad_Left";
      } else {
        clicked3DInput = dy > 0 ? "DPad_Up" : "DPad_Down";
      }
      targetState[clicked3DInput] = 1;
      controls.enabled = false;
      syncUIFromState();
    } else if (hitName === "Stick_Left") {
      stopClipIfRunning();
      clicked3DInput = "Stick_Left_Click";
      targetState.Stick_Left_Click = 1;
      controls.enabled = false;
      syncUIFromState();
    } else if (hitName === "Stick_Right") {
      stopClipIfRunning();
      clicked3DInput = "Stick_Right_Click";
      targetState.Stick_Right_Click = 1;
      controls.enabled = false;
      syncUIFromState();
    } else if (hitName === "Touchpad") {
      stopClipIfRunning();
      // Support up to 2 simultaneous touch pointers (or Shift+click to place Finger 2 with mouse)
      const usedSlots = new Set(activeTouchpadPointers.values());
      let slot = 1;
      if (e.shiftKey || (usedSlots.has(1) && !usedSlots.has(2))) {
        slot = 2;
      }
      activeTouchpadPointers.set(e.pointerId, slot);
      clicked3DInput = "Touchpad_Click";
      targetState.Touchpad_Click = 1;
      updateTouchpadFromHitPoint(hit.point, slot);
      controls.enabled = false;
      syncUIFromState();
    }
  }
});

const touchpadPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -2.95);
const planeIntersectPt = new THREE.Vector3();

function updateTouchpadFromHitPoint(pt, slot = 1) {
  // Touchpad X spans [-5.23, 5.23], front Y surface spans [11.76, 17.65]
  const nx = Math.max(-1, Math.min(1, pt.x / 5.0));
  const ny = Math.max(-1, Math.min(1, (pt.y - 14.701) / 2.8));
  if (slot === 2) {
    targetState.Touchpad_F2_Active = 1;
    targetState.Touchpad_F2_X = nx;
    targetState.Touchpad_F2_Y = ny;
  } else {
    targetState.Touchpad_F1_Active = 1;
    targetState.Touchpad_F1_X = nx;
    targetState.Touchpad_F1_Y = ny;
  }
}

window.addEventListener("pointermove", (e) => {
  if (!activeTouchpadPointers.has(e.pointerId)) return;
  const slot = activeTouchpadPointers.get(e.pointerId);
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);

  const tpMesh = nodes["Touchpad"];
  if (tpMesh) {
    const hits = raycaster.intersectObject(tpMesh, true);
    if (hits.length > 0) {
      updateTouchpadFromHitPoint(hits[0].point, slot);
      syncUIFromState();
      return;
    }
  }
  // Fallback if pointer drags slightly outside the touchpad mesh bounds while still holding click
  if (raycaster.ray.intersectPlane(touchpadPlane, planeIntersectPt)) {
    updateTouchpadFromHitPoint(planeIntersectPt, slot);
    syncUIFromState();
  }
});

function handlePointerEnd(e) {
  if (activeTouchpadPointers.has(e.pointerId)) {
    const slot = activeTouchpadPointers.get(e.pointerId);
    activeTouchpadPointers.delete(e.pointerId);
    if (slot === 2) {
      targetState.Touchpad_F2_Active = 0;
    } else {
      targetState.Touchpad_F1_Active = 0;
    }
    if (activeTouchpadPointers.size === 0) {
      targetState.Touchpad_Click = 0;
      if (clicked3DInput === "Touchpad_Click") clicked3DInput = null;
      controls.enabled = true;
    }
    syncUIFromState();
    return;
  }
  if (clicked3DInput) {
    targetState[clicked3DInput] = 0;
    clicked3DInput = null;
    controls.enabled = true;
    syncUIFromState();
  }
}

window.addEventListener("pointerup", handlePointerEnd);
window.addEventListener("pointercancel", handlePointerEnd);

// =========================================================================
// WebHID & Gamepad Support for DualShock 4 (Sony Vendor ID 0x054C)
// =========================================================================
const gpDot = document.getElementById("gp-dot");
const gpStatus = document.getElementById("gp-status");
const webhidBtn = document.getElementById("connect-webhid-btn");
const controllerInputToggle = document.getElementById(
  "controller-input-toggle",
);
const controllerInputLabel = document.getElementById("controller-input-label");

let activeHidDevice = null;
let gamepadConnected = false;
let controllerInputEnabled = false; // Off by default even when a controller is detected

function setControllerInputEnabled(enabled) {
  controllerInputEnabled = Boolean(enabled);
  if (controllerInputToggle) {
    controllerInputToggle.checked = controllerInputEnabled;
  }
  if (controllerInputLabel) {
    controllerInputLabel.textContent = controllerInputEnabled
      ? "Use Controller: On"
      : "Use Controller: Off";
  }
  if (controllerInputEnabled) {
    stopClipIfRunning();
    if (demoActive) {
      demoActive = false;
      document.getElementById("demo-loop-btn").classList.remove("active");
    }
  } else if (!demoActive && !activeClipAction) {
    for (const k of Object.keys(targetState)) targetState[k] = 0;
    syncUIFromState();
  }
}

if (controllerInputToggle) {
  controllerInputToggle.checked = false;
  controllerInputToggle.addEventListener("change", (e) => {
    setControllerInputEnabled(e.target.checked);
  });
}

const DS4_FILTERS = [
  { vendorId: 0x054c, productId: 0x05c4 }, // DualShock 4 v1
  { vendorId: 0x054c, productId: 0x09cc }, // DualShock 4 v2
  { vendorId: 0x054c, productId: 0x0ba0 }, // DualShock 4 USB Wireless Adapter
  { vendorId: 0x054c }, // Any Sony HID controller fallback
];

function normalizeByteAxis(byteVal, deadzone = 0.04) {
  const norm = (byteVal - 128) / 127.5;
  const clamped = Math.max(-1, Math.min(1, norm));
  return Math.abs(clamped) < deadzone ? 0 : clamped;
}

function handleDS4InputReport(event) {
  if (!controllerInputEnabled || demoActive || activeClipAction) return;
  const { data, reportId } = event;

  // Determine payload offset:
  // Report 0x01 (USB or minimal BT) starts axes at offset 0 of `data`.
  // Report 0x11..0x19 (Extended Bluetooth) has 2 header bytes before the standard 0x01 layout.
  let base = 0;
  if (reportId === 0x01) {
    base = 0;
  } else if (reportId >= 0x11 && reportId <= 0x19) {
    base = 2;
  } else if (data.byteLength >= 9) {
    base = 0;
  } else {
    return;
  }

  if (data.byteLength < base + 9) return;

  const lx = data.getUint8(base + 0);
  const ly = data.getUint8(base + 1);
  const rx = data.getUint8(base + 2);
  const ry = data.getUint8(base + 3);
  const b0 = data.getUint8(base + 4);
  const b1 = data.getUint8(base + 5);
  const b2 = data.getUint8(base + 6);
  const l2 = data.getUint8(base + 7);
  const r2 = data.getUint8(base + 8);

  // Analog sticks (invert Y so pushing stick up/forward is +Y)
  targetState.Stick_Left_X = normalizeByteAxis(lx);
  targetState.Stick_Left_Y = -normalizeByteAxis(ly);
  targetState.Stick_Right_X = normalizeByteAxis(rx);
  targetState.Stick_Right_Y = -normalizeByteAxis(ry);

  // D-Pad hat switch (lower 4 bits of b0: 0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW, 8/0x0F=Released)
  const hat = b0 & 0x0f;
  targetState.DPad_Up = hat === 0 || hat === 1 || hat === 7 ? 1 : 0;
  targetState.DPad_Right = hat === 1 || hat === 2 || hat === 3 ? 1 : 0;
  targetState.DPad_Down = hat === 3 || hat === 4 || hat === 5 ? 1 : 0;
  targetState.DPad_Left = hat === 5 || hat === 6 || hat === 7 ? 1 : 0;

  // Face buttons (upper 4 bits of b0)
  targetState.Button_Square = b0 & 0x10 ? 1 : 0;
  targetState.Button_Cross = b0 & 0x20 ? 1 : 0;
  targetState.Button_Circle = b0 & 0x40 ? 1 : 0;
  targetState.Button_Triangle = b0 & 0x80 ? 1 : 0;

  // Shoulder bumpers, Share/Options, L3/R3 (b1)
  targetState.Bumper_L1 = b1 & 0x01 ? 1 : 0;
  targetState.Bumper_R1 = b1 & 0x02 ? 1 : 0;
  targetState.Button_Share = b1 & 0x10 ? 1 : 0;
  targetState.Button_Options = b1 & 0x20 ? 1 : 0;
  targetState.Stick_Left_Click = b1 & 0x40 ? 1 : 0;
  targetState.Stick_Right_Click = b1 & 0x80 ? 1 : 0;

  // PS button (b2 bit 0) & Touchpad physical click (b2 bit 1)
  targetState.Button_PS = b2 & 0x01 ? 1 : 0;
  targetState.Touchpad_Click = b2 & 0x02 ? 1 : 0;

  // Analog triggers L2 / R2 (0..255)
  targetState.Trigger_L2 = l2 / 255;
  targetState.Trigger_R2 = r2 / 255;

  // Touchpad 2-finger capacitive multi-touch coordinates (DualShock 4 resolution: 1920 x 942)
  // In report 0x01 (USB) / 0x11 (BT):
  //   Finger 1 touch data sits at base + 34..37 (4 bytes)
  //   Finger 2 touch data sits at base + 38..41 (4 bytes)
  if (data.byteLength >= base + 38) {
    const f1Status = data.getUint8(base + 34);
    const f1Active = (f1Status & 0x80) === 0;
    if (f1Active) {
      const b1XLow = data.getUint8(base + 35);
      const b1XY = data.getUint8(base + 36);
      const b1YHigh = data.getUint8(base + 37);
      const rawX1 = b1XLow | ((b1XY & 0x0f) << 8);
      const rawY1 = (b1XY >> 4) | (b1YHigh << 4);
      const normX1 = (rawX1 / 1919) * 2 - 1;
      const normY1 = 1 - (rawY1 / 941) * 2; // invert Y so top of touchpad is +1, bottom is -1
      targetState.Touchpad_F1_Active = 1;
      targetState.Touchpad_F1_X = Math.max(-1, Math.min(1, normX1));
      targetState.Touchpad_F1_Y = Math.max(-1, Math.min(1, normY1));
    } else {
      targetState.Touchpad_F1_Active = 0;
    }

    if (data.byteLength >= base + 42) {
      const f2Status = data.getUint8(base + 38);
      const f2Active = (f2Status & 0x80) === 0;
      if (f2Active) {
        const b2XLow = data.getUint8(base + 39);
        const b2XY = data.getUint8(base + 40);
        const b2YHigh = data.getUint8(base + 41);
        const rawX2 = b2XLow | ((b2XY & 0x0f) << 8);
        const rawY2 = (b2XY >> 4) | (b2YHigh << 4);
        const normX2 = (rawX2 / 1919) * 2 - 1;
        const normY2 = 1 - (rawY2 / 941) * 2;
        targetState.Touchpad_F2_Active = 1;
        targetState.Touchpad_F2_X = Math.max(-1, Math.min(1, normX2));
        targetState.Touchpad_F2_Y = Math.max(-1, Math.min(1, normY2));
      } else {
        targetState.Touchpad_F2_Active = 0;
      }
    } else {
      targetState.Touchpad_F2_Active = 0;
    }
  } else {
    targetState.Touchpad_F1_Active = 0;
    targetState.Touchpad_F2_Active = 0;
  }

  syncUIFromState();
}

async function attachHidDevice(device) {
  try {
    if (!device.opened) {
      await device.open();
    }
    if (activeHidDevice && activeHidDevice !== device) {
      activeHidDevice.removeEventListener("inputreport", handleDS4InputReport);
    }
    activeHidDevice = device;
    device.addEventListener("inputreport", handleDS4InputReport);

    gpDot.classList.remove("connected");
    gpDot.classList.add("webhid");
    gpStatus.textContent = `WebHID: ${device.productName || "DualShock 4"}`;
    webhidBtn.textContent = "WebHID Connected";
    webhidBtn.classList.add("connected");
  } catch (err) {
    console.error("Failed to open WebHID device:", err);
    gpStatus.textContent = `WebHID error: ${err.message}`;
  }
}

if ("hid" in navigator) {
  // Automatically reconnect previously granted WebHID devices (keeps Use Controller: Off by default)
  navigator.hid.getDevices().then((devices) => {
    const ds4 = devices.find((d) => d.vendorId === 0x054c) || devices[0];
    if (ds4) attachHidDevice(ds4);
  });

  navigator.hid.addEventListener("disconnect", (e) => {
    if (e.device === activeHidDevice) {
      activeHidDevice = null;
      gpDot.classList.remove("webhid");
      webhidBtn.textContent = "Connect DualShock 4 (WebHID)";
      webhidBtn.classList.remove("connected");
      gpStatus.textContent = "WebHID controller disconnected";
    }
  });

  webhidBtn.addEventListener("click", async () => {
    try {
      const devices = await navigator.hid.requestDevice({
        filters: DS4_FILTERS,
      });
      if (devices && devices.length > 0) {
        await attachHidDevice(devices[0]);
      }
    } catch (err) {
      console.error("WebHID request canceled or failed:", err);
    }
  });
} else {
  webhidBtn.disabled = true;
  webhidBtn.title =
    "WebHID is not supported in this browser (use Chromium/Chrome/Edge)";
  webhidBtn.textContent = "WebHID Unsupported";
}

// Fallback: HTML5 Gamepad API polling (used only when WebHID is not active)
function pollGamepad() {
  if (activeHidDevice) return; // WebHID takes priority when connected
  const gamepads = navigator.getGamepads ? navigator.getGamepads() : [];
  let gp = null;
  for (const pad of gamepads) {
    if (pad && pad.connected) {
      gp = pad;
      break;
    }
  }
  if (!gp) {
    if (gamepadConnected) {
      gamepadConnected = false;
      gpDot.classList.remove("connected");
      gpStatus.textContent = "No controller connected";
    }
    return;
  }
  if (!gamepadConnected) {
    gamepadConnected = true;
    gpDot.classList.add("connected");
    gpStatus.textContent = `Gamepad API: ${gp.id}`;
  }
  if (!controllerInputEnabled || demoActive || activeClipAction) return;

  const b = gp.buttons;
  if (b.length >= 17) {
    targetState.Button_Cross = b[0].value;
    targetState.Button_Circle = b[1].value;
    targetState.Button_Square = b[2].value;
    targetState.Button_Triangle = b[3].value;
    targetState.Bumper_L1 = b[4].value;
    targetState.Bumper_R1 = b[5].value;
    targetState.Trigger_L2 = b[6].value;
    targetState.Trigger_R2 = b[7].value;
    targetState.Button_Share = b[8].value;
    targetState.Button_Options = b[9].value;
    targetState.Stick_Left_Click = b[10].value;
    targetState.Stick_Right_Click = b[11].value;
    targetState.DPad_Up = b[12].value;
    targetState.DPad_Down = b[13].value;
    targetState.DPad_Left = b[14].value;
    targetState.DPad_Right = b[15].value;
    targetState.Button_PS = b[16].value;
    if (b.length >= 18) {
      targetState.Touchpad_Click = b[17].value;
    }
  }
  if (gp.axes.length >= 4) {
    targetState.Stick_Left_X = gp.axes[0];
    targetState.Stick_Left_Y = -gp.axes[1]; // invert Y so up is +1
    targetState.Stick_Right_X = gp.axes[2];
    targetState.Stick_Right_Y = -gp.axes[3];
  }
  syncUIFromState();
}

const clock = new THREE.Clock();

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  const elapsed = clock.getElapsedTime();

  pollGamepad();

  if (demoActive) {
    updateDemoState(targetState, elapsed);
    syncUIFromState();
  }

  if (activeClipAction && mixer) {
    if (!activeClipAction.isRunning()) {
      activeClipAction = null;
    } else {
      mixer.update(dt);
    }
  }

  if (!activeClipAction) {
    updateProceduralAnimations(inputState, targetState, nodes, restPos, dt);
  }

  controls.update();
  renderer.render(scene, camera);
}

animate();

window.addEventListener("resize", () => {
  camera.aspect = container.clientWidth / container.clientHeight;
  camera.updateProjectionMatrix();
  const spec = QUALITY_TIERS[currentQuality] || QUALITY_TIERS.low;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, spec.maxPixelRatio));
  renderer.setSize(container.clientWidth, container.clientHeight);
});
