// Shared code for the web app and the test page.
// Hand features and the neural network work exactly like the Python version
// (hand_features.py and the .tflite model), so the browser gives the same answers.

export const MP_VERSION = "0.10.21";
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const HAND_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

// Load MediaPipe's browser library from the CDN.
export async function loadVision() {
  let mod;
  try {
    mod = await import(`${MP_BASE}/vision_bundle.mjs`);
  } catch (e) {
    console.warn("vision_bundle.mjs failed, trying +esm", e);
    mod = await import(`${MP_BASE}/+esm`);
  }
  const vision = await mod.FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
  return { mod, vision };
}

// Create the hand tracker. mode = "VIDEO" for the camera, "IMAGE" for single pictures.
export async function createHandLandmarker({ mod, vision }, mode, minConfidence = 0.5) {
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: HAND_MODEL, delegate },
    runningMode: mode,
    numHands: 1,
    minHandDetectionConfidence: minConfidence,
    minHandPresenceConfidence: minConfidence,
    minTrackingConfidence: 0.5,
  });
  try {
    return await mod.HandLandmarker.createFromOptions(vision, options("GPU"));
  } catch (e) {
    console.warn("GPU not available, using CPU", e);
    return await mod.HandLandmarker.createFromOptions(vision, options("CPU"));
  }
}

// Load model.json (made by export_web_model.py).
export async function loadModel(url = "model/model.json") {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (${response.status}). Run export_web_model.py first.`);
  const model = await response.json();
  model.layers = model.layers.map((l) => ({
    W: l.W.map((row) => Float32Array.from(row)),
    b: Float32Array.from(l.b),
  }));
  model.useZ = model.num_features === 63;
  return model;
}

// Same as calc_landmark_list + pre_process_landmark in hand_features.py:
// pixel coordinates (z uses the image width, like x), relative to the wrist,
// flattened, then scaled into -1..1.
export function handFeatures(landmarks, width, height, useZ) {
  const points = landmarks.map((lm) => {
    const x = Math.min(Math.trunc(lm.x * width), width - 1);
    const y = Math.min(Math.trunc(lm.y * height), height - 1);
    return useZ ? [x, y, lm.z * width] : [x, y];
  });
  const base = points[0].slice();
  const flat = [];
  for (const p of points) for (let i = 0; i < p.length; i++) flat.push(p[i] - base[i]);
  let maxValue = 0;
  for (const v of flat) maxValue = Math.max(maxValue, Math.abs(v));
  if (maxValue === 0) maxValue = 1;
  return flat.map((v) => v / maxValue);
}

// Run the neural network: Dense -> ReLU -> Dense -> ReLU -> Dense -> softmax.
export function predict(model, features) {
  let x = Float32Array.from(features);
  model.layers.forEach((layer, i) => {
    const out = new Float32Array(layer.b.length);
    for (let o = 0; o < out.length; o++) {
      const w = layer.W[o];
      let sum = layer.b[o];
      for (let k = 0; k < x.length; k++) sum += w[k] * x[k];
      out[o] = i < model.layers.length - 1 ? Math.max(sum, 0) : sum;
    }
    x = out;
  });
  let max = -Infinity;
  for (const v of x) max = Math.max(max, v);
  let total = 0;
  const probs = x.map((v) => { const e = Math.exp(v - max); total += e; return e; });
  return probs.map((v) => v / total);
}

export function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
  return best;
}
