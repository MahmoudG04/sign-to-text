// J and Z are the two ASL letters signed with movement.
// J = the I hand shape (little finger up), the wrist twists and the little finger draws a hook.
// Z = a pointing index finger drawing a Z in the air (right, diagonal back-left, right).
// The app ignores the model's still-picture guesses for J and Z and only types them
// when this file sees the movement. Distances are measured in "hand sizes"
// (wrist to middle knuckle), so it works close to or far from the camera.

const WINDOW_MS = 1400;
const J_SHAPES = ["I", "Y"];
const Z_SHAPES = ["D", "G", "X", "L", "K", "P", "Q", "R", "U"];

function pathLength(pts) {
  let len = 0;
  for (let i = 1; i < pts.length; i++) len += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
  return len;
}

export class MotionDetector {
  constructor() {
    this.track = [];
    this.cooldownUntil = 0;
    this.lastTrail = null;          // { points, until } – drawn on the video after a hit
  }

  reset() { this.track = []; }

  // lms = MediaPipe landmarks (0..1), w/h = picture size, raw = model's letter this frame
  update(lms, w, h, raw, now) {
    const px = (i) => ({ x: lms[i].x * w, y: lms[i].y * h });
    const wrist = px(0), knuckle = px(9);
    const size = Math.hypot(knuckle.x - wrist.x, knuckle.y - wrist.y) || 1;
    this.track.push({ t: now, raw, wrist, pinky: px(20), index: px(8), size });
    while (this.track.length && now - this.track[0].t > WINDOW_MS) this.track.shift();
    if (now < this.cooldownUntil || this.track.length < 12) return null;

    if (this.isJ()) return this.hit("J", "pinky", now);
    if (this.isZ()) return this.hit("Z", "index", now);
    return null;
  }

  hit(letter, finger, now) {
    this.lastTrail = { points: this.track.map((p) => p[finger]), until: now + 900 };
    this.cooldownUntil = now + 1500;
    this.track = [];
    return letter;
  }

  share(letters, part = this.track) {
    return part.filter((p) => letters.includes(p.raw)).length / part.length;
  }

  handSize() {
    return this.track.reduce((s, p) => s + p.size, 0) / this.track.length;
  }

  isJ() {
    const n = this.track.length;
    const start = this.track.slice(0, Math.ceil(n / 3));
    if (this.share(J_SHAPES, start) < 0.7) return false;          // must start as an I

    const size = this.handSize();
    const pinky = this.track.map((p) => p.pinky);
    const wrist = this.track.map((p) => p.wrist);
    const pinkyLen = pathLength(pinky) / size;
    const wristLen = pathLength(wrist) / size;
    // The little finger must move clearly, and much more than the wrist.
    // (Lowering the whole hand moves the wrist just as much, so it doesn't count.)
    if (pinkyLen < 0.9 || wristLen > 0.6 * pinkyLen) return false;

    // Little finger relative to the wrist: it should go down first, then curve sideways.
    const rel = this.track.map((p) => ({ x: (p.pinky.x - p.wrist.x) / size, y: (p.pinky.y - p.wrist.y) / size }));
    const cut = Math.floor(n * 0.6);
    const a = rel[0], b = rel[cut], c = rel[n - 1];
    const downFirst = b.y - a.y > 0.25 && b.y - a.y > Math.abs(b.x - a.x) * 0.8;
    const thenSideways = Math.abs(c.x - b.x) > 0.15;
    return downFirst && thenSideways;
  }

  isZ() {
    if (this.share(Z_SHAPES) < 0.7) return false;                 // a pointing hand
    const size = this.handSize();
    const pts = this.track.map((p) => p.index);
    const len = pathLength(pts) / size;
    const dy = (pts[pts.length - 1].y - pts[0].y) / size;
    if (len < 1.6 || dy < 0.25 || dy > 2.0) return false;

    // count left/right strokes: Z needs right, back-left (diagonal), right = 3 strokes,
    // each at least 0.4 hand sizes wide
    const threshold = 0.4 * size;
    let dir = 0, ref = pts[0].x, strokes = 0;
    for (const p of pts) {
      const d = p.x - ref;
      if (dir >= 0 && d < -threshold) { dir = -1; strokes++; ref = p.x; }
      else if (dir <= 0 && d > threshold) { dir = 1; strokes++; ref = p.x; }
      else if ((dir > 0 && p.x > ref) || (dir < 0 && p.x < ref)) ref = p.x;
    }
    return strokes >= 3 && strokes <= 4;
  }
}
