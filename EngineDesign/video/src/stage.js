// NOELLE explainer: deterministic frame renderer. window.STAGE.frame(seg, t, T) draws one frame.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { SEGS } from './segments.js';

const W = 1920, H = 1080;
const C = { copper: '#d08850', cyan: '#4fc3f7', warm: '#ffb74d', text: '#e8edf5', muted: '#8ea0b8', red: '#ff7043', green: '#81c784' };
const D2R = Math.PI / 180;

// ---------- math helpers ----------
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const ss = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
export const lerp = (a, b, t) => a + (b - a) * t;
export function interp1(xs, ys, x) {
  if (x <= xs[0]) return ys[0];
  const n = xs.length; if (x >= xs[n - 1]) return ys[n - 1];
  let i = 1; while (xs[i] < x) i++;
  const f = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return ys[i - 1] + f * (ys[i] - ys[i - 1]);
}
const frac = x => x - Math.floor(x);
const hash = i => frac(Math.sin(i * 127.1 + 311.7) * 43758.5453);
function besselJ1(x) { let s = 0, term = x / 2; for (let k = 0; k < 25; k++) { s += term; term *= -(x * x / 4) / ((k + 1) * (k + 2)); } return s; }

// colormaps
const INFERNO = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
const DIVERG = [[33, 102, 172], [103, 169, 207], [209, 229, 240], [247, 247, 247], [253, 219, 199], [239, 138, 98], [178, 24, 43]];
function cmapS(map, v) { v = clamp(v) * (map.length - 1); const i = Math.min(Math.floor(v), map.length - 2), f = v - i;
  return [0, 1, 2].map(k => (map[i][k] + (map[i + 1][k] - map[i][k]) * f) / 255); }
const cmap = (map, v) => cmapS(map, v).map(c => Math.pow(c, 2.2)); // linear, for vertex colours
export function cssmap(name, v) { const c = cmapS(name === 'div' ? DIVERG : INFERNO, v); return `rgb(${c.map(x => Math.round(x * 255)).join(',')})`; }

// ---------- renderer ----------
const canvas = document.getElementById('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1); renderer.setSize(W, H, false);
renderer.localClippingEnabled = true;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
const camera = new THREE.PerspectiveCamera(30, W / H, 2, 8000);
camera.up.set(0, 0, 1);
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(500, -600, 900); scene.add(key);
const rim = new THREE.DirectionalLight(0x88aaff, 0.9); rim.position.set(-600, 500, 300); scene.add(rim);
scene.add(new THREE.AmbientLight(0x404a60, 0.6));
const clipPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 1e5);
const noClip = [];

// ---------- state ----------
const S = { data: null, bodies: [], groups: {}, ready: false };
window.STAGE = S;

function b64(s, T) { const bin = atob(s); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new T(u.buffer); }

function groupOf(id) { return id.split('#')[1].split('[')[0]; }

S.init = async function () {
  const built = await (await fetch('/built.json')).json();
  S.data = await (await fetch('/data.json')).json();
  const geoms = {};
  for (const [k, v] of Object.entries(built.shapes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(b64(v.positions, Float32Array), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(b64(v.normals, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(b64(v.indices, Uint32Array), 1));
    geoms[k] = g;
  }
  for (const b of built.bodies) {
    const grp = groupOf(b.id);
    const geo = b.file === 'chamber.part' ? geoms[b.shape] : geoms[b.shape];
    if (b.file === 'chamber.part' || b.file === 'faceplate.part') {
      const n = geo.attributes.position.count; geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3).fill(1), 3));
    }
    const base = new THREE.Color(b.color);
    const mat = new THREE.MeshStandardMaterial({ color: base, metalness: grp === 'chamber' ? 0.85 : 0.75, roughness: grp === 'chamber' ? 0.3 : 0.33, clippingPlanes: noClip, side: THREE.FrontSide });
    const back = new THREE.MeshBasicMaterial({ color: base.clone().multiplyScalar(0.55), side: THREE.BackSide, clippingPlanes: noClip });
    const m = new THREE.Mesh(geo, mat), mb = new THREE.Mesh(geo, back);
    const holder = new THREE.Group(); holder.add(m); holder.add(mb);
    const M = new THREE.Matrix4().fromArray(b.matrix);
    holder.matrixAutoUpdate = false; holder.userData.base = M;
    scene.add(holder);
    const rec = { id: b.id, grp, file: b.file, holder, mat, back, baseColor: base, M, geo };
    S.bodies.push(rec); (S.groups[grp] = S.groups[grp] || []).push(rec);
  }
  buildExtras();
  S.ready = true;
};

// ---------- extras: particles, plume, gas volume, stand, resonators ----------
let sprite;
function spriteTex() {
  const c = document.createElement('canvas'); c.width = c.height = 64; const x = c.getContext('2d');
  const g = x.createRadialGradient(32, 32, 0, 32, 32, 32); g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.4, 'rgba(255,255,255,.6)'); g.addColorStop(1, 'rgba(255,255,255,0)');
  x.fillStyle = g; x.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c);
}
function makePoints(n, size, color, additive = true) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  const m = new THREE.PointsMaterial({ size, map: sprite, vertexColors: true, transparent: true, depthWrite: false,
    blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending, sizeAttenuation: true, opacity: 1 });
  const p = new THREE.Points(g, m); p.frustumCulled = false; p.visible = false; scene.add(p); p.userData.color = new THREE.Color(color); return p;
}
const X = {};
const FACE_Z = 336.335;
const G0 = 7.5 * D2R;
export const ELEMS = [[0, 0]].concat([0, 1, 2, 3, 4, 5].map(k => [26 * Math.cos(G0 + k * 60 * D2R), 26 * Math.sin(G0 + k * 60 * D2R)]));

function lathe(prof, segs = 96) { return new THREE.LatheGeometry(prof.map(([r, z]) => new THREE.Vector2(r, z)), segs); }
function zUpLathe(prof, segs) { const g = lathe(prof, segs); g.rotateX(Math.PI / 2); return g; } // lathe is about Y; rotate so axis is Z

function buildExtras() {
  sprite = spriteTex();
  X.spray = makePoints(7 * 900, 1.6, '#7fd3ff');
  X.jets = makePoints(42 * 160, 1.3, '#f2f6ff');
  X.film = makePoints(12 * 220, 1.4, '#5fb8ff');
  X.torch = makePoints(1400, 3.2, '#ffa040');
  // plume: three additive lathe shells
  const plumeMat = (col, core, len) => new THREE.ShaderMaterial({
    uniforms: { time: { value: 0 }, amp: { value: 0 }, col: { value: new THREE.Color(col) }, core: { value: core }, len: { value: len } },
    vertexShader: `varying vec2 vUv; varying vec3 vN; varying vec3 vV; void main(){ vUv=uv; vec4 wp=modelMatrix*vec4(position,1.); vN=normalize(mat3(modelMatrix)*normal); vV=normalize(cameraPosition-wp.xyz); gl_Position=projectionMatrix*viewMatrix*wp; }`,
    fragmentShader: `uniform float time,amp,core,len; uniform vec3 col; varying vec2 vUv; varying vec3 vN; varying vec3 vV;
      void main(){ float v=vUv.y; float face=pow(abs(dot(normalize(vN),normalize(vV))),1.6);
        float fl=0.85+0.15*sin(time*37.+v*40.)*sin(time*23.+vUv.x*60.);
        float d=core*pow(max(0.,cos(6.2831*v*len/105.)),6.)*exp(-v*2.2);
        float fall=smoothstep(0.,0.03,v)*exp(-v*2.6);
        vec3 c=col*fall*fl + vec3(1.,.92,.75)*d;
        gl_FragColor=vec4(c*face*amp,1.); }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
  X.plume = new THREE.Group();
  const shells = [[[41, 0], [46, -60], [60, -250], [80, -520], [95, -720]], [[38, 0], [40, -60], [44, -240], [40, -420]], [[30, 0], [26, -100], [22, -260], [12, -380]]];
  const cols = [['#ff7a2a', 0.0, 720], ['#ffb24a', 0.4, 420], ['#fff0c0', 1.2, 380]];
  shells.forEach((pr, i) => { const prof = pr.map(([r, z]) => [r, -z]); // lathe v from top to bottom
    const g = lathe(prof.map(([r, z]) => [r, z]), 80); g.rotateX(-Math.PI / 2); // y-> -z
    const m = new THREE.Mesh(g, plumeMat(cols[i][0], cols[i][1], cols[i][2])); m.frustumCulled = false; X.plume.add(m); });
  X.plume.visible = false; scene.add(X.plume);
  // gas volume (inner contour) for acoustics / chamber glow
  const rw = S.data.wall.RW; const zs = rw.axes[0]; const n = rw.values.length; const prof = [];
  for (let i = 0; i < n; i++) { const z = zs[0] + (zs[1] - zs[0]) * i / (n - 1); if (z > FACE_Z) break; prof.push([rw.values[i] - 0.4, z]); }
  prof.push([0.01, FACE_Z]); prof.unshift([0.01, 0]);
  const gg = zUpLathe(prof, 128);
  gg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(gg.attributes.position.count * 3), 3));
  X.gas = new THREE.Mesh(gg, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.92, side: THREE.DoubleSide, depthWrite: true }));
  X.gas.visible = false; scene.add(X.gas);
  // 1T cross-section disc
  const dg = new THREE.CircleGeometry(53.5, 96, 0, Math.PI * 2); const dgs = new THREE.RingGeometry(0.01, 53.5, 128, 24);
  dgs.setAttribute('color', new THREE.BufferAttribute(new Float32Array(dgs.attributes.position.count * 3), 3));
  X.disc = new THREE.Mesh(dgs, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, transparent: true, opacity: 0.95 }));
  X.disc.visible = false; scene.add(X.disc); dg.dispose();
  // glow (chamber combustion) – additive version of gas shape
  X.glow = new THREE.Mesh(gg, new THREE.MeshBasicMaterial({ color: 0xff7a30, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
  X.glow.visible = false; scene.add(X.glow);
  // resonator markers
  X.res = new THREE.Group();
  for (let k = 0; k < 12; k++) { const a = (k * 30) * D2R; const m = new THREE.Mesh(new THREE.RingGeometry(4.2, 7.5, 32), new THREE.MeshBasicMaterial({ color: 0x4fc3f7, transparent: true, opacity: 0.9, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false }));
    m.position.set(46 * Math.cos(a), 46 * Math.sin(a), FACE_Z - 0.6); X.res.add(m); }
  X.res.visible = false; scene.add(X.res);
  // recirculation torus near the face corner
  X.recirc = new THREE.Mesh(new THREE.TorusGeometry(42, 9, 24, 96), new THREE.MeshBasicMaterial({ color: 0xff8a40, transparent: true, opacity: 0.45, blending: THREE.AdditiveBlending, depthWrite: false }));
  X.recirc.position.z = FACE_Z - 12; X.recirc.visible = false; scene.add(X.recirc);
  // test stand
  X.stand = new THREE.Group();
  const steel = new THREE.MeshStandardMaterial({ color: 0x3b4656, metalness: 0.6, roughness: 0.5 });
  const yel = new THREE.MeshStandardMaterial({ color: 0xc9a227, metalness: 0.3, roughness: 0.6 });
  const box = (sx, sy, sz, x, y, z, m = steel) => { const b = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), m); b.position.set(x, y, z); X.stand.add(b); };
  box(30, 30, 1300, -300, 0, -220); box(30, 30, 1300, 300, 0, -220); box(30, 30, 1300, -300, 260, -220); box(30, 30, 1300, 300, 260, -220);
  box(760, 420, 40, 0, 130, -880, new THREE.MeshStandardMaterial({ color: 0x2a3140, roughness: 0.9 }));
  box(660, 40, 40, 0, 0, 430); box(660, 40, 40, 0, 260, 430); box(40, 300, 40, -300, 130, 430); box(40, 300, 40, 300, 130, 430);
  box(250, 24, 24, 0, -102, 380, yel); box(250, 24, 24, 0, 102, 380, yel); // cross bars carrying the lugs
  box(40, 40, 60, 0, 0, 410, new THREE.MeshStandardMaterial({ color: 0x9aa4b0, metalness: 0.8, roughness: 0.25 })); // load cell (schematic)
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(6000, 6000), new THREE.MeshStandardMaterial({ color: 0x1a2232, roughness: 0.95, metalness: 0 }));
  ground.position.z = -1070;
  X.stand.visible = false; scene.add(X.stand);
}

// ---------- per-frame scene controls ----------
const tmpM = new THREE.Matrix4();
S.reset = function () {
  for (const b of S.bodies) { b.holder.visible = true; b.offset = [0, 0, 0]; b.rot = 0; b.scale = 1;
    b.mat.vertexColors = false; b.mat.color.copy(b.baseColor); b.mat.metalness = b.grp === 'chamber' ? 0.85 : 0.75; b.mat.roughness = 0.32;
    b.mat.emissive.setRGB(0, 0, 0); b.mat.opacity = 1; b.mat.envMapIntensity = 1; b.mat.toneMapped = true; b.mat.transparent = false; b.mat.depthWrite = true;
    b.mat.clippingPlanes = noClip; b.back.clippingPlanes = noClip; b.back.visible = true; b.back.vertexColors = false; b.back.color.copy(b.baseColor).multiplyScalar(0.55);
    b.mat.needsUpdate = true; b.back.needsUpdate = true; }
  for (const k of ['spray', 'jets', 'film', 'torch', 'plume', 'gas', 'disc', 'glow', 'res', 'recirc', 'stand']) X[k].visible = false;
  X.gas.material.depthWrite = true;
  clipPlane.constant = 1e5; camera.clearViewOffset(); camera.fov = 30; camera.updateProjectionMatrix();
  renderer.toneMappingExposure = 1.05;
  document.getElementById('ov').innerHTML = ''; document.getElementById('svg').innerHTML = '';
  const ch = document.getElementById('chart'); ch.style.display = 'none';
};
S.show = function (groups) { const set = new Set(groups); for (const b of S.bodies) b.holder.visible = set.has(b.grp) || set.has(b.id); };
S.section = function (y = 0, groups = null) { // keep y >= y0, see from -Y
  clipPlane.normal.set(0, 1, 0); clipPlane.constant = -y;
  for (const b of S.bodies) if (!groups || groups.includes(b.grp) || groups.includes(b.id)) { b.mat.clippingPlanes = [clipPlane]; b.back.clippingPlanes = [clipPlane]; b.mat.needsUpdate = b.back.needsUpdate = true; }
};
export const EXPLODE = { chamber: 0, faceplate: 110, inserts: 190, plugs: 235, seals: 255, dome: 320, dome_screws: 410, bolts: 470 };
S.explode = function (e, per = null) {
  for (const b of S.bodies) { const k = per && per[b.grp] !== undefined ? per[b.grp] : e; b.offset[2] += (EXPLODE[b.grp] || 0) * k; }
};
S.glowGroup = function (grp, amt, color = 0xff9a40) { for (const b of S.groups[grp] || []) b.mat.emissive.set(color).multiplyScalar(amt); };
S.fade = function (grps, op) { for (const b of S.bodies) if (grps.includes(b.grp)) { b.mat.transparent = true; b.mat.opacity = op; b.mat.depthWrite = op > 0.6; b.back.visible = op > 0.6; b.mat.needsUpdate = true; } };

S.colorChamber = function (fn, grp = 'chamber') { // fn(x,y,z) -> [r,g,b]
  for (const b of S.groups[grp]) {
    const pos = b.geo.attributes.position, col = b.geo.attributes.color; const off = b.M.elements;
    for (let i = 0; i < pos.count; i++) { const c = fn(pos.getX(i) + off[12], pos.getY(i) + off[13], pos.getZ(i) + off[14]); col.setXYZ(i, c[0], c[1], c[2]); }
    col.needsUpdate = true; b.mat.vertexColors = true; b.mat.color.setRGB(1, 1, 1); b.mat.metalness = 0.0; b.mat.roughness = 0.9; b.mat.envMapIntensity = 0.35; b.mat.toneMapped = false;
    b.back.vertexColors = true; b.back.color.setRGB(0.9, 0.9, 0.9); b.mat.needsUpdate = b.back.needsUpdate = true;
  }
};

S.cam = function ({ target = [0, 0, 170], dist = 900, az = -60, el = 15, fov = 30, shift = 0, roll = 0 }) {
  const a = az * D2R, e = el * D2R;
  camera.fov = fov;
  camera.position.set(target[0] + dist * Math.cos(e) * Math.cos(a), target[1] + dist * Math.cos(e) * Math.sin(a), target[2] + dist * Math.sin(e));
  camera.up.set(0, 0, 1); camera.lookAt(...target);
  if (shift) camera.setViewOffset(W, H, -shift, 0, W, H); else camera.clearViewOffset(); // shift<0: subject moves left
  camera.updateProjectionMatrix(); camera.updateMatrixWorld(true);
  // lights follow the camera a little for consistent look
  key.position.copy(camera.position).add(new THREE.Vector3(200, 0, 600));
};
S.project = function (p) { const v = new THREE.Vector3(...p).project(camera); return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H, v.z]; };

// particle systems (deterministic in t)
S.spray = function (t, amt = 1, elems = [0, 1, 2, 3, 4, 5, 6]) {
  const p = X.spray, pos = p.geometry.attributes.position, col = p.geometry.attributes.color; const per = 900; const half = 28 * D2R; let k = 0;
  const c0 = new THREE.Color('#9fe0ff'), c1 = new THREE.Color('#2a7fd0');
  for (let e = 0; e < 7; e++) for (let i = 0; i < per; i++, k++) {
    if (!elems.includes(e) || hash(k * 3.1) > amt) { pos.setXYZ(k, 0, 0, -9999); continue; }
    const ph = frac(hash(k) + t * 1.6); const s = ph * 55; const th = hash(k * 7.3) * 6.2832 + s * 0.05;
    const hw = half + (hash(k * 1.7) - 0.5) * 0.12; const r = 0.7 + s * Math.tan(hw);
    const [ex, ey] = ELEMS[e];
    pos.setXYZ(k, ex + r * Math.cos(th), ey + r * Math.sin(th), FACE_Z - s * Math.cos(hw) * 0.95);
    const c = c0.clone().lerp(c1, ph); const f = (1 - ph) * 0.9 + 0.1; col.setXYZ(k, c.r * f, c.g * f, c.b * f);
  }
  pos.needsUpdate = col.needsUpdate = true; p.visible = true;
};
S.jets = function (t, amt = 1) {
  const p = X.jets, pos = p.geometry.attributes.position, col = p.geometry.attributes.color; let k = 0; const per = 160;
  for (let e = 0; e < 7; e++) for (let j = 0; j < 6; j++) { const pa = G0 + 30 * D2R + j * 60 * D2R; const [ex, ey] = ELEMS[e];
    for (let i = 0; i < per; i++, k++) {
      if (hash(k * 5.3) > amt) { pos.setXYZ(k, 0, 0, -9999); continue; }
      const ph = frac(hash(k) + t * 2.4); const s = ph * 26; const jitter = (hash(k * 9.1) - 0.5) * 0.5;
      const r = 7.5 - s * Math.sin(20 * D2R) + jitter;
      pos.setXYZ(k, ex + r * Math.cos(pa) + jitter, ey + r * Math.sin(pa) + jitter, FACE_Z - s * Math.cos(20 * D2R));
      const f = 1 - ph * 0.8; col.setXYZ(k, f, f, f * 1.05);
    } }
  pos.needsUpdate = col.needsUpdate = true; p.visible = true;
};
S.film = function (t, amt = 1) {
  const p = X.film, pos = p.geometry.attributes.position, col = p.geometry.attributes.color; let k = 0;
  for (let h = 0; h < 12; h++) { const a = (15 + h * 30) * D2R;
    for (let i = 0; i < 220; i++, k++) {
      if (hash(k * 2.9) > amt) { pos.setXYZ(k, 0, 0, -9999); continue; }
      const ph = frac(hash(k) + t * 0.9); const s = ph * 140; const spread = (hash(k * 4.4) - 0.5) * (0.06 + s * 0.004);
      const r = Math.min(51.5 + s * 0.06, 53.4);
      pos.setXYZ(k, r * Math.cos(a + spread), r * Math.sin(a + spread), FACE_Z - s);
      const f = 1 - ph; col.setXYZ(k, 0.35 * f, 0.7 * f, 1.0 * f);
    } }
  pos.needsUpdate = col.needsUpdate = true; p.visible = true;
};
S.torch = function (t, amt = 1) { // igniter at -Y, 15 mm below face, aimed 45 deg up and inward
  const p = X.torch, pos = p.geometry.attributes.position, col = p.geometry.attributes.color;
  for (let k = 0; k < 1400; k++) {
    if (hash(k * 1.3) > amt) { pos.setXYZ(k, 0, 0, -9999); continue; }
    const ph = frac(hash(k) + t * 3.0); const s = ph * 45; const j = (hash(k * 8.8) - 0.5) * (2 + s * 0.5), j2 = (hash(k * 6.1) - 0.5) * (2 + s * 0.5);
    pos.setXYZ(k, j, -54 + s * 0.707, FACE_Z - 15 + s * 0.6 + j2);
    const c = new THREE.Color().setHSL(0.09 - ph * 0.06, 1, 0.6 - ph * 0.35); col.setXYZ(k, c.r, c.g, c.b);
  }
  pos.needsUpdate = col.needsUpdate = true; p.visible = true;
};
S.plume = function (t, amp = 1, scale = 1) { X.plume.visible = amp > 0.001; X.plume.scale.set(1, 1, scale);
  X.plume.children.forEach(m => { m.material.uniforms.time.value = t; m.material.uniforms.amp.value = amp; }); };
S.gasColor = function (fn, op = 0.92) { const g = X.gas.geometry, pos = g.attributes.position, col = g.attributes.color;
  for (let i = 0; i < pos.count; i++) { const c = fn(pos.getX(i), pos.getY(i), pos.getZ(i)); col.setXYZ(i, c[0], c[1], c[2]); }
  col.needsUpdate = true; X.gas.visible = true; X.gas.material.opacity = op; };
S.discColor = function (z, fn) { const g = X.disc.geometry, pos = g.attributes.position, col = g.attributes.color;
  for (let i = 0; i < pos.count; i++) { const c = fn(pos.getX(i), pos.getY(i)); col.setXYZ(i, c[0], c[1], c[2]); }
  col.needsUpdate = true; X.disc.position.z = z; X.disc.visible = true; };
S.X = X; S.cmap = cmap; S.INFERNO = INFERNO; S.DIVERG = DIVERG; S.besselJ1 = besselJ1; S.clipPlane = clipPlane; S.renderer = renderer;

function applyTransforms() {
  for (const b of S.bodies) {
    const m = b.M.clone();
    if (b.rot || b.scale !== 1) { const c = new THREE.Vector3().setFromMatrixPosition(m);
      m.multiply(new THREE.Matrix4().makeRotationZ(b.rot)).multiply(new THREE.Matrix4().makeScale(b.scale, b.scale, b.scale)); }
    tmpM.makeTranslation(...b.offset); b.holder.matrix.copy(tmpM.multiply(m)); b.holder.matrixWorldNeedsUpdate = true;
  }
}

// ---------- overlay helpers ----------
const ov = () => document.getElementById('ov');
S.el = function (html, style, op = 1, dy = 0, cls = 'card') {
  const d = document.createElement('div'); d.className = cls; d.innerHTML = html;
  Object.assign(d.style, style); d.style.opacity = op; if (dy) d.style.transform = `translateY(${dy}px)`; ov().appendChild(d); return d;
};
// card visible between tIn and tOut (seconds), with fades
S.card = function (t, tIn, tOut, html, style, cls = 'card') {
  const a = ss(tIn, tIn + 0.5, t) * (1 - ss(tOut - 0.5, tOut, t)); if (a <= 0.001) return null;
  return S.el(html, style, a, (1 - ss(tIn, tIn + 0.5, t)) * 18, cls);
};
S.chip = function (t, T, num, title) { const a = ss(0.2, 0.9, t) * (1 - ss(T - 0.6, T - 0.1, t));
  S.el(`<span class="n">${num}</span><span class="t">${title}</span>`, {}, a, 0, 'chip'); };
S.label = function (t, tIn, tOut, p3, html, dx, dy) { // leader-line callout to a 3D point
  const a = ss(tIn, tIn + 0.5, t) * (1 - ss(tOut - 0.5, tOut, t)); if (a <= 0.001) return;
  const [x, y] = S.project(p3); const lx = x + dx, ly = y + dy;
  const svg = document.getElementById('svg');
  svg.insertAdjacentHTML('beforeend', `<g opacity="${a}"><circle cx="${x}" cy="${y}" r="6" fill="none" stroke="#ffcf99" stroke-width="2.5"/><line x1="${x}" y1="${y}" x2="${lx}" y2="${ly}" stroke="#ffcf99" stroke-width="2"/></g>`);
  const d = S.el(html, { left: lx + 'px', top: ly + 'px' }, a, 0, 'lbl');
  d.style.transform = `translate(${dx < 0 ? '-100%' : '0'}, -50%)`;
};
S.svg = function (s) { document.getElementById('svg').insertAdjacentHTML('beforeend', s); };
S.colorbar = function (x, y, w, h, lo, hi, unit, title, map = 'inf', op = 1) {
  let stops = ''; for (let i = 0; i <= 10; i++) stops += `<stop offset="${i / 10}" stop-color="${cssmap(map === 'div' ? 'div' : 'inf', 1 - i / 10)}"/>`;
  const id = 'cb' + Math.round(x + y);
  S.svg(`<g opacity="${op}"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">${stops}</linearGradient></defs>
    <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="url(#${id})" rx="4"/>
    <text x="${x + w + 10}" y="${y + 16}" fill="#e8edf5" font-size="20">${hi}${unit}</text>
    <text x="${x + w + 10}" y="${y + h}" fill="#e8edf5" font-size="20">${lo}${unit}</text>
    <text x="${x}" y="${y - 14}" fill="#8ea0b8" font-size="19">${title}</text></g>`);
};

// ---------- chart (canvas 2D) ----------
S.chart = function (box, spec, prog = 1, op = 1) {
  const cv = document.getElementById('chart'); const [x0, y0, w, h] = box;
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  cv.style.left = x0 + 'px'; cv.style.top = y0 + 'px'; cv.style.display = op > 0.001 ? 'block' : 'none'; cv.style.opacity = op;
  const g = cv.getContext('2d'); g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(14,24,44,.86)'; g.strokeStyle = 'rgba(208,136,80,.45)'; g.lineWidth = 1.5;
  rr(g, 1, 1, w - 2, h - 2, 14); g.fill(); g.stroke();
  const L = 96, R = 30, Tm = spec.title ? 64 : 30, B = 74; const pw = w - L - R, ph = h - Tm - B;
  g.font = '600 24px Inter'; g.fillStyle = '#d08850'; if (spec.title) g.fillText(spec.title, 24, 40);
  const [xa, xb] = spec.x, [ya, yb] = spec.y; const ly = spec.logy, lx = spec.logx;
  const fx = v => L + (lx ? (Math.log10(v) - Math.log10(xa)) / (Math.log10(xb) - Math.log10(xa)) : (v - xa) / (xb - xa)) * pw;
  const fy = v => Tm + ph - (ly ? (Math.log10(v) - Math.log10(ya)) / (Math.log10(yb) - Math.log10(ya)) : (v - ya) / (yb - ya)) * ph;
  g.font = '19px Inter'; g.fillStyle = '#8ea0b8'; g.strokeStyle = 'rgba(142,160,184,.18)'; g.lineWidth = 1;
  for (const v of spec.xt || []) { const X_ = fx(v); g.beginPath(); g.moveTo(X_, Tm); g.lineTo(X_, Tm + ph); g.stroke(); g.textAlign = 'center'; g.fillText(fmt(v), X_, Tm + ph + 26); }
  for (const v of spec.yt || []) { const Y_ = fy(v); g.beginPath(); g.moveTo(L, Y_); g.lineTo(L + pw, Y_); g.stroke(); g.textAlign = 'right'; g.fillText(fmt(v), L - 10, Y_ + 6); }
  g.textAlign = 'center'; g.fillStyle = '#c5d0de'; g.font = '20px Inter'; g.fillText(spec.xl || '', L + pw / 2, h - 18);
  g.save(); g.translate(24, Tm + ph / 2); g.rotate(-Math.PI / 2); g.fillText(spec.yl || '', 0, 0); g.restore();
  g.save(); g.beginPath(); g.rect(L, Tm - 4, pw * (spec.reveal === false ? 1 : clamp(prog)), ph + 8); g.clip();
  for (const s of spec.series || []) {
    g.strokeStyle = s.color; g.lineWidth = s.w || 3.5; g.setLineDash(s.dash || []); g.beginPath();
    s.x.forEach((xv, i) => { if (s.y[i] == null) return; const X_ = fx(xv), Y_ = fy(s.y[i]); i && s.y[i - 1] != null ? g.lineTo(X_, Y_) : g.moveTo(X_, Y_); }); g.stroke();
  }
  g.setLineDash([]); g.restore();
  for (const b of spec.bars || []) { // {x, w, y, color, label}
    const hgt = clamp(prog * 1.3 - (b.delay || 0)); const yv = ya + (b.y - ya) * hgt;
    g.fillStyle = b.color; g.fillRect(fx(b.x - b.w / 2), fy(yv), fx(b.x + b.w / 2) - fx(b.x - b.w / 2), fy(ya) - fy(yv));
    g.fillStyle = '#e8edf5'; g.font = '600 21px Inter'; g.textAlign = 'center'; if (hgt > 0.95) g.fillText(b.label, fx(b.x), fy(yv) - 10);
    if (b.cat) { g.fillStyle = '#c5d0de'; g.font = '19px Inter'; g.fillText(b.cat, fx(b.x), Tm + ph + 26); }
  }
  for (const m of spec.marks || []) { if (prog < (m.at || 0)) continue; g.fillStyle = m.color || '#ffcf99'; g.strokeStyle = m.color || '#ffcf99';
    if (m.vx !== undefined) { g.setLineDash([6, 6]); g.lineWidth = 2; g.beginPath(); g.moveTo(fx(m.vx), Tm); g.lineTo(fx(m.vx), Tm + ph); g.stroke(); g.setLineDash([]); }
    if (m.hy !== undefined) { g.setLineDash([6, 6]); g.lineWidth = 2; g.beginPath(); g.moveTo(L, fy(m.hy)); g.lineTo(L + pw, fy(m.hy)); g.stroke(); g.setLineDash([]); }
    if (m.px !== undefined) { g.beginPath(); g.arc(fx(m.px), fy(m.py), 8, 0, 7); g.fill(); }
    if (m.text) { g.font = '600 20px Inter'; g.textAlign = m.align || 'left'; const yy = m.ty ?? m.py ?? m.hy; g.fillText(m.text, fx(m.tx ?? m.px ?? m.vx) + (m.dx || 10), (yy === undefined ? Tm : fy(yy)) + (m.dy || -10)); } }
  let ly0 = Tm + 14; g.textAlign = 'left';
  for (const s of (spec.series || []).filter(s => s.label)) { g.fillStyle = s.color; g.fillRect(L + pw - 280, ly0, 26, 5); g.fillStyle = '#e8edf5'; g.font = '19px Inter'; g.fillText(s.label, L + pw - 246, ly0 + 8); ly0 += 30; }
};
function rr(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }
function fmt(v) { if (v >= 1e4 && Math.log10(v) % 1 === 0) return '10' + String(Math.log10(v)).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('');
  if (v > 0 && v <= 1e-3 && Math.abs(Math.log10(v) % 1) < 1e-9) return '10⁻' + String(-Math.round(Math.log10(v))).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join(''); if (Math.abs(v) >= 1000 && v % 1000 === 0) return (v / 1000) + 'k'; if (Math.abs(v) < 0.01 && v !== 0) return v.toExponential(0); return String(+v.toFixed(3)); }

// cue: time (s) at which the sentence containing `word` starts in segment seg
S.cue = function (seg, word, fb = 0) { const m = S.data.narr.find(x => x.id === seg); if (!m) return fb;
  const s = m.subs.find(x => x[2].toLowerCase().includes(word.toLowerCase())); return s ? s[0] : fb; };

S.frame = function (seg, t, T) {
  S.reset();
  const fn = SEGS[seg]; fn(S, t, T);
  const blk = clamp(1 - Math.min(ss(0, 0.45, t), 1 - ss(T - 0.45, T, t)));
  if (blk > 0.001) S.el('', { left: 0, top: 0, width: W + 'px', height: H + 'px', background: '#000', padding: 0, border: 0, borderRadius: 0 }, blk, 0, 'card');
  applyTransforms();
  renderer.render(scene, camera);
  return true;
};
S.init().then(() => { window.STAGE_READY = true; }).catch(e => { window.STAGE_ERR = String(e.stack || e); });
