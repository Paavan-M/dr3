// Scroll story on the main page. Everything here is an illustration built in code:
// a sample building that turns from a "drone camera view" into points,
// then into confidence colours, then shows the return flight.
import * as THREE from "three";

const $ = (id) => document.getElementById(id);
const clamp = (v) => Math.min(Math.max(v, 0), 1);
const ramp = (p, a, b) => clamp((p - a) / (b - a));          // 0 before a, 1 after b
const smooth = (t) => t * t * (3 - 2 * t);

// ---------- renderer, scene, camera ----------
const box = $("scene");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0d14);
scene.fog = new THREE.Fog(0x0b0d14, 120, 260);
const camera = new THREE.PerspectiveCamera(45, 1, 0.5, 600);
const TARGET = new THREE.Vector3(0, 14, 0);

scene.add(new THREE.HemisphereLight(0x9fb4c8, 0x2a2a24, 1.1));
const sun = new THREE.DirectionalLight(0xffd9a8, 2.4);      // low evening sun
sun.position.set(-50, 60, 40);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -70, right: 70, top: 70, bottom: -70 });
scene.add(sun);

// ---------- the sample site ----------
const BUILDINGS = [  // [x, y, z, width, height, depth] in metres, y is up
  [0, 18, 0, 14, 36, 14],
  [15, 7, -3, 16, 14, 12],
  [-12, 5, 9, 10, 10, 16],
  [0, 37.5, 0, 6, 3, 6],
];
const COL = {
  facade: [0.72, 0.70, 0.65], glass: [0.17, 0.24, 0.31], roof: [0.33, 0.33, 0.35],
  grass: [0.27, 0.36, 0.23], road: [0.24, 0.24, 0.26], tree: [0.17, 0.29, 0.16],
};
const isGlass = (u, v) => v > 2 && (u / 3) % 1 > 0.2 && (u / 3) % 1 < 0.8 && (v / 3.5) % 1 > 0.25 && (v / 3.5) % 1 < 0.75;
const isRoad = (x, z) => (z > 20 && z < 27) || (x < -26 && x > -33);

// One window cell drawn on a canvas, repeated across each wall.
function windowTexture(repeatU, repeatV) {
  const c = Object.assign(document.createElement("canvas"), { width: 60, height: 70 });
  const g = c.getContext("2d");
  g.fillStyle = "#b8b2a6"; g.fillRect(0, 0, 60, 70);
  g.fillStyle = "#2b3d4e"; g.fillRect(12, 17, 36, 35);
  g.fillStyle = "#3a5266"; g.fillRect(12, 17, 36, 10);       // sky reflection on the top of the glass
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(repeatU, repeatV);
  return t;
}

const solid = new THREE.Group();
const roofMat = new THREE.MeshStandardMaterial({ color: 0x55565a, roughness: 0.9, transparent: true });
for (const [x, y, z, w, h, d] of BUILDINGS) {
  const wall = (span) => new THREE.MeshStandardMaterial({ map: windowTexture(span / 3, h / 3.5), roughness: 0.8, transparent: true });
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), [wall(d), wall(d), roofMat, roofMat, wall(w), wall(w)]);
  mesh.position.set(x, y, z);
  mesh.castShadow = mesh.receiveShadow = true;
  solid.add(mesh);
}
const groundTex = (() => {
  const c = Object.assign(document.createElement("canvas"), { width: 256, height: 256 });
  const g = c.getContext("2d");
  g.fillStyle = "#3f5233"; g.fillRect(0, 0, 256, 256);
  g.fillStyle = "#38393c";
  for (let px = 0; px < 256; px++) for (let pz = 0; pz < 256; pz++) {
    if (isRoad(px / 256 * 160 - 80, pz / 256 * 160 - 80)) g.fillRect(px, pz, 1, 1);
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
})();
const ground = new THREE.Mesh(new THREE.PlaneGeometry(160, 160), new THREE.MeshStandardMaterial({ map: groundTex, roughness: 1, transparent: true }));
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
solid.add(ground);

const TREES = [];
const treeMat = new THREE.MeshStandardMaterial({ color: 0x2c4a28, flatShading: true, transparent: true });
for (let i = 0; i < 26; i++) {
  const a = i * 2.4, r = 28 + (i * 37 % 30);
  const x = Math.cos(a) * r, z = Math.sin(a) * r, size = 2.2 + (i % 3) * 0.6;
  if (isRoad(x, z)) continue;
  TREES.push([x, z, size]);
  const tree = new THREE.Mesh(new THREE.IcosahedronGeometry(size, 1), treeMat);
  tree.position.set(x, size + 1.5, z);
  tree.castShadow = true;
  solid.add(tree);
}
scene.add(solid);

// ---------- the same site as a point cloud ----------
// Confidence story: the drone flew 270 degrees around and never filmed the north (-z) side.
function confColor(c) {
  const [a, b, u] = c < 0.5 ? [[215, 48, 48], [215, 215, 60], c * 2] : [[215, 215, 60], [40, 179, 60], c * 2 - 1];
  return a.map((v, i) => (v + (b[i] - v) * u) / 255);
}
const pos = [], col = [], conf = [], scatter = [];
const jitter = (k) => (Math.random() - 0.5) * k;
function addPoint(p, c, confidence) {
  pos.push(...p);
  col.push(...c.map((v) => clamp(v + jitter(0.06))));
  conf.push(...confColor(clamp(confidence + jitter(0.15))));
  const r = 15 + Math.random() * 35, a = Math.random() * Math.PI * 2;
  scatter.push(Math.cos(a) * r, jitter(40) + 10, Math.sin(a) * r);
}
const DENSITY = 14;  // points per square metre on walls
for (const [x, y, z, w, h, d] of BUILDINGS) {
  const faces = [  // normal, and the face size along its two directions
    { n: [1, 0, 0], a: d, b: h }, { n: [-1, 0, 0], a: d, b: h },
    { n: [0, 0, 1], a: w, b: h }, { n: [0, 0, -1], a: w, b: h }, { n: [0, 1, 0], a: w, b: d },
  ];
  for (const { n, a, b } of faces) {
    const count = Math.round(a * b * DENSITY);
    for (let i = 0; i < count; i++) {
      const u = Math.random() * a, v = Math.random() * b;
      let p;
      if (n[1]) p = [x - w / 2 + u, y + h / 2, z - d / 2 + v];
      else if (n[0]) p = [x + n[0] * w / 2, y - h / 2 + v, z - d / 2 + u];
      else p = [x - w / 2 + u, y - h / 2 + v, z + n[2] * d / 2];
      const glass = !n[1] && isGlass(u, v);
      let c = n[1] ? 0.9 : glass ? 0.5 : 0.85;              // glass reflects, so it matches badly
      if (n[2] === -1) c = 0.15;                             // the side never filmed
      if (n[0] === -1 && x > 5) c = Math.min(c, 0.35);       // wall squeezed against the tower
      addPoint(p, n[1] ? COL.roof : glass ? COL.glass : COL.facade, c);
    }
  }
}
for (let i = 0; i < 50000; i++) {
  const x = jitter(150), z = jitter(150);
  if (BUILDINGS.some(([bx, , bz, w, , d]) => Math.abs(x - bx) < w / 2 && Math.abs(z - bz) < d / 2)) continue;
  const behind = z < -10 && Math.abs(x) < 25;                // ground hidden behind the buildings
  addPoint([x, 0, z], isRoad(x, z) ? COL.road : COL.grass, behind ? 0.3 : 0.75);
}
for (const [x, z, r] of TREES) {
  for (let i = 0; i < r * r * 60; i++) {
    const d = new THREE.Vector3(jitter(2), jitter(2), jitter(2)).normalize().multiplyScalar(r);
    addPoint([x + d.x, r + 1.5 + d.y, z + d.z], COL.tree, 0.45);  // leaves move, so trees stay unsure
  }
}

const cloudGeo = new THREE.BufferGeometry();
cloudGeo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
cloudGeo.setAttribute("aColor", new THREE.Float32BufferAttribute(col, 3));
cloudGeo.setAttribute("aConf", new THREE.Float32BufferAttribute(conf, 3));
cloudGeo.setAttribute("aScatter", new THREE.Float32BufferAttribute(scatter, 3));
const uniforms = { uAssemble: { value: 0 }, uConf: { value: 0 }, uOpacity: { value: 0 }, uScale: { value: 1 } };
const cloud = new THREE.Points(cloudGeo, new THREE.ShaderMaterial({
  uniforms, transparent: true, depthWrite: false,
  vertexShader: `
    attribute vec3 aColor; attribute vec3 aConf; attribute vec3 aScatter;
    uniform float uAssemble; uniform float uConf; uniform float uScale;
    varying vec3 vColor;
    void main() {
      vec3 p = position + aScatter * (1.0 - uAssemble);    // points fly in from scattered spots
      vColor = mix(aColor, aConf, uConf);                   // real colour -> confidence colour
      vec4 mv = modelViewMatrix * vec4(p, 1.0);
      gl_PointSize = 0.3 * uScale / -mv.z;
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    uniform float uOpacity; varying vec3 vColor;
    void main() {
      if (length(gl_PointCoord - 0.5) > 0.5) discard;       // round points
      gl_FragColor = vec4(vColor, uOpacity);
    }`,
}));
scene.add(cloud);

// ---------- flight path, camera frames, and the return flight ----------
const R = 58, H = 34;
const orbit = (t) => new THREE.Vector3(Math.sin(t) * R, H, Math.cos(t) * R);
const COVERED = [-0.75 * Math.PI, 0.75 * Math.PI];
const pathPts = [], frusta = [];
for (let i = 0; i <= 120; i++) pathPts.push(orbit(COVERED[0] + (COVERED[1] - COVERED[0]) * i / 120));
for (let i = 0; i < 24; i++) {
  const p = orbit(COVERED[0] + (COVERED[1] - COVERED[0]) * (i + 0.5) / 24);
  const f = TARGET.clone().sub(p).normalize();
  const r = new THREE.Vector3().crossVectors(f, new THREE.Vector3(0, 1, 0)).normalize();
  const u = new THREE.Vector3().crossVectors(r, f);
  const corner = (a, b) => p.clone().addScaledVector(f, 3).addScaledVector(r, 2 * a).addScaledVector(u, 1.3 * b);
  const cs = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
  cs.forEach((c, k) => frusta.push(p, c, c, cs[(k + 1) % 4]));   // little camera pyramids
}
const lineMat = new THREE.LineBasicMaterial({ color: 0xeef0f5, transparent: true, opacity: 0 });
const path = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pathPts), lineMat);
const cams = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(frusta), lineMat);
const returnPts = [];
for (let i = 0; i <= 40; i++) returnPts.push(orbit(COVERED[1] + (2 * Math.PI - (COVERED[1] - COVERED[0])) * i / 40).setY(H + 4));
const returnMat = new THREE.LineDashedMaterial({ color: 0xf0a73a, dashSize: 3, gapSize: 2, transparent: true, opacity: 0 });
const returnPath = new THREE.Line(new THREE.BufferGeometry().setFromPoints(returnPts), returnMat);
returnPath.computeLineDistances();
scene.add(path, cams, returnPath);

// ---------- scroll choreography ----------
const steps = [...document.querySelectorAll(".step")];
const rail = [...document.querySelectorAll("#rail i")];
const solidMats = new Set();
solid.traverse((o) => o.material && [o.material].flat().forEach((m) => solidMats.add(m)));

function frame() {
  const rect = $("story").getBoundingClientRect();
  const p = clamp(-rect.top / (rect.height - innerHeight));  // 0 at the top of the story, 1 at its end

  const out = smooth(ramp(p, 0.08, 0.32));                   // pull out from the drone view
  const theta = 0.35 + p * 1.2 + smooth(ramp(p, 0.78, 0.95)) * 1.4;  // swing round to the north side at the end
  const radius = 52 + out * 52, height = 26 + out * 38;
  camera.position.set(Math.sin(theta) * radius, height, Math.cos(theta) * radius);
  camera.lookAt(TARGET.clone().setY(14 + out * 2));

  const toPoints = smooth(ramp(p, 0.3, 0.5));
  solidMats.forEach((m) => { m.opacity = 1 - toPoints; m.depthWrite = toPoints < 0.5; });
  solid.visible = toPoints < 1;
  uniforms.uOpacity.value = ramp(p, 0.28, 0.36);
  cloud.visible = uniforms.uOpacity.value > 0;
  uniforms.uAssemble.value = smooth(ramp(p, 0.28, 0.52));
  uniforms.uConf.value = smooth(ramp(p, 0.56, 0.7));
  lineMat.opacity = 0.35 * ramp(p, 0.14, 0.26);
  returnMat.opacity = ramp(p, 0.8, 0.9);

  $("hud").style.opacity = 1 - ramp(p, 0.04, 0.12);
  $("scene-legend").style.opacity = ramp(p, 0.58, 0.66);
  const active = steps.reduce((k, s, i) => (p >= Number(s.dataset.from) ? i : k), 0);
  steps.forEach((s, i) => s.classList.toggle("on", i === active));
  rail.forEach((r, i) => r.classList.toggle("on", i <= active));

  renderer.render(scene, camera);
}

function resize() {
  renderer.setSize(box.clientWidth, box.clientHeight);
  camera.aspect = box.clientWidth / box.clientHeight;
  // wide screens: push the building right of centre so the text on the left sits on empty sky
  const w = box.clientWidth, h = box.clientHeight;
  if (w > 800) camera.setViewOffset(w, h, -w * 0.16, 0, w, h); else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  uniforms.uScale.value = renderer.domElement.height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
  frame();
}
addEventListener("scroll", () => requestAnimationFrame(frame), { passive: true });
addEventListener("resize", resize);
resize();
