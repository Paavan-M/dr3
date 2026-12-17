import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { MTLLoader } from "three/addons/loaders/MTLLoader.js";
import { clamp, smooth, getJSON, fetchPoints, extent } from "./points.js";

const $ = (id) => document.getElementById(id);
const LABELS = {
  photo: "3D model",
  mesh: "Surface",
  textured: "Photo texture",
  confidence: "Confidence",
  debris: "Disaster map",
};
const KINDS = { "3d": "3D models", disaster: "Disaster sites" };
const calm = matchMedia("(prefers-reduced-motion: reduce)");

// ---------- 3D viewer ----------
const box = $("canvas");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f0f10);
scene.add(new THREE.HemisphereLight(0xffffff, 0x333333, 2.5));
const camera = new THREE.PerspectiveCamera(50, 1, 0.005, 50);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = !calm.matches;         // turns slowly until someone takes over
controls.autoRotateSpeed = 0.6;
controls.addEventListener("start", () => { controls.autoRotate = false; stopReplay(); });

// One cloud for every view. The server always sends the same number of points, so switching
// views moves each point from its old place and colour to the new one.
const uniforms = { uMove: { value: 1 }, uShow: { value: 1 }, uSizeA: { value: 0.004 }, uSizeB: { value: 0.004 }, uScale: { value: 1 } };
const geometry = new THREE.BufferGeometry();
const cloud = new THREE.Points(geometry, new THREE.ShaderMaterial({
  uniforms,
  vertexShader: `
    attribute vec3 aFrom; attribute vec3 cFrom; attribute vec3 cTo; attribute vec4 aDrift;
    uniform float uMove; uniform float uSizeA; uniform float uSizeB; uniform float uScale;
    varying vec3 vColor; varying float vSeed;
    void main() {
      float t = smoothstep(0.0, 1.0, clamp(uMove * 1.4 - aDrift.w * 0.4, 0.0, 1.0));   // points leave at slightly different times
      vec3 p = mix(aFrom, position, t) + aDrift.xyz * sin(3.14159265 * t);             // and loosen up on the way
      vColor = mix(cFrom, cTo, t);
      vSeed = aDrift.w;
      vec4 mv = modelViewMatrix * vec4(p, 1.0);
      gl_PointSize = clamp(mix(uSizeA, uSizeB, t) * uScale / -mv.z, 1.0, 24.0);
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    uniform float uShow; varying vec3 vColor; varying float vSeed;
    void main() {
      if (vSeed > uShow || length(gl_PointCoord - 0.5) > 0.5) discard;   // round points, dissolving into the surface
      gl_FragColor = vec4(vColor, 1.0);
    }`,
}));
cloud.frustumCulled = false;
cloud.visible = false;
scene.add(cloud);

let drift = null;
function flowTo({ xyz, rgb, count }) {
  const n = xyz.length / 3;
  if (!drift) {                             // first view: gather from a loose ball, like the story above
    drift = new Float32Array(n * 4);
    const start = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < 3; a++) {
        drift[i * 4 + a] = (Math.random() - 0.5) * 0.22;
        start[i * 3 + a] = xyz[i * 3 + a] + (Math.random() - 0.5) * 2.4;
      }
      drift[i * 4 + 3] = Math.random();
    }
    geometry.setAttribute("aDrift", new THREE.BufferAttribute(drift, 4));
    geometry.setAttribute("aFrom", new THREE.BufferAttribute(start, 3));
    geometry.setAttribute("cFrom", new THREE.BufferAttribute(rgb, 3, true));
  } else {                                  // start from wherever the points are now, even halfway through a move
    const { aFrom, position, cFrom, cTo } = geometry.attributes;
    const from = new Float32Array(n * 3), tint = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      const t = smooth(clamp(uniforms.uMove.value * 1.4 - drift[i * 4 + 3] * 0.4)), loose = Math.sin(Math.PI * t);
      for (let a = 0; a < 3; a++) {
        const k = i * 3 + a;
        from[k] = aFrom.array[k] + (position.array[k] - aFrom.array[k]) * t + drift[i * 4 + a] * loose;
        tint[k] = cFrom.array[k] + (cTo.array[k] - cFrom.array[k]) * t;
      }
    }
    uniforms.uSizeA.value += (uniforms.uSizeB.value - uniforms.uSizeA.value) * smooth(clamp(uniforms.uMove.value));
    geometry.dispose();                     // frees the old buffers on the graphics card
    geometry.setAttribute("aFrom", new THREE.BufferAttribute(from, 3));
    geometry.setAttribute("cFrom", new THREE.BufferAttribute(tint, 3, true));
  }
  geometry.setAttribute("position", new THREE.BufferAttribute(xyz, 3));
  geometry.setAttribute("cTo", new THREE.BufferAttribute(rgb, 3, true));
  uniforms.uSizeB.value = Math.min(Math.max(1.3 / Math.sqrt(count), 0.0028), 0.008);   // few points: draw them bigger
  uniforms.uMove.value = calm.matches ? 1 : 0;
  cloud.visible = true;
}

// Look at the middle of the model from behind and above, as the drone did, close enough to fill the view
function frameCamera(xyz, path) {
  let { middle, radius } = extent(xyz);
  const gap = (a, b) => Math.hypot(a[0] - b[0], a[2] - b[2]);
  const widest = Math.max(...path.map((p) => gap(p, path[0])));
  if (gap(path[0], path.at(-1)) < widest * 0.25) {            // the drone flew a circle: look at what it circled
    const centre = [0, 1, 2].map((a) => path.reduce((sum, p) => sum + p[a], 0) / path.length);
    middle = [centre[0], middle[1], centre[2]];
    radius = path.reduce((sum, p) => sum + gap(p, centre), 0) / path.length;
  }
  controls.target.fromArray(middle);
  camera.position.set(0, 0.6, 0.8).multiplyScalar(radius * 2.8 / Math.min(camera.aspect, 1)).add(controls.target);
}

// Replay: the camera travels the path the drone flew, then goes back to where it was
let replay = null;                          // { path, t, home, target }
function startReplay(path) {
  stopReplay();
  replay = { path, t: 0, home: camera.position.clone(), target: controls.target.clone() };
  controls.enabled = controls.autoRotate = false;
  $("replay").textContent = "Stop replay";
}
function stopReplay() {
  if (!replay) return;
  camera.position.copy(replay.home);
  controls.target.copy(replay.target);
  controls.enabled = true;
  replay = null;
  $("replay").textContent = "Replay flight";
}
function stepReplay(dt) {
  const { path } = replay;
  replay.t += dt / 14;                      // the whole flight in 14 seconds
  if (replay.t >= 1) return stopReplay();
  const at = replay.t * (path.length - 1), i = Math.min(Math.floor(at), path.length - 2);
  const v = path[i].map((x, k) => x + (path[i + 1][k] - x) * (at - i));
  camera.position.set(v[0], v[1], v[2]);
  camera.lookAt(v[0] + v[3], v[1] + v[4], v[2] + v[5]);
}

// Surface (or disaster layer) currently fading in, and the ones fading out
let solid = null;                           // { object, alpha, hidesCloud, flight }
const leaving = new Set();
const materials = (object) => { const all = []; object.traverse((o) => all.push(...[o.material ?? []].flat())); return all; };
function setAlpha({ object, alpha }) {
  for (const m of materials(object)) {
    m.userData.full ??= m.opacity;
    m.opacity = m.userData.full * smooth(alpha);
    const see = m.opacity < 1;
    if (m.transparent !== see) { m.transparent = see; m.needsUpdate = true; }
  }
}
function dismissSolid() {
  if (solid) leaving.add(solid);
  solid = null;
}
function present(object, hidesCloud, flight) {
  const entry = [...leaving].find((e) => e.object === object) ?? { object, alpha: 0, hidesCloud, flight };
  leaving.delete(entry);
  solid = entry;
  setAlpha(entry);
  scene.add(object);
}
function remove(entry) {
  leaving.delete(entry);
  scene.remove(entry.object);
  if (entry.flight === current) return;     // still cached for this flight
  entry.object.traverse((o) => o.geometry?.dispose());
  materials(entry.object).forEach((m) => { m.map?.dispose(); m.dispose(); });
}

const clock = new THREE.Clock();
let onScreen = true;
new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; }).observe(box);
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.1);
  if (!onScreen) return;
  uniforms.uMove.value = Math.min(uniforms.uMove.value + dt / 1.8, 1);
  const step = calm.matches ? 1 : dt / 0.6;
  for (const entry of leaving) {
    entry.alpha = Math.max(entry.alpha - step, 0);
    setAlpha(entry);
    if (entry.alpha === 0) remove(entry);
  }
  if (solid && solid.alpha < 1 && uniforms.uMove.value === 1) {   // wait until the points have arrived
    solid.alpha = Math.min(solid.alpha + step, 1);
    setAlpha(solid);
  }
  const cover = Math.max(0, ...[solid, ...leaving].filter((e) => e?.hidesCloud).map((e) => e.alpha));
  uniforms.uShow.value = 1 - clamp(cover * 2 - 1);                // surface fades in first, then the points dissolve
  if (replay) stepReplay(dt); else controls.update();
  renderer.render(scene, camera);
});

new ResizeObserver(() => {
  const { clientWidth: w, clientHeight: h } = box;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  uniforms.uScale.value = renderer.domElement.height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
}).observe(box);

// ---------- what can be shown ----------
async function fetchMesh(flight) {
  const g = await new PLYLoader().loadAsync(`api/mesh/${encodeURIComponent(flight)}`);
  g.computeVertexNormals();
  return new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide }));
}

async function fetchTextured(flight) {
  // OpenMVS result: .obj surface + .mtl list of materials + photo texture images
  const folder = `api/textured/${encodeURIComponent(flight)}/`;
  // OpenMVS writes "Tr 1" meaning solid; three.js reads it as fully see-through unless inverted
  const mtl = await new MTLLoader().setPath(folder).setMaterialOptions({ invertTrProperty: true, side: THREE.DoubleSide }).loadAsync("scene_textured.mtl");
  mtl.preload();
  const obj = await new OBJLoader().setMaterials(mtl).setPath(folder).loadAsync("scene_textured.obj");
  // the texture is thousands of tiny photo patches; mipmaps would blur them into dark noise
  obj.traverse((o) => { const map = o.material?.map; if (map) { map.generateMipmaps = false; map.minFilter = THREE.LinearFilter; } });
  return obj;
}

// Coloured ground squares + a pin for each person
const ZONE_COLOR = { "danger": 0xe5484d, "people at risk": 0xc45cff, "safe landing": 0x4cc38a };
async function fetchLayers(flight) {
  const group = new THREE.Group();
  const { people, zones } = await getJSON(`api/layers/${encodeURIComponent(flight)}`);
  for (const z of zones) {
    const tile = new THREE.Mesh(
      new THREE.PlaneGeometry(z.size * 0.9, z.size * 0.9),
      new THREE.MeshBasicMaterial({ color: ZONE_COLOR[z.zone], transparent: true, opacity: 0.45, side: THREE.DoubleSide, depthWrite: false, depthTest: false }));
    tile.renderOrder = 1;                              // always readable on top of the points
    tile.position.set(z.x, z.y, z.z);
    tile.lookAt(z.x + z.nx, z.y + z.ny, z.z + z.nz);   // lie flat on the ground
    group.add(tile);
  }
  const pinSize = (zones[0]?.size ?? 0.1) * 0.35;
  for (const p of people) {
    const pin = new THREE.Mesh(new THREE.SphereGeometry(pinSize, 16, 12), new THREE.MeshBasicMaterial({ color: 0xf0a73a, depthTest: false }));
    pin.renderOrder = 2;
    pin.position.set(p.x, p.y, p.z);
    group.add(pin);
  }
  return group;
}
const SOLIDS = { mesh: fetchMesh, textured: fetchTextured, debris: fetchLayers };

async function fetchSolid(flight, kind) {   // moved from model coordinates into viewer space
  const holder = new THREE.Group();
  holder.matrixAutoUpdate = false;
  holder.matrix.fromArray(flight.matrix);
  holder.add(await SOLIDS[kind](flight.name));
  return holder;
}

// ---------- switching views ----------
let current = null;                         // { name, matrix, cache }
let cloudShown = "", request = 0;

function cached(flight, key, load) {        // keep what was downloaded while this flight is open
  flight.cache[key] ??= load().catch((e) => { delete flight.cache[key]; throw e; });
  return flight.cache[key];
}

async function showView(flight, kind) {
  const mine = ++request;
  const stale = () => mine !== request;
  document.querySelectorAll(".tabs button").forEach((b) => {
    b.classList.toggle("on", b.dataset.kind === kind);
    b.setAttribute("aria-pressed", b.dataset.kind === kind);
  });
  $("legend").hidden = kind !== "confidence";
  $("zone-legend").hidden = kind !== "debris";
  $("view-note").textContent = "Loading";
  const cloudKind = kind === "confidence" || kind === "debris" ? kind : "photo";   // surfaces grow out of the photo points
  try {
    const points = await cached(flight, `points-${cloudKind}`, () => fetchPoints(flight.name, cloudKind));
    if (stale()) return;
    $("empty").hidden = true;
    if (flight.reframe) { frameCamera(points.xyz, flight.path); flight.reframe = false; }
    dismissSolid();
    const wanted = `${flight.name}/${cloudKind}`;
    if (cloudShown !== wanted) { flowTo(points); cloudShown = wanted; }
    if (SOLIDS[kind]) {
      const object = await cached(flight, kind, () => fetchSolid(flight, kind));
      if (stale()) return;
      present(object, kind !== "debris", flight);
    }
    $("view-note").textContent = kind === "mesh" || kind === "textured" ? "" : `${points.count.toLocaleString("en")} points`;
  } catch (e) {
    console.error(e);
    if (!stale()) $("view-note").textContent = "Could not load this view";
  }
}

// ---------- results ----------
// Same red -> yellow -> green ramp as the confidence points
function confColor(c) {
  const t = clamp(Number(c) || 0);
  const [a, b, u] = t < 0.5 ? [[215, 48, 48], [215, 215, 60], t * 2] : [[215, 215, 60], [40, 179, 60], t * 2 - 1];
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * u)).join(",")})`;
}
const title = (name) => { const s = name.replaceAll("_", " "); return s[0].toUpperCase() + s.slice(1); };
const ROWS = {
  images_used: ["Frames used", ""], sparse_points: ["Matched points", ""], dense_points: ["Dense points", ""],
  mean_reprojection_error_px: ["Average error", " px"], mean_track_length: ["Frames per point", ""],
  median_triangulation_angle_deg: ["Viewing angle", "°"], mean_confidence: ["Confidence", ""],
  reliable_points_pct: ["Reliable points", "%"], gps_alignment_error_m: ["GPS error", " m"], recapture_targets: ["Spots to fly again", ""],
};

let opening = 0;
async function loadFlight(name, kind) {
  const mine = ++opening, id = encodeURIComponent(name);
  const [report, plan, { matrix, path, ...available }] = await Promise.all([
    getJSON(`api/report/${id}`), getJSON(`api/targets/${id}`), getJSON(`api/available/${id}`),
  ]);
  if (mine !== opening) return;             // another flight was picked meanwhile
  const flight = { name, matrix, path, cache: {} };
  stopReplay();
  $("replay").hidden = path.length < 2;
  $("replay").onclick = () => (replay ? stopReplay() : startReplay(path));
  flight.reframe = current?.name !== name;  // same flight again: keep the angle the person chose
  current = flight;
  cloudShown = "";
  document.querySelectorAll(".flight").forEach((b) => b.classList.toggle("on", b.dataset.name === name));
  $("flight-title").textContent = title(name);
  $("flight-meta").textContent = kind === "disaster" ? "Disaster site" : "3D model";

  $("grade").textContent = report.grade;
  $("overall").textContent = `${report.overall_quality} of 1`;
  // coverage as one stacked bar: good / weak / poor share of the ground grid
  const cov = [["good", "#28b33c"], ["weak", "#d7d73c"], ["poor", "#d73030"]];
  $("cov").innerHTML = cov.map(([k, c]) => `<i style="flex:${report[`coverage_${k}_pct`] || 0};background:${c}"></i>`).join("");
  $("cov-key").textContent = `Coverage: ${cov.map(([k]) => `${k} ${report[`coverage_${k}_pct`]}%`).join(", ")}`;
  $("report").innerHTML = Object.entries(ROWS)
    .filter(([key]) => report[key] != null)
    .map(([key, [label, unit]]) => `<dt>${label}</dt><dd>${report[key].toLocaleString("en")}${unit}</dd>`)
    .join("");
  $("report-box").hidden = false;

  $("plan").innerHTML = plan
    .map((t, i) => `<tr><td>${t.priority ?? i + 1}</td><td>${t.points}</td><td><span class="dot" style="background:${confColor(t.conf)}"></span>${Number(t.conf).toFixed(2)}</td>
                 <td>${t.reason ?? ""}</td><td>${t.action ?? ""}</td></tr>`)
    .join("");
  $("plan-box").classList.toggle("short", !plan.some((t) => t.reason));   // no advice saved for this flight
  $("plan-box").hidden = !plan.length;

  $("tabs").replaceChildren(...Object.keys(LABELS).filter((k) => available[k]).map((k) => {
    const button = document.createElement("button");
    button.textContent = LABELS[k];
    button.dataset.kind = k;
    button.onclick = () => showView(flight, k);
    return button;
  }));
  showView(flight, "photo");
}

// ---------- upload + progress ----------
$("video").addEventListener("change", () => {
  const files = [...$("video").files];
  $("file-label").textContent = !files.length ? "Choose a video or photos" : files.length === 1 ? files[0].name : `${files.length} files`;
  $("start").disabled = !files.length;
});

const picked = (name) => document.querySelector(`input[name=${name}]:checked`).value;
$("start").addEventListener("click", async () => {
  const form = new FormData();
  for (const file of $("video").files) form.append("files", file);
  form.append("name", $("name").value);
  $("start").disabled = true;
  $("status").textContent = "Uploading";
  try {
    const res = await fetch(`api/upload?mode=${picked("mode")}&kind=${picked("kind")}`, { method: "POST", body: form });
    const reply = await res.json();
    if (!res.ok) throw new Error(typeof reply.detail === "string" ? reply.detail : "Upload failed, try again");
    watch(reply.flight);
  } catch (e) {
    $("status").textContent = e.message;
    $("start").disabled = false;
  }
});

function watch(name) {
  const timer = setInterval(async () => {
    const { state, step } = await getJSON(`api/status/${encodeURIComponent(name)}`);
    $("progress").hidden = state !== "running";
    $("progress").value = Number(step[1]) || 0;             // "[3/7] ..."
    $("status").textContent = state === "running" ? step || "Starting" : `${title(name)}: ${state}`;
    if (state === "done") { clearInterval(timer); await refreshFlights(); openFlight(name); }
    if (state === "failed") { clearInterval(timer); $("status").textContent += `, see data/${name}/pipeline.log`; }
  }, 3000);
}

// ---------- flights, grouped by kind ----------
let flights = [];
function openFlight(name) {
  loadFlight(name, flights.find((f) => f.name === name)?.kind)
    .catch((e) => { console.error(e); $("status").textContent = `Could not open ${title(name)}`; });
}

async function refreshFlights() {
  flights = await getJSON("api/flights");
  $("flights").replaceChildren(...Object.entries(KINDS).flatMap(([kind, label]) => {
    const group = flights.filter((f) => f.kind === kind);
    if (!group.length) return [];
    const heading = document.createElement("h3");
    heading.textContent = label;
    return [heading, ...group.map((f) => {
      const button = document.createElement("button");
      button.className = "flight";
      button.dataset.name = f.name;
      button.innerHTML = '<img alt="" loading="lazy"><span><b></b><small></small></span>';
      button.querySelector("img").src = `api/thumb/${encodeURIComponent(f.name)}.jpg`;
      button.querySelector("b").textContent = title(f.name);
      button.querySelector("small").textContent = `${f.grade}, ${f.images_used} frames`;
      button.onclick = () => openFlight(f.name);
      return button;
    })];
  }));
  $("flights").hidden = !flights.length;
}

refreshFlights().then(() => {               // open the newest flight once the tool is scrolled into view
  const seen = new IntersectionObserver(([e]) => {
    if (!e.isIntersecting) return;
    seen.disconnect();
    if (!current && flights.length) openFlight(flights[0].name);
  }, { rootMargin: "200px" });
  seen.observe($("app"));
});
