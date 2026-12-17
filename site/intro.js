// Scroll story: a real flight. Its points burst apart and gather, take their confidence
// colours, then turn into the rubble map as the page scrolls.
import * as THREE from "three";
import { clamp, smooth, getJSON, fetchPoints, extent } from "./points.js";

const $ = (id) => document.getElementById(id);
const ramp = (p, a, b) => smooth(clamp((p - a) / (b - a)));   // 0 before a, 1 after b
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

const box = $("scene");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0d14);
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 50);

const uniforms = { uLoose: { value: 1 }, uConf: { value: 0 }, uMap: { value: 0 }, uSize: { value: 0.004 }, uScale: { value: 1 }, uReach: { value: 1 } };
const material = new THREE.ShaderMaterial({
  uniforms,
  vertexShader: `
    attribute vec3 pConf; attribute vec3 pMap; attribute vec3 cPhoto; attribute vec3 cConf; attribute vec3 cMap; attribute vec4 aDrift;
    uniform float uLoose; uniform float uConf; uniform float uMap; uniform float uSize; uniform float uScale; uniform float uReach;
    varying vec3 vColor;
    float turn(float u) { return smoothstep(0.0, 1.0, clamp(u * 1.5 - aDrift.w * 0.5, 0.0, 1.0)); }   // not all at once
    void main() {
      float c = turn(uConf), m = turn(uMap), l = turn(uLoose);
      vec3 p = mix(mix(position, pConf, c), pMap, m);
      p += aDrift.xyz * uReach * (l * 2.2 + 0.25 * (sin(3.14159265 * c) + sin(3.14159265 * m)));
      vColor = mix(mix(cPhoto, cConf, c), cMap, m);
      vec4 mv = modelViewMatrix * vec4(p, 1.0);
      gl_PointSize = clamp(uSize * (1.0 + 0.6 * c * (1.0 - m)) * uScale / -mv.z, 1.0, 16.0);
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    varying vec3 vColor;
    void main() {
      if (length(gl_PointCoord - 0.5) > 0.5) discard;
      gl_FragColor = vec4(vColor, 1.0);
    }`,
});

const steps = [...document.querySelectorAll(".step")];
const rail = [...document.querySelectorAll("#rail i")];
let captions = ["", "", "", ""], middle = null, radius = 1, born = 0, visible = true;
new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(box);

function frame(now) {
  if (!visible) return;
  const rect = $("story").getBoundingClientRect();
  const p = clamp(-rect.top / (rect.height - innerHeight));   // 0 at the top of the story, 1 at its end
  const active = steps.reduce((k, s, i) => (p >= Number(s.dataset.from) ? i : k), 0);
  steps.forEach((s, i) => s.classList.toggle("on", i === active));
  rail.forEach((r, i) => r.classList.toggle("on", i <= active));
  $("scene-legend").style.opacity = active === 2 ? 1 : 0;
  $("tele").textContent = captions[active];
  if (!middle) return;

  const entrance = calm ? 0 : 1 - smooth(clamp((now - born) / 2400));
  uniforms.uLoose.value = Math.max(entrance, ramp(p, 0.1, 0.24) * (1 - ramp(p, 0.27, 0.44)));
  uniforms.uConf.value = ramp(p, 0.48, 0.64);
  uniforms.uMap.value = ramp(p, 0.74, 0.9);

  const angle = 0.5 + p * 2.2 + (calm ? 0 : now * 0.00003);
  const distance = radius * (2.3 + 0.5 * ramp(p, 0.1, 0.3) - 0.5 * ramp(p, 0.7, 0.95)) / Math.min(camera.aspect, 1);
  const height = 0.55 + 0.45 * ramp(p, 0.7, 0.95);            // look further down at the map
  camera.position.set(Math.sin(angle), height, Math.cos(angle)).normalize().multiplyScalar(distance).add(middle);
  camera.lookAt(middle);
  renderer.render(scene, camera);
}

function resize() {
  const w = box.clientWidth, h = box.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  // keep the model beside the text: right of it on wide screens, above it on phones
  if (w > 800) camera.setViewOffset(w, h, -w * 0.18, 0, w, h); else camera.setViewOffset(w, h, 0, h * 0.18, w, h);
  camera.updateProjectionMatrix();
  uniforms.uScale.value = renderer.domElement.height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
}
addEventListener("resize", resize);
resize();
renderer.setAnimationLoop(frame);

async function load() {
  const flights = await getJSON("api/flights");
  const best = (list) => [...list].sort((a, b) => b.overall_quality - a.overall_quality)[0];
  const flight = best(flights.filter((f) => f.kind === "disaster")) ?? best(flights);
  if (!flight) return;
  const photo = await fetchPoints(flight.name, "photo");

  const n = photo.xyz.length / 3, drift = new Float32Array(n * 4);
  for (let i = 0; i < drift.length; i++) drift[i] = i % 4 === 3 ? Math.random() : Math.random() - 0.5;
  const geometry = new THREE.BufferGeometry();
  const add = (name, array, size, bytes) => geometry.setAttribute(name, new THREE.BufferAttribute(array, size, bytes));
  add("position", photo.xyz, 3); add("aDrift", drift, 4);
  add("cPhoto", photo.rgb, 3, true);
  const later = (to, { xyz, rgb }) => { add(`p${to}`, xyz, 3); add(`c${to}`, rgb, 3, true); };
  later("Conf", photo); later("Map", photo);                  // show the model at once, swap these in when they arrive
  const size = extent(photo.xyz);
  radius = uniforms.uReach.value = size.radius;
  uniforms.uSize.value = size.radius * 0.0065;
  const cloud = new THREE.Points(geometry, material);
  cloud.frustumCulled = false;
  scene.add(cloud);

  const num = (v) => v.toLocaleString("en"), title = flight.name.replaceAll("_", " ");
  captions = [title, `${num(flight.images_used)} frames, ${num(photo.count)} points`, `${flight.reliable_points_pct}% of points are reliable`, flight.kind === "disaster" ? "Red: roughest 25% of the site" : title];
  middle = new THREE.Vector3().fromArray(size.middle);
  born = performance.now();
  box.classList.add("ready");
  later("Conf", await fetchPoints(flight.name, "confidence"));
  if (flight.kind === "disaster") later("Map", await fetchPoints(flight.name, "debris"));
}
load().catch(console.error);
