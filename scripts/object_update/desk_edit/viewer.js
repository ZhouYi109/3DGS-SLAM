import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const element = (id) => document.getElementById(id);
const stage = element("viewport");
const info = JSON.parse(element("scene-data").textContent);
const origin = new THREE.Vector3().fromArray(info.pivot);
const formatCount = new Intl.NumberFormat("zh-CN");
element("map-source").textContent = `${info.method ?? "SAGA"} 实例高斯 · ${info.backend ?? "FastGS"} 场景`;
element("moving-count").textContent = formatCount.format(info.laptop);
element("fixed-count").textContent = formatCount.format(info.background);

async function pointData(id) {
  const tag = element(id);
  const packed = Uint8Array.fromBase64
    ? Uint8Array.fromBase64(tag.textContent)
    : Uint8Array.from(atob(tag.textContent), (character) => character.charCodeAt(0));
  tag.remove();
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

async function start() {
  const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setClearColor(0x111716);
  stage.prepend(renderer.domElement);
  renderer.domElement.setAttribute("aria-label", "TUM Desk 三维高斯视窗");
  const camera = new THREE.PerspectiveCamera(info.vertical_fov, 1, 0.035, 20);
  const scene = new THREE.Scene();
  let pendingFrame = false;
  function requestDraw() {
    if (pendingFrame) return;
    pendingFrame = true;
    requestAnimationFrame(() => {
      pendingFrame = false;
      renderer.render(scene, camera);
    });
  }
  const splats = new SparkRenderer({ renderer, onDirty: requestDraw });
  scene.add(splats);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.minDistance = 0.18;
  orbit.maxDistance = 6;
  orbit.addEventListener("change", requestDraw);
  const move = new TransformControls(camera, renderer.domElement);
  move.setSize(0.73);
  scene.add(move.getHelper());
  move.addEventListener("change", requestDraw);
  move.addEventListener("dragging-changed", (event) => { orbit.enabled = !event.value; });

  // The notebook has a local pivot. The background stays at the scene root.
  const pivot = new THREE.Group();
  pivot.position.copy(origin);
  scene.add(pivot);
  const [staticBytes, mobileBytes] = await Promise.all([
    pointData("background-data"), pointData("laptop-data"),
  ]);
  const background = new SplatMesh({ fileBytes: staticBytes, fileName: "desk.ply" });
  const laptop = new SplatMesh({ fileBytes: mobileBytes, fileName: "laptop.ply" });
  scene.add(background);
  pivot.add(laptop);

  function setView(name) {
    const view = info.views[name];
    camera.position.fromArray(view.position);
    camera.up.fromArray(view.up);
    const direction = new THREE.Vector3().fromArray(view.forward);
    const depth = direction.dot(origin.clone().sub(camera.position));
    orbit.target.copy(camera.position).addScaledVector(direction, depth);
    orbit.update();
    element("camera-view").value = name;
    requestDraw();
  }
  function setMode(mode) {
    move.setMode(mode);
    move.setSpace(mode === "translate" ? "world" : "local");
    element("translate").setAttribute("aria-pressed", mode === "translate");
    element("rotate").setAttribute("aria-pressed", mode === "rotate");
  }
  function updateReadout() {
    const d = pivot.position.clone().sub(origin).multiplyScalar(100);
    element("position").textContent = d.toArray().map((value) => value.toFixed(1)).join(" / ");
    const degrees = pivot.rotation.toArray().slice(0, 3).map((angle) =>
      THREE.MathUtils.radToDeg(angle).toFixed(1));
    element("angles").textContent = degrees.join(" / ");
    requestDraw();
  }
  function resetObject() {
    pivot.position.copy(origin);
    pivot.quaternion.identity();
    updateReadout();
  }
  function showExample() {
    pivot.position.copy(origin).add(new THREE.Vector3(0.02, -0.50, 0.025));
    pivot.quaternion.setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 5);
    updateReadout();
  }
  function toggleGizmo(show) {
    if (show) move.attach(pivot);
    else move.detach();
  }
  new ResizeObserver(() => {
    camera.aspect = stage.clientWidth / stage.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stage.clientWidth, stage.clientHeight, false);
    requestDraw();
  }).observe(stage);

  await Promise.all([background.initialized, laptop.initialized]);
  setView("000184");
  setMode("translate");
  move.attach(pivot);
  move.addEventListener("objectChange", updateReadout);
  updateReadout();
  element("translate").addEventListener("click", () => setMode("translate"));
  element("rotate").addEventListener("click", () => setMode("rotate"));
  element("reset").addEventListener("click", resetObject);
  element("example").addEventListener("click", showExample);
  element("camera-view").addEventListener("change", (event) => setView(event.target.value));
  element("home-view").addEventListener("click", () => setView(element("camera-view").value));
  element("background-toggle").addEventListener("change", (event) => {
    background.opacity = event.target.checked ? 1 : 0;
    requestDraw();
  });
  element("gizmo-toggle").addEventListener("change", (event) => toggleGizmo(event.target.checked));
  window.addEventListener("keydown", (event) => {
    if (event.repeat || event.ctrlKey || event.metaKey || event.altKey ||
        ["INPUT", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (event.key.toLowerCase() === "w") setMode("translate");
    if (event.key.toLowerCase() === "e") setMode("rotate");
  });
  requestDraw();
  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  for (const control of document.querySelectorAll("[disabled]")) control.disabled = false;
  stage.dataset.ready = "true";
  element("loading").hidden = true;
  // Local verification exposes scene state without adding demo controls.
  if (new URLSearchParams(location.search).has("verify")) {
    window.deskVerification = {
      snapshot: () => ({
        laptop: laptop.numSplats, background: background.numSplats,
        position: pivot.position.toArray(), quaternion: pivot.quaternion.toArray(),
        fixedTransform: background.matrixWorld.toArray(), activeHandle: move.axis,
        backgroundOpacity: background.opacity,
        mode: move.mode, camera: camera.position.toArray(),
      }),
      screenCenter: () => {
        const ndc = pivot.position.clone().project(camera);
        const box = stage.getBoundingClientRect();
        return [box.left + (ndc.x / 2 + 0.5) * box.width, box.top + (0.5 - ndc.y / 2) * box.height];
      },
    };
  }
}

start().catch((error) => {
  console.error(error);
  element("loading").textContent = "无法打开三维视窗。请使用支持 WebGL 2 的 Chrome 或 Edge。";
});
