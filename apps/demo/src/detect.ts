/** Detection debug: upload marker, start camera, fullscreen cube + 2D outline + log. */
import * as THREE from "three";
import { Tracear, type UpdateEvent } from "@tracear/sdk";
import { compileImage } from "@tracear/sdk/compiler";
import { TracearThree } from "@tracear/sdk/three";

const fileInput = document.getElementById("marker-file") as HTMLInputElement;
const startBtn = document.getElementById("btn-start") as HTMLButtonElement;
const info = document.getElementById("marker-info") as HTMLParagraphElement;
const stage = document.getElementById("stage") as HTMLDivElement;
const arContainer = document.getElementById("ar-container") as HTMLDivElement;
const overlay = document.getElementById("overlay") as HTMLCanvasElement;
const logEls = [document.getElementById("log"), document.getElementById("stage-log")]
  .filter(Boolean) as HTMLPreElement[];

let markerBytes: Uint8Array | null = null;
let tracker: Tracear | null = null;
let renderer: THREE.WebGLRenderer | null = null;
let disposed = false;
let wasFullscreen = false;

function log(msg: string) {
  for (const el of logEls) {
    el.textContent += msg + "\n";
    const lines = el.textContent.split("\n");
    if (lines.length > 400) el.textContent = lines.slice(-300).join("\n");
    el.scrollTop = el.scrollHeight;
  }
}

document.querySelectorAll(".clear-log").forEach((b) => {
  b.addEventListener("click", () => {
    for (const el of logEls) el.textContent = "";
  });
});
document.querySelectorAll(".copy-log").forEach((b) => {
  b.addEventListener("click", async () => {
    const text = logEls[0]?.textContent || "";
    const btn = b as HTMLButtonElement;
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "已复制";
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy"); btn.textContent = "已复制"; } catch { btn.textContent = "复制失败"; }
      ta.remove();
    }
    window.setTimeout(() => { btn.textContent = "复制日志"; }, 1200);
  });
});

function teardown() {
  if (disposed) return;
  disposed = true;
  try { tracker?.dispose(); } catch { /* ignore */ }
  tracker = null;
  try { renderer?.dispose(); } catch { /* ignore */ }
  renderer?.domElement.remove();
  renderer = null;
}
window.addEventListener("pagehide", teardown);

function closeStage() {
  teardown();
  stage.hidden = true;
  startBtn.disabled = false;
}
document.addEventListener("fullscreenchange", () => {
  if (wasFullscreen && !document.fullscreenElement) closeStage();
});

fileInput.onchange = async () => {
  const f = fileInput.files?.[0];
  if (!f) return;
  try {
    const bmp = await createImageBitmap(f);
    const res = await compileImage(bmp, 512);
    markerBytes = res.data;
    startBtn.disabled = false;
    info.textContent = `${f.name} · ${res.featureCount} 特征 · ${res.width}×${res.height}`;
    log(`marker ok: ${res.featureCount} features`);
  } catch (e) {
    info.textContent = `编译失败：${e instanceof Error ? e.message : e}`;
    log(`marker failed: ${e instanceof Error ? e.message : e}`);
  }
};

startBtn.onclick = async () => {
  if (!markerBytes) return;
  startBtn.disabled = true;
  stage.hidden = false;
  try {
    await stage.requestFullscreen();
    wasFullscreen = true;
  } catch {
    /* iOS / denied: #stage is already fixed inset */
  }
  try {
    tracker = await Tracear.create({ container: arContainer, targets: [markerBytes] });
    setupThree(tracker);
    tracker.on("update", drawQuad);
    tracker.on("targetFound", ({ index }) => log(`target found: ${index}`));
    tracker.on("targetLost", ({ index }) => log(`target lost: ${index}`));
    tracker.on("error", (e) => log(`error: ${e.message}`));
    await tracker.start();
    log("camera started");
  } catch (e) {
    log(`camera failed: ${e instanceof Error ? e.message : e}`);
    startBtn.disabled = false;
  }
};

function applyH(h: Float64Array, x: number, y: number): [number, number] {
  const w = h[6] * x + h[7] * y + h[8];
  return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w];
}

/// Homography is in processed-frame pixels; the video is object-fit: cover
/// in the fullscreen container, so apply the same cover transform.
function drawQuad(e: UpdateEvent) {
  const w = arContainer.clientWidth;
  const h = arContainer.clientHeight;
  if (!w || !h) return;
  overlay.width = w;
  overlay.height = h;
  const ctx = overlay.getContext("2d")!;
  ctx.clearRect(0, 0, w, h);
  const scale = Math.max(w / e.processWidth, h / e.processHeight);
  const dx = (w - e.processWidth * scale) / 2;
  const dy = (h - e.processHeight * scale) / 2;
  const pts = [[0, 0], [e.markerWidth, 0], [e.markerWidth, e.markerHeight], [0, e.markerHeight]]
    .map(([x, y]) => {
      const [u, v] = applyH(e.homography, x, y);
      return [u * scale + dx, v * scale + dy];
    });
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.closePath();
  ctx.strokeStyle = "#39d98a";
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  ctx.lineTo(pts[1][0], pts[1][1]);
  ctx.strokeStyle = "#ff5c7a";
  ctx.stroke();
}

function setupThree(t: Tracear) {
  renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(arContainer.clientWidth, arContainer.clientHeight);
  renderer.domElement.className = "overlay3d";
  renderer.domElement.style.pointerEvents = "none";
  arContainer.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.add(new THREE.AmbientLight(0xffffff, 0.8));
  const dir = new THREE.DirectionalLight(0xffffff, 1.2);
  dir.position.set(0.5, 1, 1);
  scene.add(dir);

  const t3 = new TracearThree(t, { near: 0.1, far: 100 });
  const anchor = t3.anchor(0);
  const cube = new THREE.Mesh(
    new THREE.BoxGeometry(0.3, 0.3, 0.3),
    new THREE.MeshStandardMaterial({ color: 0x2a6df4, roughness: 0.35, metalness: 0.1 }),
  );
  cube.position.z = 0.15;
  anchor.add(cube);
  anchor.add(new THREE.AxesHelper(0.5));
  scene.add(anchor);

  const video = t.video;
  const hasRVFC = "requestVideoFrameCallback" in video;
  const onVideoFrame = () => {
    if (disposed) return;
    t3.update(performance.now());
    video.requestVideoFrameCallback(onVideoFrame);
  };
  if (hasRVFC) video.requestVideoFrameCallback(onVideoFrame);

  const loop = () => {
    if (disposed || !renderer) return;
    if (!hasRVFC) t3.update(performance.now());
    const w = arContainer.clientWidth;
    const h = arContainer.clientHeight;
    const canvas = renderer.domElement;
    if (canvas.width !== Math.round(w * devicePixelRatio) || canvas.height !== Math.round(h * devicePixelRatio)) {
      renderer.setSize(w, h, false);
    }
    renderer.render(scene, t3.camera);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
