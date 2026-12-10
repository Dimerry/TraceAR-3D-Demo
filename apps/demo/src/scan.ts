/**
 * Photo -> marker + server-side 3DGS -> fullscreen AR scan.
 */
import * as THREE from "three";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { Tracear } from "@tracear/sdk";
import { compileImage } from "@tracear/sdk/compiler";
import { TracearThree } from "@tracear/sdk/three";

const setup = document.getElementById("setup") as HTMLDivElement;
const setupStatus = document.getElementById("setup-status") as HTMLParagraphElement;
const photoInput = document.getElementById("photo-input") as HTMLInputElement;
const startBtn = document.getElementById("start-btn") as HTMLButtonElement;
const arRoot = document.getElementById("ar-root") as HTMLDivElement;
const arStatus = document.getElementById("ar-status") as HTMLDivElement;
const joystick = document.getElementById("joystick") as HTMLDivElement;
const joystickKnob = document.getElementById("joystick-knob") as HTMLDivElement;
const exitBtn = document.getElementById("exit-btn") as HTMLButtonElement | null;
const stage = document.getElementById("stage") as HTMLDivElement | null;
let wasFullscreen = false;
const photoThumb = document.getElementById("photo-thumb") as HTMLImageElement | null;
const photoThumbEmpty = document.getElementById("photo-thumb-empty") as HTMLSpanElement | null;

const setSetup = (t: string) => { setupStatus.textContent = t; };
const setAr = (t: string) => { arStatus.textContent = t; };

async function readBodyWithProgress(
  r: Response,
  onProgress: (got: number, total: number) => void,
): Promise<ArrayBuffer> {
  const total = Number(r.headers.get("content-length")) || 0;
  if (!r.body) return r.arrayBuffer();
  const reader = r.body.getReader();
  const chunks: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      got += value.length;
      onProgress(got, total);
    }
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out.buffer;
}

function withTimeout<T>(p: Promise<T>, ms: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const t = window.setTimeout(() => reject(new Error(`${label}超时`)), ms);
    p.then(
      (v) => { window.clearTimeout(t); resolve(v); },
      (e) => { window.clearTimeout(t); reject(e); },
    );
  });
}
window.addEventListener("error", (e) => setAr(`错误：${e.message}`));
window.addEventListener("unhandledrejection", (e) => {
  const r = (e as PromiseRejectionEvent).reason;
  setAr(`异常：${r?.message ?? r}`);
});

// Optional log panels (present on dgs.html, absent on index.html).
const logEls = [document.getElementById("scan-log"), document.getElementById("stage-log")]
  .filter(Boolean) as HTMLPreElement[];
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
type PlyMeta = { fPx: number; width: number; height: number };

let markerBytes: Uint8Array | null = null;
let plyBuffer: ArrayBuffer | null = null;
let plyMeta: PlyMeta | null = null;

let tracker: Tracear | null = null;
let renderer: THREE.WebGLRenderer | null = null;
let scene: THREE.Scene | null = null;
let t3: TracearThree | null = null;
let anchor: THREE.Group | null = null;
let splatRoot: THREE.Group | null = null;
let splatInner: any = null;
let splatViewer: any = null;

let markerVisible = false;
let revealed = false;
let exploreMode = false;
let gyroQ0: THREE.Quaternion | null = null;
let gyroDelta: THREE.Quaternion | null = null;
let joyX = 0;
let joyY = 0;
let lastJoyMs = performance.now();
let running = false;
// Marker-space walk bounds: fan radius 0.5..4, +/-60 deg, eye height 1.
const WALK_HEIGHT = 0.5;
// 3DGS is rendered 1.5x larger than the marker-metric transform.
const SPLAT_BOOST = 1.5;

/* ---------------- PLY metadata ---------------- */

function parsePlyMeta(buf: ArrayBuffer): PlyMeta | null {
  const bytes = new Uint8Array(buf);
  const head = new TextDecoder("ascii").decode(bytes.subarray(0, Math.min(bytes.length, 64 * 1024)));
  const end = head.indexOf("end_header");
  if (end < 0) return null;
  const lines = head.slice(0, end).split(/\r?\n/);
  const sizes: Record<string, number> = {
    char: 1, uchar: 1, int8: 1, uint8: 1,
    short: 2, ushort: 2, int16: 2, uint16: 2,
    int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4,
    double: 8, float64: 8,
  };
  let offset = end + "end_header".length;
  while (offset < bytes.length && (bytes[offset] === 10 || bytes[offset] === 13)) offset++;
  let element: string | null = null;
  let count = 0;
  let itemSize = 0;
  const elements: { name: string; count: number; itemSize: number }[] = [];
  for (const raw of lines) {
    const line = raw.trim();
    if (line.startsWith("element ")) {
      if (element) elements.push({ name: element, count, itemSize });
      const [, name, n] = line.split(/\s+/);
      element = name;
      count = parseInt(n, 10);
      itemSize = 0;
    } else if (line.startsWith("property ") && element) {
      const parts = line.split(/\s+/);
      if (parts[1] === "list") throw new Error("list property before metadata");
      itemSize += sizes[parts[1]] ?? 0;
    }
  }
  if (element) elements.push({ name: element, count, itemSize });

  const dv = new DataView(buf);
  let fPx = 0, w = 0, h = 0;
  for (const el of elements) {
    if (el.name === "image_size") {
      w = dv.getUint32(offset, true);
      h = dv.getUint32(offset + 4, true);
    } else if (el.name === "intrinsic") {
      fPx = dv.getFloat32(offset, true);
    }
    offset += el.count * el.itemSize;
  }
  return fPx > 0 && w > 0 && h > 0 ? { fPx, width: w, height: h } : null;
}

/* ---------------- gyro + joystick ---------------- */

function screenAngleRad(): number {
  const a = (screen.orientation && screen.orientation.angle) ?? (window as any).orientation ?? 0;
  return (a * Math.PI) / 180;
}

function deviceQuaternion(e: DeviceOrientationEvent): THREE.Quaternion | null {
  if (e.alpha === null || e.beta === null || e.gamma === null) return null;
  const alpha = (e.alpha! * Math.PI) / 180;
  const beta = (e.beta! * Math.PI) / 180;
  const gamma = (e.gamma! * Math.PI) / 180;
  const zee = new THREE.Vector3(0, 0, 1);
  const euler = new THREE.Euler();
  const q0 = new THREE.Quaternion();
  const q1 = new THREE.Quaternion(-Math.sqrt(0.5), 0, 0, Math.sqrt(0.5));
  euler.set(beta, alpha, -gamma, "YXZ");
  const q = new THREE.Quaternion().setFromEuler(euler);
  q.multiply(q1);
  q.multiply(q0.setFromAxisAngle(zee, -screenAngleRad()));
  return q;
}

function onOrientation(e: DeviceOrientationEvent) {
  if (!exploreMode) return;
  const q = deviceQuaternion(e);
  if (!q) return;
  if (!gyroQ0) {
    gyroQ0 = q.clone();
    setAr("探索模式：摇杆移动，陀螺仪转视角");
    return;
  }
  const target = gyroQ0.clone().invert().multiply(q);
  gyroDelta = gyroDelta ? gyroDelta.slerp(target, 0.35) : target;
  if (t3) t3.camera.quaternion.copy(gyroDelta);
}

async function requestGyro(): Promise<boolean> {
  const perm = (DeviceOrientationEvent as any)?.requestPermission;
  if (perm) {
    try {
      if ((await perm()) !== "granted") return false;
    } catch {
      return false;
    }
  }
  const name = "ondeviceorientationabsolute" in window
    ? "deviceorientationabsolute"
    : "deviceorientation";
  window.addEventListener(name, onOrientation as EventListener);
  log(`gyro: listen ${name}`);
  return true;
}

function resetJoy() {
  joyX = 0;
  joyY = 0;
  joystickKnob.style.transform = "";
}

function joyFromEvent(ev: PointerEvent) {
  const r = joystick.getBoundingClientRect();
  const max = r.width / 2 - 12;
  let dx = ev.clientX - (r.left + r.width / 2);
  let dy = ev.clientY - (r.top + r.height / 2);
  const len = Math.hypot(dx, dy);
  if (len > max) { dx *= max / len; dy *= max / len; }
  joyX = dx / max;
  joyY = dy / max;
  joystickKnob.style.transform = `translate(${dx}px, ${dy}px)`;
}

joystick.addEventListener("pointerdown", (ev) => {
  joystick.setPointerCapture(ev.pointerId);
  joyFromEvent(ev);
  log(`joystick: down ${ev.pointerType}`);
});
joystick.addEventListener("pointermove", (ev) => {
  if (ev.buttons) joyFromEvent(ev);
});
joystick.addEventListener("pointerup", () => {
  resetJoy();
  log("joystick: up");
});
joystick.addEventListener("pointercancel", () => {
  resetJoy();
  log("joystick: cancel");
});

/* ---------------- reveal + hybrid pose ---------------- */

function playReveal() {
  if (!splatRoot || !plyMeta || revealed) return;
  revealed = true;
  const gs: any = splatInner?.splatMesh?.scenes?.[0];
  if (gs) gs.opacity = 0;
  const start = performance.now();
  const dur = 900;
  const step = () => {
    if (!splatRoot || !plyMeta) return;
    const t = Math.min(1, (performance.now() - start) / dur);
    const e = 1 - Math.pow(1 - t, 3);
    if (gs) gs.opacity = e;
    const k = 0.03 + 0.97 * e;
    splatRoot.rotation.x = Math.PI;
    splatRoot.scale.setScalar(k * SPLAT_BOOST);
    splatRoot.position.z = (k * plyMeta.fPx) / plyMeta.width;
    if (t < 1) {
      requestAnimationFrame(step);
    } else {
      if (gs) gs.opacity = 1;
      splatRoot.rotation.x = Math.PI;
      splatRoot.scale.setScalar(SPLAT_BOOST);
      splatRoot.position.z = plyMeta.fPx / plyMeta.width;
      splatInner?.runSplatSort(true, true);
    }
  };
  step();
}

function enterExplore() {
  if (!anchor || !t3 || exploreMode) return;
  exploreMode = true;
  log("explore: enter");
  gyroQ0 = null;
  gyroDelta = new THREE.Quaternion();
  // TracearThree disables matrixAutoUpdate on the camera; manual mode owns it.
  t3.camera.matrixAutoUpdate = true;
  t3.camera.position.set(0, 0, 0);
  t3.camera.quaternion.identity();

  // Camera is at the origin; express it in marker space and centre the fan
  // on that direction.
  t3.camera.position.copy(
    anchor.localToWorld(new THREE.Vector3(0, WALK_HEIGHT, 0)),
  );
  joystick.hidden = false;
  log("joystick: shown");
  resetJoy();
  lastJoyMs = performance.now();
  try {
    tracker?.pause();
    log("tracker: paused");
  } catch (e) {
    log(`pause failed: ${e instanceof Error ? e.message : e}`);
  }
  window.setTimeout(() => {
    if (!gyroQ0) log("gyro: no events (permission or unsupported)");
  }, 1500);
}

/// In landscape the screen axes are rotated relative to the phone's natural
/// orientation; rotate the stick vector so its "up" follows the device top.
function remapJoystick(x: number, y: number): [number, number] {
  const a = screenAngleRad();
  if (!a) return [x, y];
  const c = Math.cos(a);
  const s = Math.sin(a);
  return [x * c + y * s, -x * s + y * c];
}

function moveWithJoystick() {
  if (!t3) return;
  const dt = 1 / 60;
  if (!joyX && !joyY) return;
  const [jx, jy] = remapJoystick(joyX, joyY);
  const cam = t3.camera;
  const speed = 0.9;
  const right = new THREE.Vector3(1, 0, 0).applyQuaternion(cam.quaternion);
  const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(cam.quaternion);
  cam.position.addScaledVector(right, jx * speed * dt);
  cam.position.addScaledVector(fwd, -jy * speed * dt);
}

function clampWalk() {
  if (!anchor || !t3) return;
  const p = anchor.worldToLocal(t3.camera.position.clone());
  p.y = WALK_HEIGHT; // height lock only; horizontal movement is free
  t3.camera.position.copy(anchor.localToWorld(p));
}

/* ---------------- 3DGS ---------------- */

async function loadSplat() {
  if (!splatRoot || !plyBuffer) return;
  const url = URL.createObjectURL(new Blob([plyBuffer], { type: "application/octet-stream" }));
  try {
    const viewer: any = new GaussianSplats3D.DropInViewer({
      gpuAcceleratedSort: false,
      sharedMemoryForWorkers: false,
      enableSIMDInSort: false,
      enableOptionalEffects: true,
      sceneRevealMode: GaussianSplats3D.SceneRevealMode.Instant,
      logLevel: GaussianSplats3D.LogLevel.None,
    });
    splatInner = viewer.viewer;
    await viewer.addSplatScene(url, {
      format: GaussianSplats3D.SceneFormat.Ply,
      showLoadingUI: false,
      splatAlphaRemovalThreshold: 5,
    });
    splatRoot.rotation.x = Math.PI;
    splatRoot.scale.setScalar(SPLAT_BOOST);
    splatRoot.position.z = plyMeta!.fPx / plyMeta!.width;
    splatRoot.visible = false;
    splatRoot.add(viewer);
    splatViewer = viewer;

    let kicks = 0;
    const kick = window.setInterval(() => {
      if (kicks++ > 25) { window.clearInterval(kick); return; }
      if (!splatInner?.initialized) return;
      window.clearInterval(kick);
      splatInner.runSplatSort(true, true);
    }, 200);

    if (markerVisible) {
      splatRoot.visible = true;
      playReveal();
    }
  } finally {
    URL.revokeObjectURL(url);
  }
}

/* ---------------- scene ---------------- */

function setupThree(t: Tracear) {
  renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(arRoot.clientWidth, arRoot.clientHeight);
  renderer.domElement.style.pointerEvents = "none";
  arRoot.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  t3 = new TracearThree(t, { near: 0.1, far: 300 });
  anchor = t3.anchor(0);
  splatRoot = new THREE.Group();
  anchor.add(splatRoot);
  scene.add(anchor);

  const video = t.video;
  const hasRVFC = "requestVideoFrameCallback" in video;
  const onVideoFrame = () => {
    if (!exploreMode) t3?.update(performance.now());
    video.requestVideoFrameCallback(onVideoFrame);
  };
  if (hasRVFC) video.requestVideoFrameCallback(onVideoFrame);

  const loop = () => {
    if (!renderer || !scene || !t3) return;
    if (exploreMode && anchor) {
      anchor.visible = true;
      if (splatRoot) splatRoot.visible = true;
      moveWithJoystick();
      clampWalk();
    }
    if (!exploreMode && !hasRVFC) t3.update(performance.now());
    const w = arRoot.clientWidth;
    const h = arRoot.clientHeight;
    const canvas = renderer.domElement;
    if (canvas.width !== Math.round(w * devicePixelRatio) || canvas.height !== Math.round(h * devicePixelRatio)) {
      renderer.setSize(w, h, false);
    }
    renderer.render(scene, t3.camera);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

/* ---------------- setup / start / exit ---------------- */

photoInput.onchange = async () => {
  const f = photoInput.files?.[0];
  if (!f) return;
  if (photoThumb) {
    if (photoThumb.src) URL.revokeObjectURL(photoThumb.src);
    photoThumb.src = URL.createObjectURL(f);
    photoThumb.hidden = false;
    if (photoThumbEmpty) photoThumbEmpty.hidden = true;
  }
  photoInput.disabled = true;
  startBtn.disabled = true;
  try {
    const bytes = await f.arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
    const cache = "caches" in window ? await caches.open("tracear-sharp-photo-v1") : null;
    const markerKey = `/sharp-cache/marker-${hex}.tracear`;
    const plyKey = `/sharp-cache/3dgs-${hex}.ply`;
    const hitMarker = cache ? await cache.match(markerKey) : null;
    const hitPly = cache ? await cache.match(plyKey) : null;

    if (hitMarker) {
      markerBytes = new Uint8Array(await hitMarker.arrayBuffer());
      setSetup("识别目标：缓存命中");
      log("marker: cache hit");
    } else {
      setSetup("编译识别目标…");
      log("marker: compiling");
      const bmp = await createImageBitmap(f);
      const compiled = await compileImage(bmp, 512);
      markerBytes = compiled.data;
      log(`marker: ok · ${compiled.featureCount} features`);
      if (cache) {
        await cache.put(markerKey, new Response(compiled.data.slice(0)));
      }
    }

    if (hitPly) {
      plyBuffer = await hitPly.arrayBuffer();
      setSetup("3DGS：缓存命中");
      log("3dgs: cache hit");
    } else {
      setSetup("服务端生成 3DGS…");
      log("3dgs: requesting server");
      const fd = new FormData();
      fd.append("file", new Blob([bytes], { type: f.type || "image/jpeg" }), f.name);
      const r = await fetch("/sharp-api/predict", { method: "POST", body: fd });
      if (!r.ok) throw new Error(`3DGS 服务 HTTP ${r.status}`);
      let last = 0;
      plyBuffer = await readBodyWithProgress(r, (got, total) => {
        const now = performance.now();
        if (now - last < 150 && got !== total) return;
        last = now;
        const mb = (got / 1048576).toFixed(1);
        setSetup(total
          ? `正在传输 3DGS… ${mb} / ${(total / 1048576).toFixed(1)} MB`
          : `正在传输 3DGS… ${mb} MB`);
      });
      log(`3dgs: ${(plyBuffer.byteLength / 1048576).toFixed(1)} MB transferred`);
      if (cache) {
        await cache.put(
          plyKey,
          new Response(plyBuffer.slice(0), {
            headers: { "content-type": "application/octet-stream" },
          }),
        );
      }
    }

    plyMeta = parsePlyMeta(plyBuffer);
    if (!plyMeta) throw new Error("3DGS 缺少 intrinsic 元数据");
    setSetup("准备就绪");
    log("ready");
    startBtn.hidden = false;
    startBtn.disabled = false;
  } catch (e) {
    setSetup(`失败：${e instanceof Error ? e.message : e}`);
    log(`failed: ${e instanceof Error ? e.message : e}`);
  } finally {
    photoInput.disabled = false;
  }
};

startBtn.onclick = async () => {
  if (!markerBytes || !plyBuffer || !plyMeta) return;
  startBtn.disabled = true;
  // Hide the setup overlay immediately so the AR status/error is visible.
  setup.hidden = true;
  if (stage) {
    stage.hidden = false;
    try {
      await stage.requestFullscreen();
      wasFullscreen = true;
    } catch { /* iOS / denied */ }
  }
  arRoot.hidden = false;
  try {
    setAr("请求传感器…");
    try {
      await Promise.race([
        requestGyro(),
        new Promise((r) => window.setTimeout(r, 1500)),
      ]);
    } catch (e) {
      log(`gyro setup failed: ${e instanceof Error ? e.message : e}`);
    }
    setAr("初始化识别引擎…");
    log("camera: starting");
    tracker = await withTimeout(Tracear.create({
      container: arRoot,
      targets: [markerBytes],
      targetWidthsMeters: [1],
      maxTracked: 1,
      lostAfterMisses: 12,
      videoConstraints: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
        focusMode: { ideal: "continuous" },
        exposureMode: { ideal: "continuous" },
        whiteBalanceMode: { ideal: "continuous" },
      },
    }), 20000, "初始化识别引擎");
    setupThree(tracker);
    tracker.on("targetFound", () => {
      log("target: found");
      markerVisible = true;
      if (splatRoot) splatRoot.visible = true;
      playReveal();
      setAr("已锁定");
      window.setTimeout(() => {
        if (!exploreMode) enterExplore();
      }, 700);
    });
    tracker.on("targetLost", () => {
      log("target: lost");
      markerVisible = false;
      setAr("搜索中…");
    });
    tracker.on("error", (e: any) => setAr(`错误：${e?.message ?? e}`));
    setAr("启动相机…");
    await withTimeout(tracker.start(), 20000, "启动相机");
    log("camera: started");
    setAr("相机已启动 · 搜索目标…");
    await loadSplat();
    running = true;
  } catch (e) {
    try { tracker?.dispose(); } catch { /* ignore */ }
    tracker = null;
    setup.hidden = false;
    arRoot.hidden = true;
    if (stage) {
      stage.hidden = true;
      if (document.fullscreenElement) void document.exitFullscreen();
    }
    startBtn.disabled = false;
    setAr(`启动失败：${e instanceof Error ? e.message : e}`);
  }
};

function closeStage() {
  running = false;
  try { tracker?.dispose(); } catch { /* ignore */ }
  tracker = null;
  try { splatViewer?.viewer?.dispose?.(); } catch { /* ignore */ }
  splatViewer = null;
  splatInner = null;
  renderer?.dispose();
  renderer?.domElement.remove();
  renderer = null;
  scene = null;
  t3 = null;
  anchor = null;
  splatRoot = null;
  markerVisible = false;
  revealed = false;
  exploreMode = false;
  gyroQ0 = null;
  gyroDelta = null;
  joystick.hidden = true;
  if (document.fullscreenElement) void document.exitFullscreen();
  // Standalone scan page hides the viewfinder; the dgs stage keeps it.
  if (logEls.length === 0) arRoot.hidden = true;
  setup.hidden = false;
  startBtn.disabled = false;
  if (stage) stage.hidden = true;
  wasFullscreen = false;
}
if (exitBtn) exitBtn.onclick = closeStage;
document.addEventListener("fullscreenchange", () => {
  if (wasFullscreen && !document.fullscreenElement) closeStage();
});

