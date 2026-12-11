# TraceAR-3D-Demo

用一张照片生成 AR 内容的 Web Demo：

- [TraceAR](https://github.com/Dimerry/TraceAR) 负责识别照片并输出位姿；
- SHARP 从同一张照片生成 3D Gaussian Splatting（3DGS）；
- 浏览器里用 3DGS 渲染器把内容贴回照片，并支持陀螺仪 + 摇杆探索。

仓库只包含**我们自己的代码和 MIT 许可的 TraceAR SDK**，不包含 Apple 的源码、模型权重或转换后的模型文件。

## 快速开始（按硬件选）

| 你的硬件 | 用哪条路 |
|---|---|
| NVIDIA CUDA | `serve_torch.py` + CUDA 版 PyTorch |
| Intel Arc 独显 | OpenVINO + `SHARP_DEVICE=GPU` |
| 没有独显 | `serve_torch.py` + CPU PyTorch |

不论哪条路，Web 端都需要 **HTTPS** 才能打开摄像头（`localhost` 除外）。

## 页面

| 地址 | 内容 |
|---|---|
| `/` | 扫描页：导入照片 → 生成 marker + 3DGS → ✓ → 全屏扫描 |
| `/debug.html` | 调试外壳：目标检测 / 3DGS 两个分页 |
| `/detect.html` | debug 子页：上传标志物、启动相机、检测框 + 立体方块 |
| `/dgs.html` | debug 子页：照片 → marker + 3DGS → 相机扫描 |

## 架构

```
浏览器 (Vite + TypeScript)
  ├─ TraceAR SDK (WASM)   marker 编译、识别、位姿
  └─ 3DGS 渲染 (@mkkellogg/gaussian-splats-3d)
        │
        │  /sharp-api/predict  (照片)
        ▼
3DGS 服务 (FastAPI)
  ├─ serve.py         OpenVINO：CPU / Intel Arc GPU
  └─ serve_torch.py   PyTorch：CUDA / CPU
        │
        ▼
  SHARP 模型 → .ply
```

## 仓库结构

```
apps/demo/          Web 前端（Vite + TypeScript）
  index.html        扫描页
  debug.html        调试外壳（两个分页）
  detect.html       目标检测子页
  dgs.html          3DGS 子页
  src/              scan.ts / detect.ts / debug.css
packages/tracear/   TraceAR SDK（MIT，含预编译 wasm）
service/            FastAPI 3DGS 服务
  serve.py          OpenVINO 后端（CPU / Intel GPU）
  serve_torch.py    PyTorch 后端（CUDA / CPU）
  postprocess.py    预处理、反投影、PLY 写出
tools/export_ov.py  PyTorch → OpenVINO IR
deploy/windows/     Caddy + 启动脚本
```

## 不包含什么

- Apple `ml-sharp` 的源码
- SHARP 模型权重
- 转换后的 OpenVINO IR / ONNX
- 示例 `.ply` 和示例照片
- TLS 证书

你需要自己准备模型，并遵守 Apple 的许可证。

## 模型与许可

SHARP 由 Apple 发布：

- 代码：<https://github.com/apple/ml-sharp>
- 模型：`sharp_2572gikvuh.pt`
- **模型许可是 Research Purposes，非商业**（见其 `LICENSE_MODEL`）。

本项目不重新分发模型。商用前必须自行取得授权。

## 1. 准备 SHARP

```bash
git clone https://github.com/apple/ml-sharp.git
cd ml-sharp
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

下载 checkpoint（首次运行 SHARP 也会自动下载）：

```bash
curl -L -o sharp_2572gikvuh.pt \
  https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt
```

## 2A. Intel GPU：OpenVINO（Arc 独显）

`serve.py` 使用 OpenVINO 运行导出的 IR。适用于：

- Intel Arc 独显（如 B580）
- Intel CPU 仅用于性能基准；输出质量明显差于 PyTorch，不推荐实际使用
- Intel 核显（UHD 770 实测不可用）

### 安装

```bash
pip install -r service/requirements.txt
```

### 导出 OpenVINO IR

在 SHARP 的 Python 环境里（需要 `sharp` 包）：

```bash
python tools/export_ov.py \
  --checkpoint /path/to/sharp_2572gikvuh.pt \
  --out /path/to/sharp-fp16.xml \
  --fp16
```

会生成 `sharp-fp16.xml` + `sharp-fp16.bin`（约 1.3 GB，FP16）。

### 运行

CPU：

```bash
set SHARP_MODEL=C:\models\sharp-fp16.xml
set SHARP_DEVICE=CPU
set SHARP_PORT=8787
python service/serve.py
```

Intel Arc（Windows 需要最新的 Arc 驱动）：

```bash
set SHARP_MODEL=C:\models\sharp-fp16.xml
set SHARP_DEVICE=GPU
python service/serve.py
```

健康检查：

```bash
curl http://127.0.0.1:8787/healthz
# {"ok":true,"device":"GPU","name":"Intel(R) Arc(TM) B580 Graphics (dGPU)"}
```

参考性能（FP16，1536×1536）：

| 设备 | 延迟 |
|---|---:|
| Arc B580 FP16 | 441 ms |
| Arc B580 FP32 | 2950 ms |
| i5-13500 CPU | 41.3 s |
| UHD 770 | 不可用（推理挂死） |

## 2B. NVIDIA / AMD：PyTorch 后端

`serve_torch.py` 直接使用 Apple 的 PyTorch 模型，适合 NVIDIA CUDA 用户；Linux 上的 AMD ROCm 也走同一路径（PyTorch ROCm 沿用 CUDA API）。

```bash
# 在 ml-sharp clone 里
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install fastapi uvicorn python-multipart plyfile pillow numpy

set SHARP_CHECKPOINT=C:\models\sharp_2572gikvuh.pt
set SHARP_DEVICE=cuda
python service/serve_torch.py
```

**CPU 用户推荐用这个后端**（质量与官方实现一致），只是速度慢于 GPU。

### AMD（ROCm，仅 Linux）

PyTorch 的 ROCm 版本对外仍使用 `cuda` 设备名：

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
# 按你的 ROCm 版本选 wheel
set SHARP_CHECKPOINT=/path/to/sharp_2572gikvuh.pt
set SHARP_DEVICE=cuda
python service/serve_torch.py
```

Windows 上的 AMD 显卡没有官方 ROCm 支持；本仓库不支持 DirectML。Windows + A 卡请用 CPU 后端，或改用 Linux。

> NVIDIA CUDA 和 AMD ROCm 路径都没有在对应硬件上实测；模型前向与 Apple 官方实现相同，后处理用本仓库的 numpy 版本。

## 服务 API

两个后端暴露同一组接口：

```
GET  /healthz
     -> {"ok":true,"device":"GPU","name":"Intel(R) Arc(TM) B580 Graphics (dGPU)"}

POST /predict
     multipart/form-data, field "file" = 图片
     -> application/octet-stream: SHARP 3DGS .ply
```

Web 端请求同源的 `/sharp-api/predict`，由同一台机器上的反向代理转到 `127.0.0.1:8787`。
Web 与 3DGS 服务部署在同一台机器上。

## 3. 构建 Web

需要 Node 20+：

```bash
npm install
npm run build:sdk     # 编译 packages/tracear
npm run build         # 输出 apps/demo/dist
```

开发服务器：

```bash
npm run dev
```

产物在 `apps/demo/dist/`，包含 `index.html`、`debug.html`、`detect.html`、`dgs.html`。

## 4. 部署

### Windows 原生

`deploy/windows/` 里有：

- `Caddyfile`：HTTPS 静态站 + `/sharp-api/` 反代到 `127.0.0.1:8787`
- `run-caddy.bat`
- `run-service.bat`

步骤：

1. 下载 [Caddy for Windows](https://caddyserver.com/download)，把 `caddy.exe` 放到 `C:\tracear-demo\`。
2. 把 Web 产物放到 `C:\tracear-demo\public\`。
3. 把证书放到 `C:\tracear-demo\certs\cert.pem` / `key.pem`。
4. 复制 `Caddyfile`、`run-caddy.bat`、`run-service.bat`。
5. 防火墙放行 `19830`（Web）；`8787` 只绑定 `127.0.0.1`，不需要对外放行。
6. 用计划任务以 `SYSTEM` 身份开机启动两个 bat。

打开：`https://<host>:19830/`。

### Linux / nginx

把 `apps/demo/dist/` 作为静态根目录，并反代：

```nginx
location /sharp-api/ {
    proxy_pass http://127.0.0.1:8787/;
    proxy_request_buffering off;
    proxy_read_timeout 300s;
    client_max_body_size 64m;
}
```

## 配置

| 变量 | 默认 | 说明 |
|---|---|---|
| `SHARP_MODEL` | `C:\sharp-bench\sharp-fp16.xml` | OpenVINO IR |
| `SHARP_DEVICE` | `GPU` | `CPU` / `GPU` / `GPU.0` |
| `SHARP_HOST` | `127.0.0.1` | 服务绑定地址（只给同机反代用） |
| `SHARP_PORT` | `8787` | 服务端口 |
| `SHARP_CACHE` | `C:\sharp-service\cache` | 服务端 PLY 缓存 |
| `SHARP_CHECKPOINT` | `sharp_2572gikvuh.pt` | PyTorch 后端权重 |
| `SHARP_DEVICE`（torch） | `cuda` / `cpu` | PyTorch 后端设备 |

## 缓存

- **服务端**：按图片 SHA-256 缓存 `.ply` 到 `SHARP_CACHE`。同一张图第二次请求直接返回。
- **浏览器**：`index.html` 把 marker 和 3DGS 存进 Cache Storage（`tracear-sharp-photo-v1`），同一张照片不重复编译/下载。

实测（B580）：新图 3.16 s，缓存命中 67 ms，进程冷启动首次推理 14.4 s。

## 故障排查

- **摄像头打不开**：必须是 HTTPS 或 localhost；检查浏览器相机权限，关闭其它占用相机的页面。
- **页面能开但 3DGS 不显示**：确认 `/sharp-api/healthz` 能返回设备名，且 3DGS 的 `render=ready`。
- **Intel GPU 不可见**：更新 Arc 驱动；`benchmark_app -d GPU` 能列出设备才行。
- **UHD 770 卡住**：已确认不可用，不要在这块核显上跑完整 SHARP。
- **PLY 下载很慢**：大文件走公网时受单连接/TCP 影响，局域网会快很多；服务端和浏览器都有缓存。

## 已知限制

- 单张图像、固定 1536×1536 内部推理，模型较重。
- UHD 770 无法完成 SHARP 推理。
- WebXR / ARCore 路线已放弃（部分设备无法安装 ARCore）。
- 陀螺仪只提供旋转，平移靠摇杆；长时间使用会漂移。
- SHARP 的模型许可仅限研究用途。

## 第三方组件

- [TraceAR SDK](packages/tracear)：MIT，上游 <https://github.com/CagKebabi/TraceAR>，维护分支 <https://github.com/Dimerry/TraceAR>。
  - 当前 SDK 版本：`0.4.3-photon.1`。
  - 本仓库的 SDK 源码额外包含一个 `pause()/resume()` 补丁，用于手动探索模式。
- [@mkkellogg/gaussian-splats-3d](https://github.com/mkkellogg/GaussianSplats3D)：MIT。
- [Poppins](https://fonts.google.com/specimen/Poppins)：SIL OFL 1.1（见 `apps/demo/public/fonts/`）。
- [Caddy](https://caddyserver.com/)：Apache-2.0（部署时单独下载）。

本项目代码：MIT，见 [LICENSE](LICENSE)。
