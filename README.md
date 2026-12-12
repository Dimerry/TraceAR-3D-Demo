# TraceAR-3D-Demo

用**同一张照片**生成 AR 内容：

1. [TraceAR](https://github.com/Dimerry/TraceAR) 把照片编译成 marker，并在摄像头画面里识别它、输出 6DoF 位姿；
2. Apple SHARP 从这张照片生成 3D Gaussian Splatting（3DGS）；
3. 浏览器把 3DGS 贴回照片，支持陀螺仪旋转 + 摇杆平移。

本文是**唯一的部署文档**：从零开始，按顺序做完即可部署。仓库不包含 Apple 的源码、模型权重、OpenVINO IR、示例照片或 TLS 证书，这些需要你按本文自行准备。

---

## 目录

1. [部署前准备](#1-部署前准备)
2. [选择后端](#2-选择后端)
3. [通用准备：代码、Node、SHARP](#3-通用准备代码nodesharp)
4. [后端 A：OpenVINO（Intel Arc）](#4-后端-aopenvino-intel-arc)
5. [后端 B：PyTorch（NVIDIA / AMD / CPU）](#5-后端-bpytorch-nvidia--amd--cpu)
6. [构建 Web](#6-构建-web)
7. [HTTPS 反向代理](#7-https-反向代理)
8. [启动与验证](#8-启动与验证)
9. [页面使用](#9-页面使用)
10. [配置参考](#10-配置参考)
11. [缓存、性能与磁盘](#11-缓存性能与磁盘)
12. [故障排查](#12-故障排查)
13. [已知限制与许可](#13-已知限制与许可)
14. [第三方组件](#14-第三方组件)

---

## 1. 部署前准备

### 硬件

| 硬件 | 建议后端 | 说明 |
|---|---|---|
| NVIDIA CUDA 显卡 | PyTorch（`serve_torch.py`） | 质量与官方实现一致；未在对应硬件实测 |
| Intel Arc 独显（如 B580） | OpenVINO（`serve.py`） | 最快；B580 FP16 约 441 ms/张 |
| 只有 CPU | PyTorch CPU | 质量好，但约 40–60 s/张 |
| Intel UHD 770 核显 | 不要使用 | 实测 OpenVINO 推理挂死 |

- 内存：建议 16 GB 以上；CPU 推理建议 32 GB。
- 磁盘：模型 checkpoint 约 **2.7 GB**，OpenVINO FP16 IR 约 **1.3 GB**，每个 PLY 约 **64 MB**；建议预留 **10 GB+**。
- 手机和主机需要在同一局域网，手机能访问主机的 HTTPS 端口。

### 软件

- Git
- Node.js **20+**（构建 Web）
- Python **3.13**（SHARP 上游 `.python-version` 推荐；3.11+ 通常也可，但优先 3.13）
- 浏览器：Android Chrome / iOS Safari（需要 HTTPS 才能开摄像头）

### 许可

SHARP 模型是 **Research Purposes，非商业**（见 `LICENSE_MODEL`）。商用前必须自行取得 Apple 授权。仓库不重新分发模型。

---

## 2. 选择后端

| 你的环境 | 后端 | 反向代理 |
|---|---|---|
| Windows + Intel Arc | `service/serve.py`（OpenVINO GPU） | `deploy/windows/Caddyfile` |
| Windows + NVIDIA | `service/serve_torch.py`（CUDA） | Caddy |
| Windows + 无独显 | `service/serve_torch.py`（CPU） | Caddy |
| Linux + NVIDIA | `serve_torch.py`（CUDA） | Caddy / nginx |
| Linux + Intel Arc | `serve.py`（OpenVINO GPU） | Caddy / nginx |
| Linux + AMD | `serve_torch.py`（ROCm，仅 Linux） | Caddy / nginx |

**Intel 核显（UHD 770）不要尝试跑 SHARP。** Intel CPU 只建议用于性能基准，OpenVINO CPU 输出质量明显差于 PyTorch。

部署顺序：

- 所有后端：**3.1 → 3.2 → 3.3 → 6 → 7 → 8**
- Intel Arc：再插入 **4**
- NVIDIA / AMD / CPU：再插入 **5**

---

## 3. 通用准备：代码、Node、SHARP

### 3.1 获取本仓库

```bash
git clone https://github.com/Dimerry/TraceAR-3D-Demo.git
cd TraceAR-3D-Demo
```

### 3.2 安装 Node 依赖并确认

```bash
node -v        # 需要 v20+
npm ci
```

> `packages/tracear` 里已经包含预编译的 wasm。**部署 Web 不需要 Rust / wasm-pack**。只有你要改 SDK 的 Rust 源码时，才需要回到 TraceAR 主仓库重新构建 wasm。

### 3.3 准备 SHARP（模型与 Python 环境）

在仓库外准备一个目录，例如 `/opt/ml-sharp` 和 `/opt/models`：

```bash
git clone https://github.com/apple/ml-sharp.git /opt/ml-sharp
cd /opt/ml-sharp

python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
sharp --help                        # 能打印帮助说明环境 OK
```

下载 checkpoint（约 2.7 GB）：

```bash
mkdir -p /opt/models
wget -O /opt/models/sharp_2572gikvuh.pt \
  https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt
```

> SHARP 首次运行也会自动下载到 `~/.cache/torch/hub/checkpoints/`。手动下载后，用环境变量指向该文件即可。

Windows PowerShell：

```powershell
git clone https://github.com/apple/ml-sharp.git C:\ml-sharp
cd C:\ml-sharp
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
Invoke-WebRequest `
  -Uri https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt `
  -OutFile C:\models\sharp_2572gikvuh.pt
```

---

## 4. 后端 A：OpenVINO（Intel Arc）

适用于 Intel Arc 独显。CPU 也可运行，但输出质量明显差于 PyTorch，不推荐实际使用。

### 4.1 安装服务依赖

在 TraceAR-3D-Demo 根目录：

```bash
python3 -m venv .venv-service
source .venv-service/bin/activate      # Windows: .venv-service\Scripts\activate
pip install -r service/requirements.txt
```

Windows 使用：

```powershell
py -3.13 -m venv .venv-service
.\.venv-service\Scripts\Activate.ps1
pip install -r service/requirements.txt
```

`service/requirements.txt` 包含 FastAPI、uvicorn、OpenVINO、NumPy、Pillow、plyfile 等。

### 4.2 导出 OpenVINO IR

导出脚本需要 `sharp` + `torch` + `openvino`。在 ml-sharp 环境里补装 OpenVINO：

```bash
source /opt/ml-sharp/.venv/bin/activate
pip install openvino
```

然后在 TraceAR-3D-Demo 根目录运行：

```bash
/opt/ml-sharp/.venv/bin/python tools/export_ov.py \
  --checkpoint /opt/models/sharp_2572gikvuh.pt \
  --out /opt/models/sharp-fp16.xml \
  --fp16
```

Windows：

```powershell
C:\ml-sharp\.venv\Scripts\python.exe tools\export_ov.py `
  --checkpoint C:\models\sharp_2572gikvuh.pt `
  --out C:\models\sharp-fp16.xml `
  --fp16
```

会生成：

- `/opt/models/sharp-fp16.xml`（约 2.7 MB）
- `/opt/models/sharp-fp16.bin`（约 1.3 GB）

建议使用 `--fp16`：Arc B580 上 FP16 约 **441 ms**，FP32 约 **2.95 s**。

> 如果提示 `ModuleNotFoundError: sharp`，说明你用的不是 ml-sharp 的 venv。激活 `/opt/ml-sharp/.venv` 后再运行，或直接在 ml-sharp 目录中用它的 Python 执行本脚本。

### 4.3 启动 OpenVINO 服务

Linux：

```bash
export SHARP_MODEL=/opt/models/sharp-fp16.xml
export SHARP_DEVICE=GPU
export SHARP_HOST=127.0.0.1
export SHARP_PORT=8787
export SHARP_CACHE=/var/lib/tracear-demo/cache

.venv-service/bin/python service/serve.py
```

Windows：编辑 `deploy/windows/run-service.bat`：

```bat
set SHARP_MODEL=C:\models\sharp-fp16.xml
set SHARP_DEVICE=GPU
set SHARP_PORT=8787
set SHARP_CACHE=C:\tracear-demo\cache
python serve.py
```

- 如果用虚拟环境，把最后的 `python` 改成 `C:\tracear-demo\.venv-service\Scripts\python.exe` 的完整路径。
- `SHARP_HOST=127.0.0.1` 表示只给同机反向代理访问；不要把它暴露到公网。
- `SHARP_DEVICE` 可以是 `CPU`、`GPU`、`GPU.0` 等；具体名称用 `benchmark_app -d GPU` 或 OpenVINO 示例确认。

健康检查：

```bash
curl http://127.0.0.1:8787/healthz
# {"ok":true,"device":"GPU","name":"Intel(R) Arc(TM) B580 Graphics (dGPU)"}
```

### 4.4 Intel Arc 驱动 / Linux 权限

- Windows：安装最新 Intel Arc 驱动。
- Linux：把运行服务的用户加入 `render` / `video` 组，或给 `/dev/dri` 授权：

```bash
sudo usermod -aG render,video tracear
# 重新登录后生效；或临时：
sudo setfacl -m u:tracear:rw /dev/dri/renderD128 /dev/dri/card0
```

### 4.5 参考性能（1536×1536）

| 设备 | 延迟 |
|---|---:|
| Arc B580 FP16 | 441 ms |
| Arc B580 FP32 | 2950 ms |
| i5-13500 CPU | 41.3 s |
| UHD 770 | 不可用（推理挂死） |

---

## 5. 后端 B：PyTorch（NVIDIA / AMD / CPU）

`service/serve_torch.py` 直接使用 Apple 的 PyTorch 模型，质量与官方实现一致。它需要 `sharp` 包，因此**使用 `/opt/ml-sharp/.venv` 这个环境**运行。

### 5.1 安装依赖

```bash
source /opt/ml-sharp/.venv/bin/activate

# NVIDIA CUDA（按你的 CUDA 版本选 wheel）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 或 CPU
# pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install fastapi uvicorn python-multipart plyfile pillow numpy
```

> `plyfile` / `pillow` / `numpy` 通常已随 ml-sharp 安装，这里显式写出是为了避免环境差异。

### 5.2 启动

```bash
export SHARP_CHECKPOINT=/opt/models/sharp_2572gikvuh.pt
export SHARP_DEVICE=cuda       # 没有 CUDA 用 cpu
export SHARP_PORT=8787

/opt/ml-sharp/.venv/bin/python service/serve_torch.py
```

Windows：

```bat
set SHARP_CHECKPOINT=C:\models\sharp_2572gikvuh.pt
set SHARP_DEVICE=cuda
set SHARP_PORT=8787
C:\ml-sharp\.venv\Scripts\python.exe service\serve_torch.py
```

注意：

- `serve_torch.py` 当前**固定监听 `0.0.0.0`**（不是 `127.0.0.1`）。如果主机在不可信网络，请用防火墙限制 8787，或改成 `127.0.0.1` 后重启。
- `serve_torch.py` **没有服务端 PLY 缓存**；浏览器端仍有 Cache Storage 缓存。
- CPU 推理约 40–60 s/张，适合验证，不适合高并发。

### 5.3 AMD ROCm（仅 Linux）

PyTorch 的 ROCm 版本对外仍使用 `cuda` 设备名：

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
# 按你的 ROCm 版本选择 wheel
export SHARP_CHECKPOINT=/opt/models/sharp_2572gikvuh.pt
export SHARP_DEVICE=cuda
/opt/ml-sharp/.venv/bin/python service/serve_torch.py
```

Windows 上的 AMD 显卡没有官方 ROCm 支持；本仓库不支持 DirectML。Windows + A 卡请用 CPU，或改用 Linux。

> NVIDIA CUDA 和 AMD ROCm 路径没有在对应硬件上实测；模型前向与 Apple 官方实现相同，后处理是本仓库的 NumPy 版本。

---

## 6. 构建 Web

在 TraceAR-3D-Demo 根目录：

```bash
npm ci
npm run build
```

产物在：

```text
apps/demo/dist/
```

包含 `index.html`、`debug.html`、`detect.html`、`dgs.html` 和静态资源。

### 部署到子路径

默认 `base` 是 `/`。如果要部署到 `https://example.com/tracear-demo/`：

```bash
BASE_PATH=/tracear-demo/ npm run build
```

并让反向代理把 `/tracear-demo/` 指向 `apps/demo/dist`。

> 注意：页面里的 `fetch("/sharp-api/predict")` 是**根路径**，`BASE_PATH` 只影响静态资源。子路径部署时仍要在站点根路径反代 `/sharp-api`；否则需要改 `apps/demo/src/scan.ts` 里的请求路径。

### 开发服务器

```bash
npm run dev
```

- 默认使用自签名 HTTPS（`@vitejs/plugin-basic-ssl`），方便手机通过局域网访问。
- `NO_SSL=1 npm run dev` 可关闭自签名证书，仅适合 `localhost`。
- **开发服务器不会自动代理 `/sharp-api`**。要联调后端，请用生产构建 + Caddy/nginx，或在 `apps/demo/vite.config.ts` 的 `server` 中加：

```ts
server: {
  proxy: {
    "/sharp-api": "http://127.0.0.1:8787",
  },
},
```

---

## 7. HTTPS 反向代理

摄像头（`getUserMedia`）要求 **HTTPS 或 localhost**。生产部署一定是：

```text
手机浏览器
   │ HTTPS
   ▼
Caddy / nginx
   ├─ /            -> apps/demo/dist 静态文件
   └─ /sharp-api/  -> 127.0.0.1:8787
```

证书必须被手机信任；否则摄像头会打不开。局域网自签名证书需要在手机上安装/信任其 CA。

### 7.1 Windows：使用现成的 Caddy 配置

仓库里已有：

```text
deploy/windows/Caddyfile
deploy/windows/run-caddy.bat
deploy/windows/run-service.bat
```

推荐布局：

```text
TraceAR-3D-Demo\
  service\
  deploy\windows\
    caddy.exe          ← 下载后放这里
    Caddyfile
    run-caddy.bat
    run-service.bat
C:\tracear-demo\
  public\              ← 把 apps/demo/dist/* 复制到这里
  certs\
    cert.pem
    key.pem
  cache\               ← SHARP_CACHE，可自动创建
C:\models\
  sharp-fp16.xml
  sharp-fp16.bin
```

步骤：

1. 构建 Web：`npm run build`。
2. 把 `apps/demo/dist/*` 复制到 `C:\tracear-demo\public\`。
3. 下载 [Caddy for Windows](https://caddyserver.com/download)，把 `caddy.exe` 放到 `deploy\windows\`。
4. 准备证书，放到 `C:\tracear-demo\certs\cert.pem` 和 `key.pem`。
   - 证书的 SAN 必须包含手机访问用的域名或 IP（例如 `192.168.1.50`）。
5. 按你的模型路径编辑 `deploy\windows\run-service.bat` 的 `SHARP_MODEL`、`SHARP_DEVICE`、`SHARP_CACHE` 和 Python 路径。
6. **在 `deploy\windows\` 目录原地运行**两个 bat：
   - `run-service.bat`
   - `run-caddy.bat`
   不要把它们复制到 `C:\tracear-demo\`，因为脚本里的相对路径是按 `deploy\windows` 计算的。
7. Windows 防火墙放行 **19830**（Web）；8787 只给反代访问，不需要对外放行。  
   如果使用 `serve_torch.py`，它默认绑定 `0.0.0.0`，请额外用防火墙阻止外部访问 8787。
8. 用“任务计划程序”以你的用户（或专用服务账号）开机启动两个 bat。不要用 `SYSTEM` 除非你确认它能访问 Python 环境、模型目录和缓存目录。

`deploy/windows/Caddyfile` 当前内容：

```caddyfile
{
	admin off
}

https://:19830 {
	tls C:/tracear-demo/certs/cert.pem C:/tracear-demo/certs/key.pem
	root * C:/tracear-demo/public
	encode gzip

	@sharp path /sharp-api/*
	handle @sharp {
		uri strip_prefix /sharp-api
		reverse_proxy 127.0.0.1:8787
	}
	handle {
		file_server
	}
}
```

打开：`https://<host>:19830/`。

### 7.2 Linux：Caddy（推荐）

有域名时，Caddy 可以自动申请/续期证书：

```caddyfile
demo.example.com {
	encode gzip
	root * /srv/tracear-demo/public
	handle_path /sharp-api/* {
		reverse_proxy 127.0.0.1:8787
	}
	file_server
}
```

- `handle_path` 会去掉 `/sharp-api` 前缀，再转发到后端的 `/predict`、`/healthz`。
- Web 产物放到 `/srv/tracear-demo/public`。
- 用 `caddy run --config /etc/caddy/Caddyfile` 或系统 Caddy 服务启动。

只用局域网 IP + 自签证书时：

```caddyfile
https://192.168.1.50:19830 {
	tls /etc/tracear-demo/certs/cert.pem /etc/tracear-demo/certs/key.pem
	encode gzip
	root * /srv/tracear-demo/public
	handle_path /sharp-api/* {
		reverse_proxy 127.0.0.1:8787
	}
	file_server
}
```

### 7.3 Linux：nginx

```nginx
server {
    listen 443 ssl http2;
    server_name demo.example.com;

    ssl_certificate     /etc/tracear-demo/certs/cert.pem;
    ssl_certificate_key /etc/tracear-demo/certs/key.pem;

    root  /srv/tracear-demo/public;
    index index.html;

    # 手机照片可能较大；按需调整
    client_max_body_size 64m;

    location /sharp-api/ {
        proxy_pass http://127.0.0.1:8787/;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # 大 PLY 下载 + 慢 CPU 推理
        proxy_request_buffering off;
        proxy_buffering off;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }

    location / {
        try_files $uri $uri/ /index.html;
    }
}
```

- `proxy_pass` 末尾的 `/` 很重要：它会把 `/sharp-api/predict` 变成 `/predict`。
- 防火墙放行 443（和 80，如果使用 HTTP 跳转/ACME）。

### 7.4 systemd（Linux）

假设代码放在 `/opt/tracear-demo`，先创建运行用户和缓存目录：

```bash
sudo useradd --system --home /opt/tracear-demo --shell /usr/sbin/nologin tracear
sudo mkdir -p /var/lib/tracear-demo/cache
sudo chown -R tracear:tracear /opt/tracear-demo /var/lib/tracear-demo
sudo usermod -aG render,video tracear   # Intel GPU；重新登录/重启服务后生效
```

`/etc/tracear-demo.env`：

```bash
SHARP_MODEL=/opt/models/sharp-fp16.xml
SHARP_DEVICE=GPU
SHARP_HOST=127.0.0.1
SHARP_PORT=8787
SHARP_CACHE=/var/lib/tracear-demo/cache
```

`/etc/systemd/system/tracear-3dgs.service`：

```ini
[Unit]
Description=TraceAR SHARP 3DGS service
After=network.target

[Service]
Type=simple
User=tracear
Group=tracear
WorkingDirectory=/opt/tracear-demo/service
EnvironmentFile=/etc/tracear-demo.env
ExecStart=/opt/tracear-demo/.venv-service/bin/python serve.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

PyTorch 后端把 `ExecStart` 改成 `serve_torch.py`，并确保该 Python 环境里能 `import sharp`（通常直接使用 `/opt/ml-sharp/.venv`，或在该 venv 中 `pip install -e /opt/ml-sharp`）。环境文件改成：

```bash
SHARP_CHECKPOINT=/opt/models/sharp_2572gikvuh.pt
SHARP_DEVICE=cuda
SHARP_PORT=8787
```

启动：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now tracear-3dgs
sudo systemctl status tracear-3dgs
```

---

## 8. 启动与验证

### 8.1 后端直连

```bash
curl -s http://127.0.0.1:8787/healthz
```

应返回 JSON，包含 `ok`、`device`、`name`。

直接生成一张 PLY：

```bash
curl -s -F "file=@/path/to/photo.jpg" \
  http://127.0.0.1:8787/predict \
  -o /tmp/out.ply

ls -lh /tmp/out.ply
head -c 3 /tmp/out.ply; echo   # 应输出 ply
```

第一次新图会慢；OpenVINO 后端之后会命中服务端缓存（同一张图第二次很快）。

### 8.2 通过反向代理

```bash
curl -k https://demo.example.com/sharp-api/healthz
curl -k -F "file=@/path/to/photo.jpg" \
  https://demo.example.com/sharp-api/predict \
  -o /tmp/out.ply
```

### 8.3 Web 页面

浏览器打开：

```text
https://<host>:19830/          # Windows 默认
https://demo.example.com/      # Linux/Caddy/nginx
```

页面应能正常加载；控制台里没有 404 `/sharp-api`。

### 8.4 完整验证清单

- [ ] `/healthz` 返回设备名
- [ ] `/sharp-api/healthz` 通过 HTTPS 返回
- [ ] Web 页面能打开
- [ ] 上传照片后，marker 编译成功
- [ ] 3DGS 生成/传输完成，页面出现 ✓
- [ ] 手机允许摄像头权限
- [ ] 对准同一张照片，3D 内容出现
- [ ] 移动手机时内容跟随，退出后再次进入命中缓存

---

## 9. 页面使用

| 地址 | 内容 |
|---|---|
| `/` | 扫描页：导入照片 → 生成 marker + 3DGS → ✓ → 全屏扫描 |
| `/debug.html` | 调试外壳：目标检测 / 3DGS 两个分页 |
| `/detect.html` | 上传 marker、启动相机、检测框 + 立体方块 |
| `/dgs.html` | 照片 → marker + 3DGS → 相机扫描 |

扫描流程：

1. 在 `/` 选择一张**纹理丰富、非对称、不过曝**的照片。
2. 页面会用 512px 编译 marker，并请求 `/sharp-api/predict` 生成 3DGS。
3. 看到 ✓ 后点“开始扫描”，允许摄像头。
4. 把摄像头对准**同一张照片**（打印出来，或显示在另一块屏幕上），保持整张照片在画面内。
5. 内容出现后，用陀螺仪旋转视角，用摇杆平移探索。
6. 右上角 × 退出；同一张照片再次使用会命中浏览器 Cache Storage。

---

## 10. 配置参考

### OpenVINO（`service/serve.py`）

| 变量 | 默认 | 说明 |
|---|---|---|
| `SHARP_MODEL` | `C:\sharp-bench\sharp-fp16.xml` | OpenVINO IR `.xml`；Linux 必须设置 |
| `SHARP_DEVICE` | `GPU` | `CPU` / `GPU` / `GPU.0` |
| `SHARP_HOST` | `127.0.0.1` | 服务绑定地址；只给同机反代用 |
| `SHARP_PORT` | `8787` | 服务端口 |
| `SHARP_CACHE` | `C:\sharp-service\cache` | 服务端 PLY 缓存目录 |

### PyTorch（`service/serve_torch.py`）

| 变量 | 默认 | 说明 |
|---|---|---|
| `SHARP_CHECKPOINT` | `sharp_2572gikvuh.pt` | 权重路径；建议绝对路径 |
| `SHARP_DEVICE` | `cuda`（可用时）/`cpu` | `cuda` / `cpu`；ROCm 也用 `cuda` |
| `SHARP_PORT` | `8787` | 服务端口 |

> `serve_torch.py` 当前固定绑定 `0.0.0.0`，且没有 `SHARP_HOST` / `SHARP_CACHE`。

### Web（Vite）

| 变量 | 默认 | 说明 |
|---|---|---|
| `BASE_PATH` | `/` | 子路径部署，如 `/tracear-demo/` |
| `NO_SSL` | 未设置 | `1` 时开发服务器关闭自签名 HTTPS |

---

## 11. 缓存、性能与磁盘

### 缓存

- **服务端（仅 OpenVINO）**：按图片 SHA-256 把 `.ply` 存到 `SHARP_CACHE`；同一张图第二次直接返回。
- **浏览器**：`index.html` 把 marker 和 3DGS 存进 Cache Storage（`tracear-sharp-photo-v1`），同一张照片不重复编译/下载。
- PyTorch 后端没有服务端缓存，但浏览器缓存仍生效。

### 性能（参考，B580 / 1536×1536）

| 项目 | 数值 |
|---|---:|
| Arc B580 FP16 新图 | 3.16 s |
| Arc B580 FP16 缓存命中 | 67 ms |
| 进程冷启动首次推理 | 14.4 s |
| CPU（i5-13500） | 41.3 s |
| UHD 770 | 不可用 |

### 磁盘

- checkpoint：约 2.7 GB
- OpenVINO FP16 IR：约 1.3 GB
- 每个 PLY：约 64 MB（缓存会持续增长）
- Python venv + 依赖：数 GB

---

## 12. 故障排查

### 日志

- Windows：`deploy\windows\caddy.log`、`deploy\windows\service.log`
- Linux：`journalctl -u tracear-3dgs -f`

### Web / 反向代理

- **404 `/sharp-api/...`**  
  Caddy 用 `handle_path` 或 `uri strip_prefix`；nginx 的 `proxy_pass` 末尾要有 `/`。
- **413 Request Entity Too Large**  
  nginx 加 `client_max_body_size 64m;`。
- **502 Bad Gateway**  
  后端没启动或端口不对：先 `curl http://127.0.0.1:8787/healthz`。
- **页面能开但 3DGS 不显示**  
  确认 `/sharp-api/healthz` 正常；浏览器控制台看 PLY 请求和 3DGS `render=ready`。
- **PLY 下载很慢**  
  文件约 64 MB；公网单连接会慢，局域网会快很多；服务端/浏览器都有缓存。

### 后端

- **`ModuleNotFoundError: sharp`**  
  你用的不是 ml-sharp 的 venv；激活 `/opt/ml-sharp/.venv`，并确认 `pip install -e .` 成功。
- **`ModuleNotFoundError: postprocess`**  
  从 `service/` 目录运行，或在仓库根目录运行 `python service/serve_*.py`。
- **`ModuleNotFoundError: fastapi/openvino/plyfile`**  
  安装 `service/requirements.txt`（OpenVINO）或 PyTorch 依赖。
- **OpenVINO 找不到模型**  
  Linux 默认路径是 Windows 路径；设置 `SHARP_MODEL` 为绝对路径。
- **Intel GPU 不可见**  
  更新 Arc 驱动；`benchmark_app -d GPU` 能列出设备才行；Linux 检查 `render`/`video` 权限。
- **UHD 770 卡住**  
  已确认不可用，不要在这块核显上跑完整 SHARP。
- **CPU 太慢**  
  用 PyTorch CPU 保证质量；或换 Arc/CUDA。

### 摄像头 / HTTPS

- **摄像头打不开**  
  必须是 HTTPS 或 localhost；证书要被手机信任；检查浏览器相机权限；关闭其它占用相机的页面。
- **自签名证书**  
  手机需要安装/信任对应 CA，或使用受信任域名证书。仅点“继续访问”不一定能获得可用的安全上下文。

### Windows 计划任务

- **bat 找不到 service**  
  在 `deploy\windows\` 原地运行；`run-service.bat` 里的 `..\..\service` 是相对该目录的。
- **SYSTEM 启动失败**  
  改用你的用户/专用账号，确保能访问 Python venv、模型路径、缓存目录和 GPU。
- **端口占用**  
  检查 19830 / 8787 是否已被其它进程占用。

### 缓存 / 权限

- **服务端缓存写入失败**  
  给运行用户 `SHARP_CACHE` 写权限；Linux 可用 `/var/lib/tracear-demo/cache`。
- **换图后还是旧内容**  
  浏览器 Cache Storage 按 SHA-256 区分；同一张图会命中，换图应重新生成。清缓存可删 `tracear-sharp-photo-v1`。

---

## 13. 已知限制与许可

- 单张图像、固定 1536×1536 内部推理，模型较重。
- UHD 770 无法完成 SHARP 推理。
- WebXR / ARCore 路线已放弃（部分设备无法安装 ARCore）。
- 陀螺仪只提供旋转，平移靠摇杆；长时间使用会漂移。
- SHARP 模型许可仅限研究用途，商用需自行取得 Apple 授权。
- `serve_torch.py` 绑定 `0.0.0.0` 且无服务端缓存；生产部署请用防火墙/反代限制访问。
- NVIDIA CUDA / AMD ROCm 路径未在对应硬件实测。

---

## 14. 第三方组件

- [TraceAR SDK](packages/tracear)：MIT，上游 <https://github.com/CagKebabi/TraceAR>，维护分支 <https://github.com/Dimerry/TraceAR>。
  - 本 demo 内置 SDK 版本：`0.4.3-photon.1`。
  - 本仓库 SDK 源码额外包含 `pause()/resume()` 补丁，用于手动探索模式。
- [Apple ml-sharp](https://github.com/apple/ml-sharp)：模型与源码遵循 Apple 的 LICENSE / LICENSE_MODEL（研究用途）。
- [@mkkellogg/gaussian-splats-3d](https://github.com/mkkellogg/GaussianSplats3D)：MIT。
- [Poppins](https://fonts.google.com/specimen/Poppins)：SIL OFL 1.1（见 `apps/demo/public/fonts/`）。
- [Caddy](https://caddyserver.com/)：Apache-2.0（部署时单独下载）。

本项目代码：MIT，见 [LICENSE](LICENSE)。
