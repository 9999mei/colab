# Colab 通用 GPU 管理器 + 本机统一 API 网关

在本机通过一个网页（`http://127.0.0.1:8766`）管理多个 Google Colab 账号，按预设自动申请 GPU、部署 `models.json` 中的模型、监控整机显存/内存/磁盘与账号余额，并通过一个带 API Key 鉴权的局域网统一网关（`http://<本机局域网IP>:8000`）对外提供模型接口。

```text
本机浏览器 ──▶ 管理页 (127.0.0.1:8766) ──▶ 多账号部署/监控 ──(SSH ControlMaster + Unix 套接字转发)──▶ Colab VM (agent + vLLM / ComfyUI)
本机 / 局域网设备 ──(带 API Key)──▶ 统一网关 (0.0.0.0:8000) ──(/v1/* · /image/<名>/* & /ws · /video/<名>/* & /ws)──▶ 对应模型 Unix 套接字
```

---

## 1. 一次性准备

1. 安装 Google 官方 Colab 命令行工具：
   ```bash
   uv tool install google-colab-cli
   ```
2. 准备 Ed25519 SSH 密钥（Colab 拒绝 RSA 密钥）：
   ```bash
   ls ~/.ssh/id_ed25519 || ssh-keygen -t ed25519
   ```
3. 登录首个账号（二选一）：
   - 若此前已用 `colab usage` 登录过钥匙串账号，管理器首次启动会自动一次性导入该账号；
   - 或直接启动管理器，在管理页点击「添加账号」按提示完成 OAuth 授权（支持添加多个账号，凭据隔离存储在 `~/.config/colab-manager/accounts/`，权限 `0600`）。

---

## 2. 快速开始

```bash
cd ~/桌面/colab
./qwen.sh                                # 启动后台管理器与网关（已在运行时直接复用）并打开管理页
./qwen.sh claude                         # 仅 1 个 LLM 运行时自动选定并带 Key 启动 Claude Code
./qwen.sh claude --model qwen3.8-27b -p "你好"  # 多个 LLM 同时运行时用 --model 指定
./qwen.sh quit                           # 核验进程身份后优雅退出后台管理器与网关
```

- 旧版命令行子命令（`up`、`check`、`logs`、`env`、`down`）已全部移除，所有申请、部署、查看日志与停止释放都在管理页完成。
- `./qwen.sh quit` 仅退出本机管理器与网关进程，**不会**主动释放正在运行的 Colab VM；已部署的 VM 会按自身空闲释放设定继续运行并在空闲到期后自我释放。再次执行 `./qwen.sh` 会自动接管仍在运行的机器，不会重复部署。

---

## 3. 管理页功能（`http://127.0.0.1:8766`）

管理页采用左侧 5 TAB 清单布局（`运行中` / `预设` / `账号` / `网关` / `模型目录`）与右侧详情及实时日志抽屉：

- **多账号管理**：查看各账号余额、当前消耗速率、预计剩余小时数、可申请 GPU 列表与低余额阈值；低于阈值时可配置为「仅提醒」（桌面通知 + 顶部待处理条）或「自动释放该账号机器」。
- **模板微调部署与部署前核算**：既可直接部署已保存预设，也可点击「`+ 部署设备`」任选预设作模板并临时微调（微调默认不影响原预设，也可勾选同时更新或另存新预设）。弹窗内实时调用后端核算目录有效性、显存、磁盘、GPU 资格、余额、单账号并发台数与模型名唯一性，任一项不通过则列出全部原因并禁用提交。
- **实时监控、历史分离与防误建机**：表格式清单实时展示整机显存/CPU/内存/磁盘、每实例状态与已出图/已出视频计数，点击行滑出右侧详情与实时日志抽屉；活跃机器与「历史已结束」分离展示并支持一键清空历史记录。SSH 断线、本地记录被删或 VM 自我释放均**不会**自动开出新机器。
- **本次花费估算**：按「部署开始时余额 − 当前/结束后余额」计算，机器结束后以首次成功查询的余额冻结最终花费；若运行期间观察到同账号存在其他机器重叠，会标注「含同账号其他机器」。
- **未受管理机器**：自动识别同账号下不在本管理器记录中的 Colab 会话（例如旧脚本或浏览器打开的会话），支持在页面直接同步释放，失败时行内显示具体错误。
- **空闲自动释放（`0` / `15` / `30` / `60` 分钟）**：
  - 由 VM 侧代理依据 `/content/colab-agent/idle-minutes` 独立计时，即使关闭本机管理器或电脑合盖，到期后 VM 仍会调用 `google.colab.runtime.unassign()` 自我释放。
  - **重要警告**：将空闲释放设为 **`0`（关闭）** 会同时关闭**全部自动释放**（包括空闲释放、部署超时未服务释放，以及磁盘/显存不足等**确定性失败**后的 30 秒自动释放）。选择 `0` 后务必留意状态并手动停止，避免持续计费。

---

## 4. 局域网统一 API 网关（`http://<本机IP>:8000`）

### 鉴权（强制全来源）
- 网关监听 `0.0.0.0:8000`，**所有路径、所有来源（含 `127.0.0.1`）均必须携带 API Key**。
- Key 保存在 `~/.config/colab-manager/gateway.key`（`0600`），可在管理页查看/复制/重生成（重生成后旧 Key 立即失效），或命令行读取：
  ```bash
  ./qwen.sh  # 确保已初始化；或用 colab venv python 执行 python -m manager key
  ```
- 支持两种请求头：
  - `Authorization: Bearer <API_KEY>`
  - `x-api-key: <API_KEY>`
- 缺 Key 或错误 Key 返回 `401 invalid_api_key`。

### 路由与状态码
| 前缀 | 用途 | 说明 |
|---|---|---|
| `/v1/*` | LLM（OpenAI & Anthropic 兼容） | `GET /v1/models` 仅列当前可用 LLM；`POST /v1/chat/completions`、`/v1/completions`、`/v1/messages`、`/v1/messages/count_tokens` 按请求体 `model` 字段转发 |
| `/image/<模型名>/*` 与 `/image/<模型名>/ws` | 图像生成与 4K 放大（ComfyUI） | 剥离 `/image/<模型名>` 前缀转发 HTTP（`/upload/image`、`/prompt`、`/api/jobs`、`/view` 等）及原始字节 WebSocket 实时进度 |
| `/video/<模型名>/*` 与 `/video/<模型名>/ws` | 视频生成（ComfyUI · MiniMax H3） | 剥离 `/video/<模型名>` 前缀流式转发 HTTP（含大视频上传、`%2F` userdata 与 `Range` 断点下载）及 WebSocket 实时进度 |

常见错误码：`401 invalid_api_key`（鉴权失败）、`404 model_not_found` / `unknown_path`（目录无此模型或未知路径）、`503 not_deployed` / `not_ready`（目录中有该模型但未运行或正在部署中）、`502 upstream_unreachable`（转发上游异常）。

### 调用示例

将 `<HOST>` 替换为 `127.0.0.1`（本机）或管理页「网关」区显示的局域网 IP（如 `192.168.x.x`），`<KEY>` 替换为网关 API Key：

**curl（OpenAI 流式对话）**
```bash
curl -N "http://<HOST>:8000/v1/chat/completions" \
  -H "Authorization: Bearer <KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3.8-27b", "stream": true, "messages": [{"role": "user", "content": "写一个快速排序"}]}'
```

**Python（OpenAI SDK）**
```python
from openai import OpenAI

client = OpenAI(base_url="http://<HOST>:8000/v1", api_key="<KEY>")
stream = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "写一个线程安全的 LRU 缓存"}],
    stream=True,
    temperature=1.0, top_p=0.95, extra_body={"top_k": 20},
)
for chunk in stream:
    delta = chunk.choices[0].delta
    print(getattr(delta, "reasoning", None) or delta.content or "", end="", flush=True)
```
关闭思考直接回答时，可附带 `temperature=0.7, top_p=0.8, presence_penalty=1.5, extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}`。

**Anthropic SDK / 兼容客户端**
```python
from anthropic import Anthropic

client = Anthropic(base_url="http://<HOST>:8000", api_key="<KEY>")  # 不带 /v1，自动发送 x-api-key
```

**Claude Code**
```bash
./qwen.sh claude                         # 单模型自动选中
./qwen.sh claude --model qwen3-8b        # 多模型时显式指定
```
（注：WebSearch 为 Anthropic 服务端工具，自建 vLLM 后端不支持。）

### 图像生成与 4K 放大调用（`/image/<模型名>/*` 与 `/ws`）

- **仅限带 Key 的 API 客户端**：所有 `/image/<模型名>/*` 与 WebSocket `/image/<模型名>/ws` 请求都必须携带 `Authorization: Bearer <KEY>` 或 `x-api-key: <KEY>`，**不提供**浏览器免鉴权直开原生 ComfyUI 界面的通道。
- 管理页「网关」区对 `/image` 路由点击「测试一下」时，会经真实网关运行一张零权重 64×48 轻量自测图并自动删除生成的 `consolesmoke_*` 文件（不计入已出图统计）。

**curl（上传参考图 → 提交工作流 → 查状态 → 下载成品 PNG）**
```bash
# 1. 上传参考图（多图编辑可重复上传）
curl -fsS -X POST "http://<HOST>:8000/image/qwen-image-2.1/upload/image" \
  -H "x-api-key: <KEY>" \
  -F "image=@ref1.png"

# 2. 提交 ComfyUI API 工作流 JSON（prompt.json 中可串联 Qwen-Image 2.1 2K 与 SeedVR2 4K 放大）
curl -fsS -X POST "http://<HOST>:8000/image/qwen-image-2.1/prompt" \
  -H "Authorization: Bearer <KEY>" \
  -H "Content-Type: application/json" \
  --data-binary @prompt.json

# 3. 轮询任务状态并下载输出 PNG
curl -fsS "http://<HOST>:8000/image/qwen-image-2.1/api/jobs/<PROMPT_ID>" \
  -H "Authorization: Bearer <KEY>"

curl -fsS "http://<HOST>:8000/image/qwen-image-2.1/view?filename=<FILENAME>&type=output" \
  -H "Authorization: Bearer <KEY>" -o output.png
```

**Python（WebSocket 实时进度监听，带 API Key）**
```python
import asyncio, json, websockets

async def watch(host: str, key: str, client_id: str) -> None:
    uri = f"ws://{host}:8000/image/qwen-image-2.1/ws?clientId={client_id}"
    async with websockets.connect(uri, additional_headers={"Authorization": f"Bearer {key}"}) as ws:
        async for msg in ws:
            if isinstance(msg, str):
                print(json.loads(msg).get("type"))

asyncio.run(watch("<HOST>", "<KEY>", "my-client-1"))
```

### 视频生成调用（`/video/minimax-h3/*` 与 `/ws` · 第 3 期）

- **仅限带 Key 的 API 客户端**：与 `/image` 相同，所有 `/video/<模型名>/*` 与 `/video/<模型名>/ws` 请求均强制 `Authorization: Bearer <KEY>` 或 `x-api-key: <KEY>`，不提供浏览器直开页面。
- **自动部署内置节点与工作流**：部署 `minimax-h3` 时，管理器会自动将仓库内置的 `comfy_assets/custom_nodes/h3_router`（`H3AutoRouter`）与 `comfy_assets/workflows/h3_auto_api.json` 随代理包同步至 VM；统一工作流默认启用 LightX2V 8 步 768p Turbo LoRA（FL2V `v1.2` / Ref2V `v1.1`、`euler`）、ComfyUI 原生 `BlockSparseAttention`（`sol-attn`）与原生 `Sol-H3-VAE` 快速解码，并支持 3D 潜空间 2× 放大保音轨。
- **网关一键自测**：管理页「网关」区对 `/video` 路由点击「测试」会跑一条零权重 64×48 轻量 MP4 自测并校验封装与尺寸，自动清理 `consolesmoke_*`（不计入「已出视频」）。

**命令行客户端（`clients/h3_client.py`，默认读 `~/.config/colab-manager/gateway.key`）**
```bash
# 文生视频（默认 8 步 Turbo + sol-attn + Sol-H3-VAE）
python3 clients/h3_client.py --prompt "a cat surfing at sunset" --seconds 5

# 图生视频 / 首尾帧 / 参考图 + 控制视频 + 2× 潜空间放大（1920x1088 保音轨）
python3 clients/h3_client.py --prompt "she smiles and waves" --image face.png --upscale 2
python3 clients/h3_client.py --prompt "<Picture 1> walks" --image hero.png --control clay.mp4 --control-type depth

# 关闭某项加速开关或指向局域网网关
python3 clients/h3_client.py --url "http://<HOST>:8000/video/minimax-h3" --api-key "<KEY>" \
  --prompt "cinematic waterfall" --no-turbo --no-sparse-attn --no-fast-decode
```

**Python SDK（`clients/h3_client.py:H3Client`）**
```python
from clients.h3_client import H3Client

client = H3Client("http://<HOST>:8000/video/minimax-h3", api_key="<KEY>")
res = client.generate(
    "a knight walks through a castle",
    images=["knight.png"],
    control_video="clay_render.mp4",
    control_type="depth",
    upscale=2.0,
    sparse_attn=True,
    fast_decode=True,
)
print(res["files"], res["route"])
```

- **原 `~/桌面/h3_colab` 退役说明**：`h3_router`、升级版统一工作流与 `H3Client` 已全部迁入本仓库（`comfy_assets/` 与 `clients/h3_client.py`）作为唯一权威来源；原 `~/桌面/h3_colab` 已退役（本仓库不会自动删除该目录，确认无需保留后可自行归档清理）。

---

## 5. 模型目录与硬件规格（`models.json`）

`models.json` 是模型、GPU 规格、引擎磁盘开销与单账号并发上限的唯一配置来源。修改后可在管理页点击「重新加载目录」即时生效；若文件存在语法或字段错误，管理器会保留最后一份有效目录并在顶部报错，**正在运行的模型转发不受影响**。

- **单账号并发上限**：`platform.max_machines_per_account = 2`（经真实 T4 并发实测确认同账号可同时申请 2 台）。
- **内置 LLM 条目（`vllm` 引擎，额外引擎盘 `12 GB`）**：
  - `qwen3.8-27b-uc-1m`（模型名 `qwen3.8-27b`，1M 上下文，约 65 GB 显存 / 31 GB 磁盘）
  - `qwen3.8-27b-uc-512k`（模型名 `qwen3.8-27b-512k`，512K 上下文，约 55 GB 显存 / 31 GB 磁盘）
  - `qwen3.8-27b-official-1m`（模型名 `qwen3.8-27b-official`，官方 FP8，1M 上下文）
  - `qwen3-8b-fp8`（模型名 `qwen3-8b`，官方 FP8 小模型，约 18 GB 显存 / 10 GB 磁盘，可与 27B 或生图模型同机部署在 G4 96 GB 上）
- **内置图像与视频条目（`comfyui` 引擎，额外引擎盘 `8 GB`，共享固定 `/content/comfy-runtime`）**：
  - `qwen-image-2.1-uc`（模型名 `qwen-image-2.1`，`60 GB` 显存 / `66 GB` 模型盘，含引擎共 `74 GB` 磁盘，部署超时 `60` 分钟；支持文生图、多参考图编辑（最多 10 张）、原生 2K 及 SeedVR2 4K 放大；VM 上自动将 14.23 GB 无审查 BF16 GGUF 无损转换为 ComfyUI 原生拆开布局 safetensors 并在就绪前跑 19 节点全链冒烟测试）。
  - `minimax-h3`（模型名 `minimax-h3`，`int8_convrot` 精度，`80 GB` 显存 / `75 GB` 模型盘，11 份已验证权重共 `68.60 GiB`，部署超时 `90` 分钟；与 `qwen-image-2.1-uc` 共用同一钉死 ComfyUI `cu130` 主线运行时，支持 T2V / I2V / 首尾帧 / 多参考音视频 / Fun ControlNet + Depth Anything 3 / 3D 潜空间 2× 放大保音轨；就绪前自动同步仓库内置 `h3_router` 与 `h3_auto_api.json` 并运行真权重 `SaveVideo` MP4 冒烟测试）。
- **固定共享路径与复用优先边界**：
  - VM 侧使用固定共享缓存路径：vLLM 权重按 `repo@revision` 存于 `/content/models/vllm/`（如 1M 与 512K 共享同一份 31 GB 权重）；ComfyUI 运行时与权重固定存于 `/content/comfy-runtime/` 与 `/content/models/comfyui/`（已转换并校验通过的 safetensors 会同时跳过源 GGUF 下载与转换）；`./qwen.sh`、vLLM 与 ComfyUI 均优先复用已运行的健康进程，不重复拉起。
  - **边界说明**：上述复用在**同一台 Colab VM 生命周期内**生效；一旦机器被 `unassign()` 释放后再次申请新 VM，Colab 新机 `/content` 为空盘，仍需重新下载权重与建环境。
- **ComfyUI 同机混部显存提醒**：ComfyUI 采用动态显存分配（无硬上限开关）。与 vLLM 同机部署在 G4（96 GB）时，管理器强制先启 vLLM 锁定显存份额、再启 ComfyUI；但在高分辨率多图编辑或 4K 放大峰值下 ComfyUI 仍可能出现显存波动或 OOM，追求稳定建议为 `qwen-image-2.1-uc` 分配独立 G4。
- **GPU 磁盘标定说明**：标注「估」的 GPU 磁盘容量（`disk_estimated: true`）为估算值，待真机实测后逐步回填实测值。

---

## 6. 从旧版 `qwen.sh` 升级迁移

如果你此前使用过旧版 `./qwen.sh up/down`：

1. **停止旧的 Colab 会话**：
   ```bash
   colab stop -s qwen
   ```
   也可以直接启动新版 `./qwen.sh`，在管理页的「未受管理机器」列表中一键同步释放。
2. **退出残留的旧 SSH 端口转发**（避免占用 8000 端口）：
   ```bash
   ssh -S ~/.cache/qwen38/ssh.sock -O exit colab-qwen 2>/dev/null || true
   ```
3. **关于旧缓存目录 `~/.cache/qwen38`**：新版管理器数据存放在 `~/.config/colab-manager/` 与 `~/.cache/colab-manager/`，**不会自动删除 `~/.cache/qwen38`**，确认不再需要后可自行清理。
4. **端口被占用报错**：若 `8766`（管理页）或 `8000`（网关）已被其他程序占用，启动时会直接退出（退出码 `1`）并打印占用者的 `pid` 与命令行（若属其他用户则显示「其他用户的进程」），结束冲突进程后重试即可。

---

## 7. 注意事项与合规提示

- **计费与配额**：申请到 GPU 即开始按 Colab 计费规则消耗计算单元；G4 没货（HTTP 503）时管理器每 3 分钟自动重试，最多 2 小时，可随时在管理页取消。
- **单 SSH 连接限制**：Colab 每台机器仅允许 1 条 SSH 连接，管理器通过单条 ControlMaster 复用全部操作；请勿同时另行运行 `colab ssh` 连接同一台托管机器（会触发 HTTP 429）。
- **服务条款**：请遵守 Google Colab 服务条款与计算单元使用规范，勿滥用免费/付费配额。
