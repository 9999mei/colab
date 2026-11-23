# Colab 通用 GPU 管理器 + 本机统一 API 网关

在本机通过一个网页（`http://127.0.0.1:8766`）管理多个 Google Colab 账号，按预设自动申请 GPU、部署 `models.json` 中的模型、监控整机显存/内存/磁盘与账号余额，并通过一个带 API Key 鉴权的局域网统一网关（`http://<本机局域网IP>:8000`）对外提供模型接口。

```text
本机浏览器 ──▶ 管理页 (127.0.0.1:8766) ──▶ 多账号部署/监控 ──(SSH ControlMaster + Unix 套接字转发)──▶ Colab VM (agent + vLLM)
本机 / 局域网设备 ──(带 API Key)──▶ 统一网关 (0.0.0.0:8000) ──(/v1/* · /image/<名>/* · /video/<名>/*)──▶ 对应模型 Unix 套接字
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

- **多账号管理**：查看各账号余额、当前消耗速率、预计剩余小时数、可申请 GPU 列表与低余额阈值；低于阈值时可配置为「仅提醒」（桌面通知 + 顶部待处理条）或「自动释放该账号机器」。
- **预设与部署前核算**：一个预设可包含 1 台或多台机器（每台固定账号 + GPU + 1 个或多个模型，如 G4 单机同时跑 `qwen3.8-27b-uc-1m` + `qwen3-8b-fp8`）。点击部署前会在锁内核算目录有效性、显存、磁盘、GPU 资格、余额、单账号并发台数与模型名唯一性，任一项不通过则列出全部原因拒绝部署且零 Colab 调用。
- **实时监控与防误建机**：实时展示整机显存/内存/磁盘、每实例状态、日志与本次花费；SSH 断线、本地记录被删或 VM 自我释放均**不会**自动开出新机器。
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
| `/image/<模型名>/*` | 图像生成（第 2 期接入） | 剥离 `/image/<模型名>` 前缀转发至对应 ComfyUI 实例 |
| `/video/<模型名>/*` | 视频生成（第 3 期接入） | 剥离 `/video/<模型名>` 前缀转发至对应视频实例 |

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

---

## 5. 模型目录与硬件规格（`models.json`）

`models.json` 是模型、GPU 规格、引擎磁盘开销与单账号并发上限的唯一配置来源。修改后可在管理页点击「重新加载目录」即时生效；若文件存在语法或字段错误，管理器会保留最后一份有效目录并在顶部报错，**正在运行的模型转发不受影响**。

- **单账号并发上限**：`platform.max_machines_per_account = 2`（经真实 T4 并发实测确认同账号可同时申请 2 台）。
- **内置 LLM 条目**：
  - `qwen3.8-27b-uc-1m`（模型名 `qwen3.8-27b`，1M 上下文，约 65 GB 显存 / 31 GB 磁盘）
  - `qwen3.8-27b-uc-512k`（模型名 `qwen3.8-27b-512k`，512K 上下文，约 55 GB 显存 / 31 GB 磁盘）
  - `qwen3.8-27b-official-1m`（模型名 `qwen3.8-27b-official`，官方 FP8，1M 上下文）
  - `qwen3-8b-fp8`（模型名 `qwen3-8b`，官方 FP8 小模型，约 18 GB 显存 / 10 GB 磁盘，可与 27B 同机部署在 G4 96 GB 上）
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
