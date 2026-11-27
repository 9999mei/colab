# Colab 通用 GPU 管理器 + 本机统一 API 网关

通过一个网页（本机 `http://127.0.0.1:8766`；在「网关」页开启「局域网访问管理页」后，同一局域网的设备也可用 `http://<本机局域网IP>:8766` 打开，无口令）管理多个 Google Colab 账号，按预设自动申请 GPU、部署 `models.json` 中的模型、监控整机显存/内存/磁盘与账号余额，并通过一个带 API Key 鉴权的局域网统一网关（`http://<本机局域网IP>:8000`）对外提供模型接口。

```text
本机浏览器（开启局域网访问后也含局域网设备）──▶ 管理页 (:8766) ──▶ 多账号部署/监控 ──(SSH ControlMaster + Unix 套接字转发)──▶ Colab VM (agent + vLLM / ComfyUI)
本机 / 局域网设备 ──(带 API Key)──▶ 统一网关 (0.0.0.0:8000) ──(/v1/* · /image/<名>/* & /ws · /video/<名>/* & /ws)──▶ 对应模型 Unix 套接字
```

---

## 1. 一次性准备

支持 macOS 与 Linux（`qwen.sh` 兼容 macOS 自带的 `/bin/bash` 3.2）。

1. **依赖自动检查与安装**：`./qwen.sh` 启动时依次检查 `uv`、Google 官方 Colab 命令行工具（`google-colab-cli`）与 Ed25519 SSH 密钥（Colab 拒绝 RSA 密钥）。缺哪一项就先打印将要执行的确切命令再执行：
   - `uv`：`curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh`（不改动你的 shell 配置）；
   - Colab 命令行：`uv tool install google-colab-cli`；
   - 密钥：`ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/id_ed25519`（已有密钥时绝不覆盖或修改）。

   安装目录不在 `PATH` 中也没关系：管理器会在 `PATH` 与 uv 的工具目录中查找 `colab`。某一步安装失败时会打印该命令及其输出并退出，不会启动管理器。两次启动同时进行时只有一个会安装，另一个会提示正在等待（并给出启动锁路径）；被中断（`Ctrl-C`）或被结束的启动会释放该锁。`./qwen.sh quit` 与 `./qwen.sh claude` 从不安装任何东西。也可以事先手动执行上面三条命令。
2. 登录首个账号（二选一）：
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

## 3. 管理页功能（本机 `http://127.0.0.1:8766`）

管理页采用左侧 TAB 清单布局（`运行中`、`生成`、`预设`、`账号`、`网关`、`模型目录`）与右侧详情及实时日志抽屉（macOS 用 `open`、Linux 用 `xdg-open` 打开页面；桌面通知在 Linux 用 `notify-send`、macOS 用 `osascript`，通知失败不影响运行，页面顶部同样显示）：

- **多账号管理**：查看各账号余额、当前消耗速率、预计剩余小时数、可申请 GPU 列表与低余额阈值；低于阈值时可配置为「仅提醒」（桌面通知 + 顶部待处理条）或「自动释放该账号机器」。
- **模板微调部署与部署前核算**：既可直接部署已保存预设，也可点击「`+ 部署设备`」任选预设作模板并临时微调（微调默认不影响原预设，也可勾选同时更新或另存新预设）。弹窗内实时调用后端核算目录有效性、显存、磁盘、GPU 资格、余额、单账号并发台数与模型名唯一性，任一项不通过则列出全部原因并禁用提交。
- **实时监控、历史分离与防误建机**：表格式清单实时展示整机显存/CPU/内存/磁盘、每实例状态与已出图/已出视频计数，点击行滑出右侧详情与实时日志抽屉；活跃机器与「历史已结束」分离展示并支持一键清空历史记录。SSH 断线、本地记录被删或 VM 自我释放均**不会**自动开出新机器。
- **本次花费估算**：按「部署开始时余额 − 当前/结束后余额」计算，机器结束后以首次成功查询的余额冻结最终花费；若运行期间观察到同账号存在其他机器重叠，会标注「含同账号其他机器」。
- **未受管理机器**：自动识别同账号下不在本管理器记录中的 Colab 会话（例如旧脚本或浏览器打开的会话），支持在页面直接同步释放，失败时行内显示具体错误。同账号有申请正在等待时，只有该申请可能接管的机器（申请开始后才出现、未被本管理器其他记录占用、GPU 型号与申请的相同）暂不列出；其他机器照常列出，可释放或接管。**管理器从不自行释放未受管理机器**，余额低于阈值时也不会（它可能是你自己的笔记本）：在你接管或释放之前它一直计费，页面顶部的待处理条会说明。
- **接管并部署（网页启动的机器）**：在 Colab 网页上手动启动的 GPU 机器（账号须已添加到管理器）出现在未受管理机器中后，可点「接管并部署」。
  - **检查**：管理器先用独立的 SSH 连接检查这台机器，只读不写：GPU 型号、显存总量与已用、内存、`/content` 磁盘、是否有本管理器的代理在运行、是否留有代理目录或模型缓存。检查完一定关闭连接；连接未能正常关闭时不保留结果，请过几分钟再检查。
  - **何时不能接管**：没有 NVIDIA GPU（CPU、TPU 运行时不提供接管）、有多块 GPU、显存已被占用超过 1 GiB，或已有代理在运行。不能接管的结果不保留，处理后（例如在笔记本里释放显存）再点一次即重新检查。
  - **部署**：可接管时，弹窗固定显示该账号与实测硬件，选择模型、名称与空闲释放后确认。部署前核算按**实测**显存与可用磁盘进行（例如网页 A100 80 GB 可部署目录中 A100 记为 40 GB 而放不下的模型），并核对余额与授权；**单账号并发上限不约束接管**（它只限制管理器自己申请的机器）。检查结果保留 10 分钟，过期须重新检查。
  - **接管之后**：与管理器申请的机器相同，包括监控、路由、空闲释放、低余额自动释放与停止（停止即释放这台机器）。上传代理包前，管理器会清除另一个部署留在 `/content/colab-agent` 中的内容（`/content/models`、`/content/comfy-runtime` 等模型缓存保留并复用）；若另一个部署的代理仍在运行，部署失败并写明其进程号，机器按下文失败规则处理。
  - **请勿再用该网页笔记本**：接管后请不要在该网页笔记本中运行单元格，也不要重启它的运行时。部署是否使用该笔记本自己的内核尚未实测：若是，正在运行的单元格会让代理启动排在其后并导致部署失败；重启运行时会结束代理，机器随后无代理、无空闲释放地持续计费，直到你手动停止（页面会显示心跳过期提醒）。网页标签页关闭后机器还能存活多久也尚未实测。
- **空闲自动释放（`0` / `15` / `30` / `60` 分钟）**：
  - 由 VM 侧代理依据 `/content/colab-agent/idle-minutes` 独立计时，即使关闭本机管理器或电脑合盖，到期后 VM 仍会调用 `google.colab.runtime.unassign()` 自我释放。
  - **重要警告**：将空闲释放设为 **`0`（关闭）** 会同时关闭**全部自动释放**（包括空闲释放、部署超时未服务释放，以及磁盘/显存不足等**确定性失败**后的 30 秒自动释放）。选择 `0` 后务必留意状态并手动停止，避免持续计费。
- **已结束机器的失败原因**：机器结束后，若它因失败而结束，「历史已结束」中同样显示失败原因。
- **远端代理启动须经确认**：上传代理包后，管理器以 VM 上出现本次部署的状态文件为准确认代理已运行；每次启动等待 120 秒，未出现则结束该次启动并重试，最多 3 次（代理自带单实例锁，重试不会出现两个代理）。3 次都未运行时部署判定失败，显示最后一次启动的原始错误，并立即通过正常停止流程释放（空闲释放为 `0` 时不释放，只显示失败与原因）；上传代理包或建立 SSH 连接失败（代理尚未运行）同样如此处理。这些原因都不是确定性失败，机器结束原因记为「未在服务超时自动释放」（与代理对未能服务的部署所用的名称相同）；只有按旧计划无法打包内置资源才记为确定性失败。失败原因会写明发生了什么，以及释放的实际结果：已释放、释放未完成（附原因），或因空闲释放为 `0` 而保留（仍在计费，需手动停止）。
- **局域网访问管理页（默认关闭）**：「网关」页的开关打开后，同一局域网（10.x、172.16–31.x、192.168.x 地址）的设备无需口令即可打开管理页（`http://<本机局域网IP>:8766`，页面上显示可复制的地址）和其中的「打开 ComfyUI」；`./qwen.sh` 启动或复用时多打印一行「局域网访问已开启：<地址>」。开关立即生效、重启后保持；关闭时先回应这次操作，再立即断开所有经局域网地址建立的连接（页面、生成事件流、原生界面），已开始的部署和已排队的任务照常进行。其他网络（公网地址、169.254.x、100.64.x、IPv6）任何时候都不服务；网站也不能借浏览器操作管理器（只接受与到达地址一致的 Host 和同源 Origin）。设置无法保存时：关闭仍对本次运行生效并提示未保存，开启不生效。风险见第 8 节。
- **实例失败的判定**：实例进程退出即判定失败，并给出退出码或终止信号（`SIGKILL` 多为内存不足被系统终止）；进程仍在而健康接口不响应时，每次未响应都记入代理日志，连续 5 分钟不响应才判定卡死。任务运行超过模型的 `max_run_minutes` 仍按卡死处理。

### 3.1 生成（图像 / 视频）

「生成」页列出所有运行中的图像 / 视频实例（含正在生成与排队的任务数），选中后：

- **表单来自实例自身**：参数（名称、类型、默认值、范围、选项、中文标签与说明、基础 / 高级分组、素材类型与张数上限）都直接读自该实例上工作流入口节点的定义，页面不另存参数清单。
- **素材上传**：图片 / 视频 / 音频经管理器上传到该实例；若模型设了上传上限，超过上限的文件在发送前即被拒绝，实例自身的拒绝原因也会原样显示。
- **进度与结果**：提交后经管理器连接实例的事件流，显示步数与阶段；完成后内嵌显示图片 / 视频 / 音频，其他类型提供下载。「最近结果」直接读自实例自己的任务列表（自测任务不列出），管理器不另存任务记录；刷新页面后会以同一会话 ID 重新连接并继续显示进度。
- **未提供生成时的原因**（实例照常列出，表单位置显示原因）：
  - 实例尚未就绪 → 显示当前状态（如「实例当前部署中，暂不可用」）；
  - 「由旧版本部署，重新部署后可用」：该机器由旧版管理器部署，没有记录所用工作流；
  - 「此模型没有带入口的内置工作流，可打开 ComfyUI 使用」：该模型声明的内置工作流都没有入口节点（例如表单新增、权重文件与内置工作流不对应的模型）；
  - 「本机内置工作流已更新，重新部署后可用」：仓库中的工作流文件与该机器部署时所用版本不同。
  - 生成始终使用该机器部署时所用的那份工作流（按部署时记录的哈希核对），从不读取实例用户目录中可被改动的副本；运行中的机器不会被上传新节点或新工作流，重新部署是唯一的更新方式。

### 3.2 打开 ComfyUI（原生界面）

「生成」页每个实例旁有「打开 ComfyUI」：它为这一个实例开一个由系统分配端口的独立监听（`http://<打开管理页时用的主机名>:<端口>/`），在根路径转发该实例完整的 ComfyUI HTTP 与 WebSocket 界面。与管理页同一规则：本机回环地址始终可用，局域网地址只在开启「局域网访问管理页」时可用。

- Host 必须是连接到达的地址加该端口（本机为 `127.0.0.1` / `localhost`），Origin 必须是该监听自己的来源（WebSocket 升级必须带 Origin）；它与管理接口不同源，ComfyUI 页面脚本读不到网关 Key、也不能操作机器。
- 实例就绪时开启，机器结束时关闭；SSH 重连期间端口保持不变并返回 503 与原因，原生页面在重连后可继续使用。端口只在管理器重启后改变，此前打开的原生页面需从「生成」页重新打开。
- 按钮旁的三条说明：
  1. 在 ComfyUI 里保存的工作流存放在 VM 上，机器释放后即被删除；
  2. 空闲计时只统计排队中 / 运行中的任务，在原生界面里浏览不算忙碌；
  3. 编辑内置工作流后请另存为新名称：API 客户端从同一个库读取内置工作流，覆盖保存后直到重新部署前它们都会拿到被改过的版本（「生成」页不受影响）。

### 3.3 模型目录（新增 / 编辑 / 删除）

「模型目录」页可直接新增、编辑、删除模型（写回 `models.json`）：

- **只填仓库与路径**：每个权重文件填写 HuggingFace 仓库、文件路径与目标文件夹；「检查」时后端从 HuggingFace 解析出提交、大小、sha256 与最终目标路径，一次列出全部问题（含无法解析、限流可重试、缺字段、工作流加载器文件名与权重不对应等），有任何问题时不能保存。vLLM 模型输入的分支 / 标签 / 留空会被解析成 40 位提交保存。
- **保存与并发**：保存时先在锁外按检查得到的提交解析每个文件，再在部署启动所用的同一把锁下核对文件指纹、校验整份目录、核对是否在用并原子写入；`models.json` 在检查后被手动或在另一个页签修改过时，提示「models.json 已被修改，请重新读取后再保存」。只改动被编辑的条目，其余文本保持不变。
- **限制**：
  - 正在被未结束机器使用的模型不能编辑或删除（页面给出机器名）；目录读取出错时拒绝写入，修好后再试；不能删除最后一个模型；模型 ID 创建后不能修改。
  - 删除被预设引用的模型需确认；这些预设随后显示「未知模型」，可在预设编辑器中移除该行。
  - ComfyUI 运行时只能从 `models.json` 已定义的运行时中选择，页面不编辑运行时；格式转换（GGUF → safetensors）块只读保留，其源文件行不可修改或删除；上传上限（MB）为可选项。
  - **新增的模型只有在仓库中存在与它的权重文件对应、并带入口节点的内置工作流时，才会在「生成」页提供生成**；否则它仍可部署、可经网关调用、可「打开 ComfyUI」使用。不支持第三方（git）自定义节点与非 HuggingFace 权重来源。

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
| `/image/<模型名>/*` 与 `/image/<模型名>/ws` | 图像生成与 4K 放大（ComfyUI） | 剥离 `/image/<模型名>` 前缀转发 HTTP（`/upload/image`、`/prompt`、`/api/jobs`、`/view`、`/api/userdata/...` 等）及原始字节 WebSocket 实时进度 |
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

- **网关路径一律带 Key**：所有 `/image/<模型名>/*` 与 WebSocket `/image/<模型名>/ws` 请求都必须携带 `Authorization: Bearer <KEY>` 或 `x-api-key: <KEY>`。浏览器里用图像模型请走管理页「生成」页或「打开 ComfyUI」（见 3.1、3.2），它们默认只在本机提供、开启「局域网访问管理页」后局域网设备也可用，网关本身没有浏览器入口。
- **内置统一工作流**：部署 `qwen-image-2.1-uc` 时自动同步仓库内置节点包 `comfy_assets/custom_nodes/colab_routers`（入口节点 `QwenImageRouter`）与 `comfy_assets/workflows/qwen_image_auto_api.json`：不放图即文生图（原生 2K），放 1–10 张图即参考图编辑（第 1 张为被编辑图），可选提示词增强（官方 Qwen 3.5 增强模型，带思考）与 SeedVR2 2× 4K 放大。
- 管理页「网关」区对 `/image` 路由点击「测试一下」时，会经真实网关运行一张零权重 64×48 轻量自测图并自动删除生成的 `consolesmoke_*` 文件（不计入已出图统计）。

**命令行客户端（`clients/qwen_image_client.py`，默认输出到 `qwen_image_outputs/`）**
```bash
python3 clients/qwen_image_client.py --prompt "雨后江南古镇，青石板倒映灯笼" --aspect 16:9
python3 clients/qwen_image_client.py --prompt "把 <image1> 的外套换成 <image2> 的牛仔衬衫" --image person.png --image shirt.png --upscale-4k
python3 clients/qwen_image_client.py --url "http://<HOST>:8000/image/qwen-image-2.1" --api-key "<KEY>" --prompt "a lighthouse" --no-enhance
```
两个客户端（图像与视频）都读取服务器上部署的工作流、只把你给出的参数写入其入口节点，其余保持部署时的值；哪些参数是素材由实例上入口节点的定义决定，本地文件会先上传。对旧版管理器部署的机器（工作流没有入口标记、或入口节点没有素材标记）会直接报错并说明期望与实际，请重新部署。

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

- **网关路径一律带 Key**：与 `/image` 相同，所有 `/video/<模型名>/*` 与 `/video/<模型名>/ws` 请求均强制 `Authorization: Bearer <KEY>` 或 `x-api-key: <KEY>`；浏览器里请用管理页「生成」页或「打开 ComfyUI」。
- **自动部署内置节点与工作流**：部署 `minimax-h3` 时，管理器会自动将仓库内置节点包 `comfy_assets/custom_nodes/colab_routers`（入口节点 `H3AutoRouter`）与 `comfy_assets/workflows/h3_auto_api.json` 随代理包同步至 VM；全部用户参数（含参考图尺寸 `ref_image_size` 与控制强度 `control_strength`）都在入口节点上。统一工作流默认启用 LightX2V 8 步 768p Turbo LoRA（FL2V `v1.2` / Ref2V `v1.1`、`euler`）、ComfyUI 原生 `BlockSparseAttention`（`sol-attn`）与原生 `Sol-H3-VAE` 快速解码，并支持 3D 潜空间 2× 放大保音轨。
- **网关一键自测**：管理页「网关」区对 `/video` 路由点击「测试」会跑一条零权重 64×48 轻量 MP4 自测并校验封装与尺寸，自动清理 `consolesmoke_*`（不计入「已出视频」）。

**命令行客户端（`clients/h3_client.py`，默认读 `~/.config/colab-manager/gateway.key`，默认输出到 `h3_outputs/`）**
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

- **原 `~/桌面/h3_colab` 退役说明**：路由节点（现为 `colab_routers` 包）、升级版统一工作流与 `H3Client` 已全部迁入本仓库（`comfy_assets/` 与 `clients/`）作为唯一权威来源；原 `~/桌面/h3_colab` 已退役（本仓库不会自动删除该目录，确认无需保留后可自行归档清理）。

---

## 5. 模型目录与硬件规格（`models.json`）

`models.json` 是模型、GPU 规格、引擎磁盘开销、ComfyUI 运行时与单账号并发上限的唯一配置来源。可在管理页「模型目录」页编辑（见 3.3），也可手动修改后点击「重新加载目录」即时生效；若文件存在问题，管理器会一次列出全部问题、保留最后一份有效目录并在顶部报错，**正在运行的模型转发不受影响**。

- **共享 ComfyUI 运行时**：ComfyUI 仓库与钉死提交、Python 版本、torch 源与包、额外依赖只在 `engines.comfyui.runtimes` 中按名称定义一次（现为 `comfyui-cu130`），ComfyUI 模型以 `engine_args.runtime` 引用它，启动参数与可选的上传上限 `engine_args.max_upload_mb`（MB）留在模型上；旧的内联写法（模型里直接写 `comfyui` / `python` / `torch` / `extra_packages`）不再被读取，会报错并指出条目。部署计划在启动部署时展开运行时，已装好同一运行时的 VM 会直接复用。
- **校验规则（整份目录一次校验）**：vLLM `revision` 必须是 40 位提交；声明的自定义节点与工作流必须存在于仓库；每个声明的工作流的加载器文件名必须与该模型自己的权重文件对应（与部署时同一项检查）；每个模型最多声明一个带入口节点的工作流，且冒烟图必须用到该入口节点。

- **单账号并发上限**：`platform.max_machines_per_account = 2`（经真实 T4 并发实测确认同账号可同时申请 2 台）。它只限制管理器自己申请的机器；接管网页启动的机器不受此上限约束（见 3 节「接管并部署」）。
- **内置 LLM 条目（`vllm` 引擎，额外引擎盘 `12 GB`）**：
  - `qwen3.8-27b-uc-1m`（模型名 `qwen3.8-27b`，1M 上下文，约 65 GB 显存 / 31 GB 磁盘）
  - `qwen3.8-27b-uc-512k`（模型名 `qwen3.8-27b-512k`，512K 上下文，约 55 GB 显存 / 31 GB 磁盘）
  - `qwen3.8-27b-official-1m`（模型名 `qwen3.8-27b-official`，官方 FP8，1M 上下文）
  - `qwen3-8b-fp8`（模型名 `qwen3-8b`，官方 FP8 小模型，约 18 GB 显存 / 10 GB 磁盘，可与 27B 或生图模型同机部署在 G4 96 GB 上）
- **内置图像与视频条目（`comfyui` 引擎，额外引擎盘 `8 GB`，共享固定 `/content/comfy-runtime`）**：
  - `qwen-image-2.1-uc`（模型名 `qwen-image-2.1`，`20 GB` 显存（实测可运行的最小卡：L4 22 GB）/ `66 GB` 模型盘，含引擎共 `74 GB` 磁盘，部署超时 `60` 分钟；支持文生图、多参考图编辑（最多 10 张）、原生 2K 及 SeedVR2 4K 放大；VM 上自动将 14.23 GB 无审查 BF16 GGUF 无损转换为 ComfyUI 原生拆开布局 safetensors，就绪前经入口节点 `QwenImageRouter` 跑全链冒烟测试；未设上传上限，沿用 ComfyUI 自身默认值）。
  - `minimax-h3`（模型名 `minimax-h3`，`int8_convrot` 精度，`80 GB` 显存 / `75 GB` 模型盘，11 份已验证权重共 `68.60 GiB`，部署超时 `90` 分钟；与 `qwen-image-2.1-uc` 共用运行时 `comfyui-cu130`，支持 T2V / I2V / 首尾帧 / 多参考音视频 / Fun ControlNet + Depth Anything 3 / 3D 潜空间 2× 放大保音轨；上传上限 `512 MB`；就绪前自动同步仓库内置 `colab_routers` 与 `h3_auto_api.json` 并运行真权重 `SaveVideo` MP4 冒烟测试）。
- **固定共享路径与复用优先边界**：
  - VM 侧使用固定共享缓存路径：vLLM 权重按 `repo@revision` 存于 `/content/models/vllm/`（如 1M 与 512K 共享同一份 31 GB 权重）；ComfyUI 运行时与权重固定存于 `/content/comfy-runtime/` 与 `/content/models/comfyui/`（已转换并校验通过的 safetensors 会同时跳过源 GGUF 下载与转换）；`./qwen.sh`、vLLM 与 ComfyUI 均优先复用已运行的健康进程，不重复拉起。
  - **边界说明**：上述复用在**同一台 Colab VM 生命周期内**生效；一旦机器被 `unassign()` 释放后再次申请新 VM，Colab 新机 `/content` 为空盘，仍需重新下载权重与建环境。
- **生图模型的显存与机型**：`qwen-image-2.1-uc` 的 `20 GB` 是实测能运行的最小卡：在 L4（22 GB）上已用真实权重跑通文生图 2720×1536、三张参考图编辑 2368×1760 与 4K 4096×4096（8 步，客户端与「生成」两条路径都无显存不足），但 L4 较慢：2K 图约 2.5 分钟、三张参考图编辑约 8 分钟、4K 约 2.5 分钟；G4 更快，是更好的选择。超过三张参考图尚未在 L4 上实测。
- **ComfyUI 同机混部显存提醒**：ComfyUI 采用动态显存分配（无硬上限开关），部署计划中的份额对它不是上限。与 vLLM 同机部署时，管理器先启 vLLM 并把 0.92 上限内的全部余量分给 vLLM，再启 ComfyUI：例如 G4（96 GB）上 `qwen-image-2.1-uc` 与 `qwen3-8b-fp8` 或任一 27B 同机，ComfyUI 份额 `0.2083`（20 GB），vLLM 份额 `0.7117`（约 68 GB），ComfyUI 实际只剩约 27 GB，与一张 L4 相近，速度也接近 L4。语言模型分到的显存不得少于它在目录中的显存，否则部署前检查会拒绝并写明差额：例如 A100（40 GB）上生图模型加 `qwen3-8b-fp8` 只能给语言模型 16.8 GB（需要 18 GB），G4 上 `qwen3.8-27b-uc-512k`、`qwen3-8b-fp8` 与生图模型三者同机同样会被拒绝。允许的同机组合（如上面 G4 的例子）尚未实测，高分辨率多图编辑或 4K 放大峰值下仍可能显存不足，追求速度与稳定建议为生图模型单独使用一台 G4。
- **高内存规格**：`models.json` 中 GPU 定义可带 `"high_mem": true`，管理器申请该 GPU 时会请求高内存规格（`colab new --high-mem`，即 `shape=hm`）；没有该规格资格的账号会被后端直接拒绝（400，申请失败信息会注明是以高内存规格申请），本项目的账号上 G4 即如此，因此目前没有 GPU 带此标记，全部按标准规格申请。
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
4. **端口被占用报错**：若 `8766`（管理页）或 `8000`（网关）已被其他程序占用（启动前先在本机回环地址上试连该端口，有应答即视为占用，不论属于哪个用户），启动时会直接退出（退出码 `1`）并打印占用者的 `pid` 与命令行；查不到监听进程时显示「未找到监听进程：其他用户的进程，或已绑定但未监听的套接字」，`lsof` 无法运行时显示原因。结束冲突进程后重试即可。
5. **升级管理器前请让部署完成**：管理器升级后，按旧版保存的部署计划可能引用已改名或已变更的内置节点。若升级时某台机器仍在部署，它在打包内置资源时会被判定为确定性失败并立即通过正常停止流程释放（显示「该部署由旧版本发起，内置节点已变更，请重新部署」；空闲释放设为 `0` 时不释放，只显示失败与原因）。升级前已部署好的机器照常运行，但在「生成」页显示「由旧版本部署，重新部署后可用」，重新部署即可。

---

## 7. 开发与验证

- **统一门禁**：`python3 scripts/gate.py`（静态检查 + 隔离的单元测试；门禁用的解释器与本机 `colab` 命令同一个，由 `scripts/colab_env.sh` 查找），`--pattern <文件>` 只跑一个测试文件。门禁在自己的临时 HOME 中运行，若单元测试留下真实安装痕迹（`~/.ssh/id_ed25519`、uv 工具目录或 `~/.local/bin` 下的文件）则判定失败。
- **Linux 容器门禁**：`python3 scripts/gate.py --linux` 用 `scripts/gate/linux.Dockerfile` 构建镜像并在容器中跑同一门禁（需本机 Docker）。
- **colab CLI 输出录制**：申请失败的分类，以及 SSH 会话被占用（HTTP 429）的识别，依据 `tests/fixtures/colab_new/` 中已安装 CLI 的真实输出。门禁静态检查 `colab_new_outputs` 每次用已安装的 CLI 重新录制并比对判断所依据的内容（退出码、类别、依据行）；CLI 升级后若不一致即失败，按提示运行 `"$(bash scripts/colab_env.sh python)" scripts/gate/colab_new_outputs.py`（与门禁同一解释器） 重新录制并核对分类。
- **零计算单元真实测试**：`python3 scripts/gate/comfy_cpu.py setup` 按 `models.json` 中的运行时在 `.pp/comfy-cpu/` 下检出钉死提交的 ComfyUI 并建好 CPU 环境（约 1 GB 下载，全部在项目被忽略的 `.pp/` 内），`tests/real/` 中的 CPU 测试用它跑真实 ComfyUI，重型模型节点以替身代替。
- **付费真实测试**（花费计算单元，门禁不运行）：`tests/real/` 下的 `test_real_image_gpu.py`（生图，`ALLOW_REAL_P2_GPU=1`，上限 13 单元）、`test_real_video_gpu.py`（视频，`ALLOW_REAL_VIDEO_GPU=1`，上限 20）、`test_real_combined_gpu.py`（两者同机，`ALLOW_REAL_COMBINED_GPU=1`，上限 100）与 `test_real_llm_gpu.py`（语言模型 `qwen3-8b-fp8`，`ALLOW_REAL_LLM_GPU=1`，上限 5，默认 L4；含管理器重启接管与离线空闲自我释放）。它们都经 `tests/real/paid.py`：预算上限与监视、账号已有分配时拒绝运行、任何退出都经管理器停止并证明账号已无分配。运行前须先通过零计算单元测试，其中 `tests.real.test_real_paid_steps_cpu` 在不花费计算单元的情况下完整执行每个付费测试部署后的全部代码（`after_deploy`）：实例为本机 CPU ComfyUI 加替身节点或按 vLLM 格式应答的替身，VM 的 SSH 命令由脚本应答，账号由替身应答，使付费测试的任何一行都不会第一次在计费机器上执行；完整命令见各模块文档。接管网页启动的机器同样有零计算单元测试 `tests.real.test_real_takeover_steps_cpu`：经页面接口检查、核算、接管，由管理器自己的流程完成初始化，转发后经局域网网关应答，再经管理器停止并证明账号已无分配。
- **页面截图检查**：`python3 scripts/gate/ui_shots.py`（macOS 使用已安装的 Chrome 应用）。

---

## 8. 注意事项与合规提示

- **计费与配额**：申请到 GPU 即开始按 Colab 计费规则消耗计算单元；每次申请由 colab CLI 在同一请求下自己重试数次（间隔约 10、20、40 秒，重发前先按同一 notebook ID 核对是否已分配，一次申请可持续数分钟）；仍没货（HTTP 503）、申请时网络出错（连接被重置或拒绝、域名解析失败、TLS 中断、超时），或 Colab 服务器暂时出错（HTTP 502、504）时，管理器每 3 分钟再申请一次，最多 2 小时，可随时在管理页取消，页面显示正在等待的原因；每次申请前（包括第一次）、以及申请以任何方式结束时（包括取消），都先查看账号下是否已有可接管的机器（网络出错时申请结果可能未送达），有就直接接管，不再申请；已取消的申请查到机器会随即释放；结束时查不了账号，该机器记录上会写明账号下可能有一台未受管理的机器（已取消的申请也一样）。2 小时到时失败原因写明没货、网络错误、服务器出错各几次。colab 报告凭据刷新失败时（启动时的“没有有效凭据”、运行中以刷新错误结束，都不说明是被拒绝还是连不上 Google），管理器先自己刷新一次凭据：Google 明确拒绝才标记账号需要重新授权，连不上 Google 或刷新正常按网络错误继续等待；Colab 拒绝申请请求的授权（HTTP 401、403）则立即标记账号需要重新授权并结束申请。只有 HTTP 412、400、授权被拒等其他原因才立即结束申请。同一账号上的多台机器可同时申请（等待互不阻塞），但查看账号与申请一次只进行一台；一台机器只接管这样的机器：本次申请开始时账号下还没有、本管理器的其他机器记录没有占用、GPU 型号与申请的相同；这样的机器有多台时（例如同账号同型号的两台机器的申请结果都未送达），按会话标识的固定顺序接管其中一台，其余留给另一台机器的申请，或出现在未受管理机器列表中。停止（用户停止或余额不足自动停止）一台正在等待查看账号、或正在做结束时最后一次查看的申请，需等同账号另一台机器正在进行的这一次申请结束，期间显示「释放中」，它并未占用机器；一次申请最长约 17 分钟（colab CLI 0.8.0 的默认值：最多 4 次分配请求和 4 次核对，每次请求最长 120 秒，另加 10、20、40 秒的退避），没货（503）时通常约 1–2 分钟。**残留风险**：申请期间若有人在同一账号上用别的方式开了同一型号 GPU 的会话，管理器会把它当作本次申请的机器接管（已取消的申请则会释放它）。
- **单 SSH 连接限制**：Colab 每台机器仅允许 1 条 SSH 连接，管理器通过单条 ControlMaster 复用全部操作；请勿同时另行运行 `colab ssh` 连接同一台托管机器（会触发 HTTP 429）。接管前的检查使用自己的连接，结束时一定关闭（必要时结束其进程）；同一台机器的检查与接管一次只进行一个。部署建立连接时若 colab CLI 报告该机器的 SSH 会话仍被占用（HTTP 429），管理器每 5 秒重试一次，最多 60 秒，之后按部署失败处理。
- **局域网访问管理页的风险**：开启后，同一网络（包括已连接、地址在私有网段的 VPN）里的任何设备都能部署机器（花费计算单元）、读取 API 密钥、增删账号，无需口令；只在只有自己设备的网络里开启。流量不加密；全隧道 VPN 下显示的地址可能是 VPN 的地址；路由器重新分配地址后地址会变；macOS 防火墙若开启需允许 Python 接受传入连接。局域网设备上的浏览器若打开某个网站，该网站在知道某张生成图片的确切地址（含任务的随机 ID）时可以显示（不能读取）它。
- **本机端口被后来的程序抢占**：管理页与网关都监听所有地址（管理页不论开关是否开启）。在 macOS 上，管理器启动之后才在本机回环地址上绑定同一端口的程序（包括其他用户的程序）会收到本机浏览器发往该端口的流量；只监听在本机某个局域网地址上的程序在启动前的检查中也看不到。任何本机程序本来就能通过无鉴权的本机接口操作管理器，此风险据此接受。
- **服务条款**：请遵守 Google Colab 服务条款与计算单元使用规范，勿滥用免费/付费配额。
