# Colab 生图方案（逻辑方案 v2 · 待代码映射与审查 · 待批准）

> 状态：v2.3 · **reviewer 复审 PASS（0 阻塞）**（2026-11-19）。v1 经分身攻击（第 13 节）；v2.1 / v2.2 吸收两份代码映射的待定项（第 14 节）；v2.3 处理 reviewer 首审（FAIL，7 阻塞，第 15 节）后复审通过。**等待用户批准**（第 12 节 4 题），批准即锁定。
> 澄清记录：`docs/image-clarify.md`。基础方案：`docs/console-plan.md`。**本方案 = 控制台方案 + 下文的增量**；冲突处以本方案为准，未提到的部分沿用控制台方案。
> 界面验收：控制台 `design/console-img-a.html`（去掉「放大到 4K」一栏；运行中可选另一模型并「切换」，见 6.1）；生图页面 `~/桌面/image-api/design/ui-backend-a.html`。

## 1. 目的
本机页面操作生图，后端可选「本机 ComfyUI」或「Colab G4 上自动部署的 ComfyUI」。Colab 机器由独立的 Colab 控制台管理：一次只跑一个部署，可以是语言模型（现有 Qwen3.8，API 127.0.0.1:8000/v1 不变），也可以是生图模型（无审查 Qwen-Image 2.1 完整精度，带 4K 放大）；两类之间在同一台机器上切换，不释放机器。

**场景（验收）**：
1. 控制台选 G4 和「Qwen-Image 2.1 无审查完整版」，空闲设 30 分钟，点启动，等到「运行中」。
2. 打开 image-api，顶栏切到「Colab」。一步里放 6 张参考图，写「取图 1 的服装、图 2 的质感……」，勾「放大到 4K」，生成。
3. 先得到 2K 图并进入历史，再得到它的 4K 放大版，也进入历史，两张图标明关系。
4. 在控制台把这台机器切换到「Qwen3.8 无审查版」：机器不释放，1–3 分钟后 8000 端口可用，image-api 显示「Colab · 在跑对话模型」。再切回生图，不用重新下载。
5. 30 分钟没人用，Colab 机器自己释放，控制台显示「会话已结束」和本次花费，image-api 显示「Colab · 未运行」。
6. 切回「本机」，本机 ComfyUI 照常用，行为与改动前一致。

## 2. 已定决策
| 项 | 决定 |
|---|---|
| 操作界面 | 复用 image-api，顶栏「本机 ｜ Colab」开关（`ui-backend-a.html`） |
| 机器安排 | 一台 G4，同一时间只跑语言模型或生图模型之一 |
| 启停 | 独立的 Colab 控制台，模型目录分两组（`console-img-a.html`） |
| 切换 | **同一台机器上切换**，两类模型都留在机器磁盘上 |
| 生图能力 | Qwen-Image 2.1 无审查完整版；**4K 放大模型总是带上**（不再是部署选项） |

## 3. 已查事实（方案依据）
1. **image-api 现状**
   - 上传走 `POST /upload/image`，取图走 `GET /view`（`logic/comfy/backend.py:126-136`），远程可用。只有清理是删本机文件（`logic/comfy/files.py:14-33`）。
   - 组合根只接一个本机后端（`factory.py:19-22`）。
   - `ImageGenService` 只有一个后端、一份 Limits、一个任务执行器、一份版本状态（`biz/service.py:50-60`）。升级阻断对所有步骤生效（`biz/jobs.py:172-173`，`biz/availability.py:90-91`）。
   - 上限 4 张 / 1920 是产品常量（`biz/routing.py:18-19`）；`BackendCapabilities` 没有边长（`logic/backend.py:34`）。
   - 蒙版贴回按「生成图尺寸」缩放原图（`biz/masking.py:24-33`，`biz/jobs.py:216-218`）；`$prev` 指上一步输出（`biz/planner.py:70,113`）。
   - web 层没有 Host / Origin 检查（`web/errors.py:35` 只有异常中间件）。
2. **UC 权重**（实取文件头）
   - `0xSojalSec/Qwen-Image-2.1-Uncensored-HF` 的 `qwen-image-2.1-UC-BF16.gguf`：14.23 GB，297 个 BF16 张量，MLP 为拆开布局（`img_mlp.gate_layer` + `img_mlp.proj`）。
   - 名字和形状与本机 UC int8（`Balkhaev/Qwen-Image-2.1-UC-RunPod`，sha256 前缀 `5bc5a6c007ef`）**完全一致**。
   - 官方 `Comfy-Org/Qwen-Image-2.1@aacf31a6` 的 bf16 是合并布局（`gate_up`，265 个张量）。ComfyUI 两种布局都能加载（`comfy/model_detection.py:986-1003`）。
   - 抽样块权重与官方不同（UC 谱系），未逐值比对。
3. **其他文件**（HF API 实查）
   - `Comfy-Org/Qwen-Image-2.1`：`qwen3vl_8b_bf16` 17.53 GB；PE i2i / t2i 只有 `int8_convrot`（9.47 GB）或 `w4a8`；VAE 0.68 GB。
   - `Comfy-Org/SeedVR2@df488797`：3B / 7B 多种精度。ComfyUI 仓库里的官方蓝图用 `seedvr2_3b_int8_convrot` 加分块 VAE。
4. **ComfyUI 0.42.0**（本机源码）
   - 有 `GET /api/jobs`，每项带 status、create / execution 时间（`server.py:913`，`comfy_execution/jobs.py:205-253`）。
   - 「got prompt」在校验前打印，「Prompt executed」不论成败都打印，不宜做计数。
   - `/system_stats.system.argv` 返回启动参数（`server.py:821`）。
   - torch 不是 cu130 时只停用 comfy_kitchen 的 cuda 后端，eager / triton 仍可跑 int8（`comfy/quant_ops.py:22-28`）。但如果驱动不支持条目里固定的 torch CUDA 版本，torch 根本拿不到 GPU——这一点在 Colab G4 上**没有证据**（兄弟项目 `~/桌面/h3_colab` 也按驱动的 CUDA 版本分支），由第 9 节真机步骤确定。
   - SeedVR2 预处理自己补齐尺寸、后处理再对齐回去（`comfy_extras/nodes_seedvr.py:126,168-185`）。
   - 来源检查挡不住 DNS 重绑定（`server.py:178-236`）。
5. **本机栈**：ComfyUI 0.42.0@`0b05cd8a`，Python 3.14.4，PyTorch 2.14.1+cu130。
6. **控制台方案机制**（单一部署、空闲自我释放、主连接转发、未受管理机器）都适用于生图部署（`docs/console-plan.md` 第 4 节）。

## 4. 与现状的差异
| 部分 | 现状 | 改成 |
|---|---|---|
| 控制台（未建） | 只部署语言模型；停止 = 释放 | 目录分两类；**运行中可在同一台机器上切换到另一类** |
| `serve.py`（VM） | 只装、只监控 vLLM | 公共骨架（心跳、看门狗、自我释放、重启 / 切换请求）+ 两个引擎（vLLM、ComfyUI） |
| `models.json`（未建） | 只有语言模型 | 加 `kind`。生图条目写明：ComfyUI 版本、Python 与 torch 版本、文件（仓库 / 提交 / 路径 / sha256 / 大小）、转换产物的 sha256、冒烟图、显存与磁盘需求 |
| 本机端口 | 8000 | 加 8288（Colab ComfyUI，常量在 `serve.py`）；本机 ComfyUI 仍是 8188 |
| image-api 后端 | 一个本机后端，所有状态单例 | 每个后端各一套 {后端, 上限, 可用性, 任务执行器}；请求带 `backend` |
| image-api 模型 | `qwen-image-2.1`、`flux3-image-klein` | 加 `qwen-image-2.1-full`（只在 Colab）；每个后端声明自己提供哪些模型 |
| image-api 上限 | 全局 4 张 / 1920 | 按后端：本机 4 / 1920；Colab 10 / 2048 |
| image-api 清理 | 删本机文件 | 本机不变；Colab 不删（机器释放即清空） |
| 4K | 无 | 一步完成后的**独立放大阶段**（Colab），产物是第二张图 |
| image-api 安全 | 无 Host 检查 | 加 Host / Origin 检查（同控制台规则） |

## 5. 流程图差异（★ = 新增或改动）
现状：
```
image-api 页面 → 服务（规划 → 任务）→ ComfyBackend → 本机 ComfyUI 8188
qwen.sh → colab new / exec serve.py(vLLM) / ssh -L 8000
```
目标：
```
image-api 页面 ★顶栏开关
 → 服务 ★按请求选后端套件
     ├─ 本机套件：ComfyBackend[local_files] → 本机 ComfyUI 8188（升级阻断只在这套）
     └─ ★Colab 套件：ComfyBackend[remote] → 本机 8288 ═SSH═▶ VM ComfyUI 8288
            ↑ ★Colab 适配器：读控制台摘要（online / off / starting / llm / problem）
              + 核对 8288 上 ComfyUI 的部署 id
 → 任务：生成步骤 →（蒙版贴回）→ 存 2K 图 → ★放大阶段（同一后端）→ 存 4K 图（标明来自哪张）

Colab 控制台 ★目录两类
 → 状态机（★running 时可「切换」到另一条目，不释放）
 → colab exec ★serve.py
 → 主连接转发 ★按类型 8000 / 8288（★控制台重启时复用已有主连接）

VM：serve.py 公共骨架（心跳、看门狗、★按引擎判空闲 / 卡住、自我释放、★确定性失败立即释放）
    ★引擎 = vLLM | ComfyUI（★切换请求：停当前引擎 → 起另一个）
```

## 6. 逻辑方案
### 6.1 控制台增量（对 `console-plan.md` 的修改）
- **模型目录（改 4.3）**：每个条目加 `kind: "llm" | "image"`。端口不进目录，按类型固定在 `serve.py`（`llm` 8000，`image` 8288）。`image` 条目包含：
  - `comfyui {repo, ref}`：初值 = 本机版本 v0.42.0。
  - `python`、`torch {version, index}`：固定，初值 = 本机栈。
  - `files[]`：`role, repo, revision, path, sha256, bytes, target`。
  - `convert[]`：`{source, target, sha256, bytes}`，即 GGUF BF16 → safetensors 的产物哈希。开发时在本机离线转换一次得出，VM 上转换后只核这个哈希。
  - `smoke`：冒烟图。每个组件在 GPU 上真跑一次最小前向：PE 生成少量 token、DiT 小图少步数、SeedVR2 一次。部署侧只此一份，不复制 image-api 的产品图。
  - `vram_gib`、`disk_gib`：初值估算，GPU 实测后回填。
  - 4K 放大模型（SeedVR2，按官方蓝图）是条目的固定组成部分，**不是选项**。
- **选择**：`selection` 只有 `model`（类型由条目决定），`context` 只对 `llm`；去掉 `upscale`。
- **状态机（改 4.4）：新增「切换」**
  - 触发条件：`running`（或 `service_stopped`）时，选中另一个条目并点「切换」，且该条目适配当前显卡。
  - 流程：控制台检查目标条目适配 → 经主连接写 `/content/qwen-switch.json`（目标条目快照与新的 `deployment_id`）→ phase 进入 `deploying`（显示「切换中」）。
  - VM 上 `serve.py` 消费该文件：停掉当前引擎的整个进程组 → 准备目标引擎（磁盘上已有的文件跳过下载；磁盘不够时先删非当前条目的文件，并记日志）→ 启动 → 就绪。
  - 控制台把转发从旧端口换到新端口（`-O cancel` 后 `-O forward`）。
  - 空闲计时在切换时重置。
  - 账号和显卡在非 idle 时仍锁定。
  - 生图引擎有任务在跑（`/api/jobs` 有 running 或 pending）时，「切换」和「停止」都要先确认，并写明「正在生成的图会失败」。
- **失败分类（改 4.4）**：
  - 确定性失败（哈希、转换产物哈希、条目结构、冒烟图失败）：重启也不会好 → 空闲分钟 N>0 时**立即自我释放**，记日志、通知。
  - 暂时性失败：沿用原方案的「未在服务 ≥ N」规则。
  - N=0 时都不自动释放（同原方案）。
- **忙与空闲（生图引擎）**：读 `GET /api/jobs`。
  - 活动 = 有新任务创建或完成。
  - 同一任务运行超过条目里的 `max_run_minutes`（初值 60）→ 记为「未在服务」，进入释放倒计时，防止卡住的任务让机器一直计费。
  - 「本次已出图」= 完成的任务数，不计控制台自己的冒烟和测试任务。
- **部署进度**：下载进度 = 已落盘字节 / 条目总字节；状态文件里给出 `step`、`progress`。
- **部署身份**：VM 上 ComfyUI 以 `--user-directory /content/comfy-user-<deployment_id>` 启动，供 image-api 核对（6.3）。
- **磁盘**：部署和切换前按 `disk_gib` 检查余量；不够且无可删文件时，按确定性失败处理。
- **转发与重启（改 4.4「运行」）**：
  - 控制台重启时，`ssh -O check` 通过就直接接管旧主连接，不关掉重开，免得打断进行中的生成。
  - 端口占用检查按类型端口做。
- **测试**：`image` 条目的「一键测试」就是跑一遍冒烟图，显示「出图正常 · 尺寸 · 用时」；产物经主连接删除。
- **日志**：`LogSource` 加 `comfyui`，日志文件 `/content/comfyui.log`。
- **对外摘要接口（新增）**：`GET /api/deployment/summary` → `{state, message, progress, gpu, deployment_id, user_directory, console_url}`。`user_directory` 是 VM 上 ComfyUI 的 `--user-directory` 值，由 `serve.py` 常量生成，image-api 逐字比对，不自己拼路径。
  - `state` 取值：`online | off | starting | llm | problem`。
  - **状态映射的唯一权威在控制台**：allocating / deploying / 切换 → starting；running + image → online；running + llm → llm；idle / ended / releasing → off；failed → problem；只有影响 8288 数据通路的告警（转发重连中、服务停止、任务丢失、端口占用、VM 连不上）→ problem 并附原因；`api_error`、`reauth_required` 等与通路无关的告警不改变 state（生图照常可用，机器照常计费），只在控制台显示。message 取值见第 14 节第 10 行。
  - Host 检查同原方案。
- **界面**：按 `console-img-a.html`，改两处：
  1. 去掉「放大到 4K」一栏。
  2. 运行中时模型清单可选；选中另一个模型时，「停止并释放」旁出现「切换到此模型」，并附说明「不释放机器，约 1–3 分钟」。
- **闸门**：禁止端口加 8288 与 18288。

### 6.2 `serve.py`：公共骨架 + 两个引擎
- **公共骨架**保持原方案：看门狗、心跳、`qwen-status.json`、空闲分钟、`decide()`、`runtime.unassign()`、重启请求、日志。新增：
  - 切换请求；
  - 确定性失败标记；
  - 进度字段；
  - 记录实际使用的计算后端（comfy_kitchen 的 cuda / triton / eager）。
- **引擎接口**：`prepare(entry, progress)`、`start()`、`healthy()`、`smoke()`、`measure() → {busy, activity, stuck, view}`、`stop()`（杀整个进程组）。
- **vLLM 引擎**：原方案逻辑原样搬入，行为不变。
- **ComfyUI 引擎**：
  1. 建 uv venv，按条目装固定的 Python、torch 和 ComfyUI@ref 的依赖（不让依赖文件改 torch）；`gguf`、`huggingface_hub` 也装进这个 venv，不装进与 vLLM 共用的系统 Python。装完立即核对 `torch.cuda.is_available()` 且设备数 ≥ 1，不满足 = **确定性失败**，写明驱动支持的 CUDA 版本和 torch 的 CUDA 版本。GPU 可用但 comfy_kitchen 走慢路径时只告警。
  2. 下载文件并核 sha256。
  3. 转换 GGUF：只换容器，维度反转，数值不变。核对产物哈希。
  4. 启动 `main.py --listen 127.0.0.1 --port 8288 --user-directory /content/comfy-user-<id>`，`--input-directory` / `--output-directory` 指向按部署 id 的目录（切走即删，避免同机长时间运行时 4K 图越积越多），日志写 `/content/comfyui.log`。
  5. 健康 = `/system_stats` 返回 200。
  6. 就绪 = 健康，且冒烟图通过。
  7. `measure` 读 `/api/jobs`，计数规则见 6.1。
  8. Colab 上的临时文件不清理（v1 的定期清理已删掉），机器释放即清空。
- **常量只在 `serve.py` 定义**（端口、VM 路径、环境变量名、引擎名、切换文件名），控制台 import。部署类型只来自条目快照，不另设环境变量。

### 6.3 image-api：每个后端一套
- **后端套件**：组合根为每个后端各建一套 `{backend, Limits, Availability, JobRunner}`。
  - 升级阻断与版本状态只挂在本机套件上。
  - 两个套件的任务可以同时跑，各自内部串行。
- **能力（`BackendCapabilities`）**：加 `max_edge`、`presets`、`upscale_edge`（None = 不能放大）、`models`（这个后端提供哪些 ModelId）。
  - 本机：4 / 1920 / None / {qwen-image-2.1, flux3-image-klein}。
  - Colab：10 / 2048 / 4096 / {qwen-image-2.1-full}。
  - 产品常量改为「最大值」10 / 2048。`MAX_EDGE` 从 1920 改到 2048。image-api 决策要补修订（ppwiki 接上后写入）：#6 的「每边 256–1920」改为「按后端」；#7 的「升级中断拒绝生图」只适用于本机套件。
- **模型**：新增 `ModelId.QWEN_IMAGE_2_1_FULL`，profile 用 UC bf16 DiT、qwen3vl bf16 编码器，PE 和 VAE 与本机相同。规划器对「所选后端不提供这个模型」直接拒绝（新拒绝码）。
- **清理策略**：`ComfyConfig.cleanup = "local_files" | "remote"`。`remote` 不碰本机文件系统，成功后也不报 `CleanupFailed`。
- **托管后端适配器**（核心 logic 层，通用命名，例如 `ManagedBackend` 加 `ManagerClient`；「Colab」字样只出现在 app 层和页面，并加扫描守卫）：
  - 读控制台摘要，转成通用的不可用原因：新增通用码 `backend_not_ready`，message 原样用控制台给的。状态里加通用字段 `manage{url, state, message, progress, gpu, hint, raw}`（第 14 节第 13 行），页面据此着色和显示。
  - 在线还要求 8288 上 ComfyUI 的 `/system_stats` 里 `argv` 含有摘要给的 `user_directory`（逐字比对）；不一致时显示「8288 上不是这次部署的 ComfyUI」。远端状态读取有总时限。
  - 连接被拒 → 「Colab 控制台没开」；能连上但格式不对 → 显示原文错误，不猜。
- **请求与状态**：
  - `GenerateRequest.backend` 默认 `local`，旧客户端不变。
  - `StatusResponse.backends[]` 含每个后端的状态、上限、版本、`manage`；原有顶层字段保留，取第一个后端（本机），现有客户端和测试不变。
  - 历史项记录 `backend` 与 `model`。
- **版本**：本机由版本管理负责（现状）。Colab 只显示远端版本；与本机版本不同时显示「版本不同」提示。缺节点时由现有可用性检查报 `missing_node`。
- **安全**：web 层加 Host 检查（`127.0.0.1` / `localhost`:端口，否则 403），修改类请求有 Origin 时必须匹配。
- **界面**：按 `ui-backend-a.html`。

### 6.4 4K 放大（独立阶段）
- 步骤加 `upscale: "4k" | null`。规划器：所选后端的 `upscale_edge` 为 None 时，请求 4K → 拒绝 `upscale_unsupported`，不悄悄忽略。规划结果显示「2K 尺寸 → 4K 尺寸」，长边 4096、等比，不做额外取整（SeedVR2 自己补齐和对齐）。
- 执行顺序：
  1. 生成完成；有蒙版时先贴回原图。
  2. 2K 图存进历史。
  3. 调用后端的放大操作 `upscale(png, long_edge)`，图为 LoadImage → SeedVR2 链（官方蓝图）→ Save。
  4. 4K 图存为第二张，带 `upscaled_from`。
- `$prev` 始终指未放大的 2K 图。
- 放大失败只记在放大阶段（步骤下的 `upscale` 子记录：状态、进度、图、原文错误），2K 图保留，步骤显示「已生成，放大失败」，**任务继续**，后面的步骤照跑。
- 进度分「生成」「放大」两段，各自 0–1。
- 放大模型缺文件时，由现有可用性检查报 `missing_file`。

### 6.5 两个项目之间的契约（各有唯一权威）
| 契约 | 权威 | 另一边 / 检测 |
|---|---|---|
| Colab ComfyUI 端口 8288 | `serve.py` 常量 | image-api 的默认配置（可用环境变量改）；用部署 id 核对身份 |
| 控制台端口 8766（见第 14 节）、摘要接口格式 | 控制台 `console/contract.py` | image-api 适配器只读这些字段；格式不对就显示原文错误 |
| 状态映射（online / off / starting / llm / problem） | 控制台 | image-api 只显示，不解释；例外是只有 image-api 能看到的情况：身份不符、控制台在线但 8288 连不上，由适配器合成 problem（第 14 节第 14 行）；任一后端回的内容读不懂，由各后端套件的可用性读取统一隔离成该后端的 problem（第 15 节 B5） |
| Colab 上的文件名 | 控制台 `models.json` 生图条目的 `target` | image-api `qwen-image-2.1-full` profile 写同样的名字；不一致 → `missing_file`（点名缺哪个文件） |
| Colab 的 ComfyUI 版本 | `models.json` 的 `comfyui.ref` | image-api 显示与本机版本是否相同；缺节点 → `missing_node` |

## 7. 代码映射
见 `docs/image-plan-map-console.md`（控制台与 `serve.py`）和 `docs/image-plan-map-imageapi.md`（image-api）。两份按本 v2 编写，契约名称在两份之间对齐。

## 8. 测试与验收
- **单元测试**：沿用 `console-plan.md` 5.4（单元测试、隔离闸门、真机），增加以下几组：
  - serve：引擎选择；切换（停进程组、复用已下载文件、磁盘不够时删非当前条目）；sha256 与转换产物哈希核对；冒烟图失败 = 确定性失败、立即释放；`/api/jobs` 活动、卡住判定、出图计数。
  - catalog：`kind`、生图条目字段、适配。
  - deploy / monitor：切换状态机（运行中切换、有任务时要确认、切换中再停止）、确定性失败、复用旧主连接、按类型端口、摘要映射。
  - image-api：
    - 两个后端套件并存、互不阻断（本机升级中断时 Colab 照常）；
    - 按后端的上限与模型、请求选后端、旧请求不变；
    - `remote` 清理不碰文件系统；
    - 适配器的五种状态，以及部署 id 不一致、格式错误；
    - 4K 独立阶段：`$prev` 指 2K 图、放大失败保留 2K 图、蒙版 + 4K；
    - Host / Origin 检查。
- **image-api 无权重校验（映射增补，已接受）**：放大图交给 ComfyUI 做服务器端校验；`check_upscale` 可用性检查；单个后端读不懂时状态隔离的真链路。
- **跨仓库一次真读**：控制台 R2 真机起来后，在 image-api 仓库手跑一次 `live_console`（ManagerClient 读真摘要），输出贴进报告，不进闸门。
- **image-api CPU 真后端测试**：本机另起 `--cpu --port 18288` 的 ComfyUI（独立 root）充当远端，验证上传、取图、不清理、队列、身份核对。用不依赖权重的小图，不跑 Qwen。
- **真机 GPU（按顺序）**：
  1. 部署生图条目，确认冒烟图通过，记录计算后端、显存峰值和各步耗时，回填 `vram_gib` / `disk_gib`。
  2. image-api 切到 Colab：10 张参考图编辑、2K 文生图、蒙版、4K 放大各一次。
  3. 同机切到语言模型 → 8000 可用 → 再切回生图（不重新下载），记录切换耗时与磁盘占用。
  4. 空闲 N=1 自我释放 → image-api 显示「Colab · 未运行」。
- **验收**：
  - 第 1 节场景走通；
  - 两个模板逐项对照（含 6.1 的两处改动）；
  - 本机后端行为不变，image-api 现有测试全绿；唯一有意的改变见第 15 节 B5（本机 ComfyUI 回读不懂的内容时，`/api/status` 不再 500，改为本机条目显示「出问题」），受影响的两个测试按此改。

## 9. 执行顺序
1. **控制台线**：按控制台方案原顺序 S0 → S15，每层同时做本方案的增量；F1–F3 按 `console-img-a.html` 和 6.1 的界面改动。
2. **image-api 线**（与控制台线并行，契约见 6.5），依次：
   1. 能力 / 模型 / 清理策略
   2. 后端套件与组合根
   3. Colab 适配器
   4. 请求、状态与历史
   5. 4K 独立阶段
   6. Host 检查
   7. 页面
   8. CPU 真后端测试
3. **本机离线转换一次 UC GGUF**（下载 14.23 GB），得出产物 sha256，写进 `models.json`。下载件、转换产物（合计约 28.5 GB）和临时 venv 都放在 `.pp/tmp/` 下（已被 git 忽略），完成后删除。
4. **真机**：adopt → cpu → gpu（语言模型）→ gpu（生图 + 切换 + image-api）。在 gpu（语言模型）这一步顺手记下 `nvidia-smi` 的驱动版本和支持的 CUDA 版本（不另花钱），据此在 gpu（生图）之前定生图条目的 torch 索引（cu130 或更低）。
5. **收尾**：控制台自身启停在真机上验证通过后，做 S17（替换 `qwen.sh`）和 S18（两个项目的 README，写明「空闲设为关闭时，失败后也不自动释放」，以及 Colab 条款提醒）。

## 10. 收益与成本（预计）
- **收益**：本机 16 GB 做不了的事：10 张参考图、完整精度、2K + 4K；对话和生图共用一台机器，切换不用重新排队；机器在 Colab 上自我释放，关电脑也不会一直扣费。
- **开发量**：控制台方案原估 1.5–2 千行加一个页面；本方案增量约 +1500 行 Python、约 900 行测试（59 个单元测试）、约 220 行页面（控制台映射 v2.3 估算：引擎化、生图条目、切换、摘要）；image-api 非测试代码约 +1.3–1.4 千行（代码映射估算：后端套件、适配器、4K 阶段、Host 检查、页面），单测约 +75 个。
- **每次生图部署的下载量**：约 55 GB（基础约 51.4 GB，加 SeedVR2 3B int8 与其 VAE 约 3.96 GB），另有约 14.2 GB 的转换写盘。按实测 31 GB 约 1.5 分钟估算，下载约 3 分钟。
- **真机花费**：CPU 套件 <0.5 单元；GPU 语言模型 3–5 单元；GPU 生图 + 切换约 1.5 小时 ≈ 15 单元。合计约 20 单元。

## 11. 残留风险
- **磁盘**：Colab G4 的磁盘能否同时放下两套模型（约 31 + 55 + 14 GB）未知；放不下时切换会先删另一套，切回就得重新下载。GPU 实测确认。
- **驱动与 torch**：Colab G4 驱动支持的 CUDA 版本未知。由 gpu（语言模型）步骤记下后定 torch 索引；装栈后 GPU 不可用即确定性失败（不会走到 CPU 白跑）。GPU 可用但 int8 PE 走慢路径（eager）时，状态和控制台运行页会显示实际计算后端。
- **切换失败会释放整台机器**：切换到某个条目时如果出现确定性失败（例如哈希不符），按规则 30 秒后整台机器释放，原来能用的模型也一起没了；控制台和 README 写明。空闲设为关闭（N=0）时不释放，失败卡按此区分文案。
- **UC 身份**：UC BF16 与本机 UC int8 结构完全一致，但没有逐值比对；GGUF 来自社区仓库，固定提交并核 sha256。
- **提示词改写**：官方 PE 可能把露骨描述改写得更温和（本机现状相同）。
- **端口暴露**：见第 12 节第 3、4 题（交用户决定）。
- **Colab 条款**：禁止生成 deepfake（用真人照片做以假乱真的图），违规可能封号。Qwen-Image 2.1 是 Qwen Research License，商用要看条款。
- **SeedVR2**：4K 单图的显存和耗时未知，GPU 实测后定默认（官方蓝图 3B int8，备选 7B）。
- 控制台方案第 10 节的残留风险全部仍在。

## 12. 待用户决定（批准时）
1. 批准方案（含 6.1 对控制台模板的改动：去掉「放大到 4K」、运行中可切换）？
2. 同意真机测试花费（约 20 单元）？
3. image-api 加 Host / Origin 检查：防止恶意网页借 8190 在 Colab 上花钱、读图；代价是用 `--host 0.0.0.0` 或主机名从别的设备访问 image-api 会被拒（403）。推荐：加。
4. Colab 生图端口 8288 的 DNS 重绑定暴露（恶意网页可在 Colab 上排队生成、读取参考图和产物；与本机 ComfyUI 8188 现状同级）：接受，或改用 Unix 套接字转发（image-api 走套接字，原生界面按需另开 TCP 转发，image-api 客户端多改一层）。推荐：接受（与现状同级、改动小），需要时再升级。

## 13. v1 攻击发现的处理
| # | 发现 | 处理 |
|---|---|---|
| 1 | 与官方头比对必失败（布局不同） | 删掉运行时比对；改为本机离线转换一次、记录产物哈希；确定性失败立即释放（6.1、6.2） |
| 2 | 4K 放在生成图里，与贴回和 `$prev` 冲突 | 改为独立放大阶段（6.4） |
| 3 | 任务卡住时机器一直计费 | 用 `/api/jobs` 判活动 + `max_run_minutes` 卡住判定（6.1） |
| 4 | 切换 = 释放后重新申请 | 用户选同机切换（6.1） |
| 5 | 五态不全、映射放错了一边、8288 身份没核实 | 映射归控制台；通用码 `backend_not_ready`；用部署 id 核对身份（6.1、6.3） |
| 6 | cu130 硬失败是推断；风险最大的部件不验证 | 删掉驱动硬失败；就绪必须通过冒烟图（6.1、6.2） |
| 7 | 能否放大有两个来源 | 用户选总是带上；能力是静态的，缺文件走可用性检查（6.3、6.4） |
| 8 | 服务内状态是单例 | 每个后端一套；升级阻断只在本机套件（6.3） |
| 9 | 同一模型 id 在两个后端是不同权重 | 新增 `qwen-image-2.1-full`；后端声明提供哪些模型；历史记录模型和后端（6.3） |
| 10 | 契约重复、无检测 | 端口常量化；契约表补齐；版本不同时提示（6.5） |
| 11 | 用日志行计数 | 改用 `/api/jobs`（6.1） |
| 12 | VM 定期清理多余 | 删掉；改为部署前检查磁盘（6.1、6.2） |
| 13 | 没有 Host 检查；DNS 重绑定 | image-api 加 Host / Origin 检查；8288 列入残留风险并给出备选（6.3、11） |
| 14 | 控制台重启会打断生成 | 复用旧主连接（6.1） |
| 15 | 测试端口冲突，假后端跑不了生成 | 假后端改用 18288；闸门禁 8288 / 18288；CPU 测试用不依赖权重的小图（8） |
| 16 | 栈、尺寸、成本数字不准 | 固定 Python 和 torch 版本；删掉额外取整；4K 用官方蓝图；修正下载量；写明进度来源（6.1、6.4、10） |

## 14. 代码映射提出的待定项（v2.2 已定）
以下覆盖前文与 `console-plan.md` 中的冲突处。

| # | 来源 | 决定 |
|---|---|---|
| 1 | 控制台映射 11-10 | 控制台默认端口改为 **8766**（本机 127.0.0.1:8765 已被别的程序监听）。覆盖 `console-plan.md` 中所有 8765；端口只在控制台 `Config` 定义，摘要的 `console_url` 由它生成；被占用时启动明确报错；单实例判断认自己的 pid，不只看端口。image-api 默认管理地址同改 8766（可用环境变量改） |
| 2 | 控制台映射 11-8 | `comfyui.ref` 钉完整提交 `0b05cd8a3683cbf0c291b1472bb8b64da41de9ae`（本机实际代码；标签 v0.42.0 是另一个提交），装完核对 `rev-parse HEAD` |
| 3 | 控制台映射 11-9 | 摘要映射补全：`failed` → `problem`（带失败原因）；`releasing` → `off`（message「正在释放」） |
| 4 | 控制台映射 11-1 | 「卡住」= 某个运行中任务从**首次被观察到**起超过 `max_run_minutes`（`/api/jobs` 没有开始执行时间；误差 ≤ 一个测量周期） |
| 5 | 控制台映射 11-2 | 冒烟 / 测试图的保存前缀固定为 `consolesmoke_`，出图计数据此排除 |
| 6 | 控制台映射 11-4、11-7 | 切换文件对 llm 目标带 `context`；首次部署经环境变量传 `QWEN_DEPLOYMENT_ID`；llm 条目也必填 `disk_gib` |
| 7 | 控制台映射 11-5 | 确定性失败后先写 `release_reason` / `error` 到状态文件，等 30 秒让控制台读到原因，再自我释放 |
| 8 | 控制台映射 11-6 | 每个条目一个目录 `/content/store/<条目 id>/`，ComfyUI 用 `--models-directory` 指向它；「删非当前条目的文件」按目录删 |
| 9 | 控制台映射 11-3 | 转换按映射 5.5 的逐字节布局（保持拆开布局）；产物 sha256 只能离线得到，所以在执行第 9 节第 3 步之前，`models.json` 过不了目录校验（显示目录错误、禁止启动，这是设计内的行为） |
| 10 | 控制台映射 11-15；v2.3 按审查 B2 修订 | 摘要的 `message` **每种状态都是非空的短状态句**，按模板给：online「在线」；idle / ended / releasing「未运行」（releasing 可写「正在释放」）；llm「在跑对话模型」；starting「部署中 · <步骤>」或「切换中 · <步骤>」；problem 用告警原文。`online` 时 `deployment_id`、`user_directory` 必非空 |
| 11 | image-api 映射 §8 / §9 | 已在 v2.1 写入 6.1、6.3、6.4、10 |
| 12 | 控制台模板补画时的提问 | 切换目标 = 「条目 + 上下文」（上下文只对 llm）。运行中，模型清单和上下文都可选（上下文仅当所选条目是 llm 时可选）；与当前不同就可以「切换」，包括只改上下文（同一台机器重启 vLLM，不释放）。llm 目标的切换步骤为：停止当前服务 → 准备模型 → 启动 vLLM；就绪判定同原方案，不加冒烟图 |
| 13 | image-api 模板补画时的提问 | 页面状态的 `manage` 视图为 `{url, state, message, progress, gpu, hint, raw}`。`gpu` 来自摘要；`hint`（怎么办）和 `raw`（原文错误）由 image-api 适配器给出，例如控制台连不上时 hint =「运行 ./qwen.sh 打开控制台」，不显示打不开的链接 |
| 14 | 同上 | 组合判定在 image-api 适配器内完成：摘要 online 但身份不符 → `problem`「8288 上不是这次部署的 ComfyUI」（raw = 实际启动参数）；摘要 online 但 8288 连不上 → `problem`「控制台显示运行中，但 8288 连不上（转发可能断了）」，不用本机的「ComfyUI 没开」说法 |
| 15 | 同上 | 「只重试放大」不在本期范围：放大失败后保留 2K 图，用户可重跑该步。「对任意一张图放大到 4K」列为可选的后续功能 |

## 15. reviewer 审查（v2.2，FAIL）的处理
| # | 发现 | 处理 | 落实 |
|---|---|---|---|
| B1 | image-api 映射没跟上 v2.1 / v2.2（端口 8765、拼身份路径、缺 `gpu` / `user_directory`、`manage` 字段不全、8288 连不上的说法、历史页没做） | 按 v2.3 与第 14 节第 12–15 行重写；`hint` 文案由 app 层配置传入，核心包不写 | image-api 映射 |
| B2 | 摘要 `message` 空串与模板 / 场景冲突 | 第 14 节第 10 行改为每种状态非空短句 | 方案 + 控制台映射 4.2 |
| B3 | 步骤枚举画不出模板的子步骤 | 契约步骤扩为 `stop / install / download / convert / start / smoke`（权威在 `serve.py` 常量，按类型给出序列）；「跳过下载」用标志表示 | 控制台映射（含夹具与 F1） |
| B4 | 切换恢复竞态 | VM 先写新 `deployment_id`（phase=`stop`）再删切换文件；忽略 `deployment_id` 等于当前目标的切换文件 | 控制台映射 + 测试 |
| B5 | 远端回读不懂的内容 → `/api/status` 500，连带本机 | 状态汇总**按后端套件隔离**（本机与 Colab 同一机制）：取某个套件状态时读不懂 → 该套件自己的 problem（「<地址> 回的内容读不懂」，raw = 原文），`/api/status` 不因单个后端 500，另一个后端照常显示；这是对本机现有语义（读不懂 → 500）的有意修改。适配器只保留自己的组合状态（身份不符、控制台在线但端口不通） | image-api 映射 + 测试 |
| B6 | cu130 能否用 GPU 无证据，失败类别分错 | gpu（语言模型）步骤记下驱动 CUDA 版本后定 torch 索引；装栈后核对 GPU 可用，否则确定性失败（3.4、6.2、9、11） | 方案 + 控制台映射 5.4 |
| B7 | 控制台映射没跟上 v2.2 | 闸门端口取自 `Config.console_port`（8766）；第 14 节各行落到 S15 / S17 与测试（端口被占报错、单实例认 pid、只改上下文也能切换、语言模型切换不跑冒烟）；删「待定」 | 控制台映射 |
| 非阻塞 1 | 数字不一致 | 第 10 节已改 | 方案 |
| 非阻塞 2 | 文字整理 | 第 14 节行序、头部、6.5 已改 | 方案 |
| 非阻塞 3 | 与通路无关的告警挡住生图 | 只有影响 8288 通路的告警进 problem（6.1） | 方案 + 控制台映射 |
| 非阻塞 4 | 输入输出在 Colab 越积越多 | `--input-directory` / `--output-directory` 按部署 id 的目录，切走即删（6.2） | 方案 + 控制台映射 |
| 非阻塞 5 | `gguf`、`huggingface_hub` 装进系统 Python | 装进 ComfyUI 的 venv（6.2） | 方案 + 控制台映射 |
| 非阻塞 6 | `serve.py` 单文件理由不准 | 保留单文件，理由写准（`colab exec -f` 也接受 .ipynb 多单元，但单文件更便于测试与 import 常量） | 控制台映射 |
| 非阻塞 7 | 安全取舍应由用户定 | 移入第 12 节第 3、4 题 | 方案 |
| 非阻塞 8 | `/api/status` 保留顶层字段的理由 | 理由改为「外部 HTTP 调用方不变」（image-api 是对外 HTTP 接口） | image-api 映射 |
| 非阻塞 9 | 跨仓库契约只有手写样例；单测无网络隔离 | R2 时让 image-api 的 ManagerClient 读一次真控制台摘要；image-api 单测注入假地址，并加守卫禁止单测连 8766 / 8288 | 两份映射 |
| 非阻塞 10 | 切换失败释放整机；失败卡写死「已自动释放」 | 写进第 11 节和 README；F1 按空闲分钟数区分文案 | 方案 + 控制台映射 F1 |
| 非阻塞 11 | 计算后端显示与模板不齐 | 控制台运行页加一行「计算后端」（模板未画，小幅增补） | 控制台映射 F1 |
| 非阻塞 12 | 离线转换临时文件位置 | `.pp/tmp/` 下，完成后删（第 9 节） | 方案 |

## 16. 执行时顺手改（复审非阻塞，不再复审）
1. 控制台映射 4.2 的步骤文案按模板：「安装 ComfyUI」「转换权重格式」「试运行（每个模型跑一次）」；下载量显示与方案一致（约 55 GB，单位统一）。这张表同时供摘要使用，只改一处。
2. image-api 映射 §8 #1（「控制台映射仍写 message 空串」）已过时，删除。
3. `serve.py` 的状态文件只有一个写函数、读同一份加锁的状态（主线程的切换 / 确定性失败写入与看门狗的周期写入都经过它），防止看门狗用旧 id 覆盖新 id；`test_serve` 的切换竞态用例同时触发一次看门狗写入。
4. 本机出问题的条目复用 `manage`（`url` 为空），模板没画，F1 / F2 按映射的小增补验收。
