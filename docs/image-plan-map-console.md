# 生图方案 v2.3 · 控制台与 serve.py 的代码映射（待审）

> 范围：`docs/image-plan.md` v2.3 中属于控制台与 `serve.py` 的部分（6.1、6.2、6.5、8、9、11、14、15）；image-api 见 `docs/image-plan-map-imageapi.md`。
> 基础：`docs/console-plan.md` 第 5 节的 S0–S18 映射。S0–S18 **都还没建**（`console/` 不存在），本文只写**增量**；`serve.py` 现有 128 行，会被基础方案的 S2 重写。`console-plan.md` 里所有 8765 按 v2.2（第 14 节第 1 行）改为 `Config.console_port`（8766）。
> 已按 v2.3 修订（审查 FAIL：B2、B3、B4、B6、B7，非阻塞 3、4、5、6、9、10、11、12），清单见末尾「v2.3 修订记录」；与 image-api 映射的对齐处见 4.4。
> ppwiki 不可用（没有接入工具），按代码、文档、git 历史映射。
> 路径简写：`CU` = `~/ComfyUI`（提交 `0b05cd8a`，版本串 0.42.0）；`CC` = `~/.local/share/uv/tools/google-colab-cli/lib/python3.13/site-packages/colab_cli`；`IA` = `~/桌面/image-api/packages/imagegen/src/imagegen`。项目内路径相对 `/home/spp/桌面/qwen38-colab`。
> 本地探测的脚本和原始数据：`.pp/tmp/imgmap/`（git 已忽略）。**没有碰 Colab、GPU 和计费；所有探测都在本机，生成式检查都用 CPU。**

## 0. 结论

1. **可做。** 控制台线只新增 1 个小模块 `console/summary.py`（状态文案与映射的唯一权威）；改 S0 / S1 / S2 / S3 / S6 / S7 / S10 / S12 / S13 / S14 / S15 / S17、F1–F3、S16、S18；S4 / S5 / S8 / S9 / S11 不动（`start_exec(env)` 已通用）。
2. **`serve.py` 仍是单文件**，约 910 行（相对基础方案的 S2 新增约 480）。理由（已更正）：`colab exec -f` 对 `.py` 把整个文件当一个内核单元；对 `.ipynb` 则按单元逐个执行、每个单元前补一次 `--env`（`CC/commands/execution.py:181-197,242-270`），所以**不是**「只能一个单元」。选单文件 `.py` 是为了：测试里能直接 `import` 它的纯函数与常量，控制台能按路径加载同一份常量，不引入 notebook 格式与构建步骤。超过 1000 行按计划缺口上报，不自行拆。
3. **引擎接口照 v2**：`prepare(entry, progress)` / `start()` / `healthy()` / `smoke()` / `measure() → Measure(busy, activity, stuck, view)` / `stop()`；vLLM 原样搬入，`smoke()` 为空操作。**部署步骤**契约化为 `stop / install / download / convert / start / smoke`（权威 `serve.STEPS`，序列由 `serve.step_sequence(entry, switching)` 按类型给出；vLLM 原来的 `load` 改名 `start`）；「已有文件，跳过下载」用 `skip_download` 标志。
4. **转换保持拆开布局**（ComfyUI 原生加载，本机 UC int8 就是这个布局），产物逐字节可复现：297 个 BF16 张量，**14,230,284,584 B 可预先算出**，sha256 只能离线得到（Δ3），`models.json` 在那之前过不了校验。**`gguf`、`huggingface_hub` 装进 ComfyUI 的 venv**，不碰与 vLLM 共用的系统 Python：GGUF 解析在 venv 里跑一个 5 行索引脚本输出 JSON（名字、形状、偏移、字节数；真实头上实跑：297 项、偏移连续、末端 = 文件大小），字节拷贝与哈希在内核里用标准库做。
5. **装栈后立刻核对 GPU**：`torch.cuda.is_available()` 且设备数 ≥ 1，否则确定性失败，写明 nvidia-smi 的 CUDA 版本与 torch 的 CUDA 版本；torch 索引在 gpu（语言模型）步骤记下驱动后确认（Δ17）。
6. **目录**：每个条目一个 `/content/store/<id>/`（`--models-directory`）；每个部署一个 `/content/comfy-io-<id>/{input,output}`（`--input-directory` / `--output-directory`），**切走即删**。
7. **切换竞态（B4）**：VM 先把新 `deployment_id`（`phase=stop`）写进状态文件，再删切换文件；`deployment_id` 等于当前目标的切换文件直接忽略。
8. **摘要**：`message` 每种状态都是非空短句；只有影响 8288 通路的告警（转发重连中、服务停止、任务丢失、端口占用、VM 连不上）才变 `problem`，`failed` → `problem`，`api_error` / `reauth_required` 不改变 state。
9. **端口**：控制台端口只在 `Config.console_port`（8766）；闸门、`qwen.sh`（`--print-url`）、README 都取自它，代码里没有 8765 字面量；被占 = 明确报错，单实例认自己的 pid（第 14 节第 1 行落在 S15 / S17 与测试）。
10. **测试** 新增 59 条单元（stdlib unittest，每个行为一层一次）、4 条真实链（R2 因 B6 改为「CPU 机上装栈后 GPU 核对失败」演练，并在控制台起来后于 image-api 仓库手动跑一次 `live_console`，输出贴进 R2 报告）；守卫 0 条。**规模（已更正）**：Python 约 1,500 行、测试约 900 行、页面约 220 行——上一版写的「1,250」与其分项之和（1,355）不符；v2.3 第 10 节的 +1250 / 750 / 200 需同步。**待用户决定：无新增**（原 12 节三项已由 v2.2 定案，见第 12 节）。

## 1. 代码中的逻辑流（★ = 新增或改动）

### 1.1 现状（代码锚点）
- `qwen.sh up`（122-133）：`ensure_session`（42-55）→ `remote_state`（58-67）→ `start_task`（69-74：把 `PORT`、`CONTEXT` 拼在 `serve.py` 前面写成 `serve.run.py`，`colab exec --timeout 0 -f`）→ `open_master`（31-36：`-M … -L 8000:8000`）→ `check`。
- `serve.py`：常量 12-17；上下文预设 20-21（`# noqa: F821` 注入变量）；`healthy` 33-37；`run` 40-47；`start_vllm` 50-69；`metric`/`status_line` 72-82；`main` 85-109（安装 89-91、下载 92-94、启动并等健康 95-103、监控 105-109）；心跳线程 112-128。
- 控制台 S0–S18 未建；它的目标流程见 `console-plan.md` 第 4 节。

### 1.2 目标：部署
```
F2 页面 PUT /api/selection{gpu, model, context?, idle}      ★context 只给 llm；没有 upscale
 → POST /api/deployment/start → deploy.start
     ★生成 deployment_id；条目快照里带 kind；★env 按类型：QWEN_MODEL、★QWEN_DEPLOYMENT_ID、(llm) QWEN_CONTEXT、QWEN_IDLE_MINUTES、TZ
     → colab_cmd.start_exec：colab exec -f serve.py --env …（不设 QWEN_KIND）
VM（一个内核单元）：★target_from_env → ★ENGINES[entry.kind](target)
  骨架（心跳线程、看门狗线程、decide()、unassign()、重启文件：原样）
  主线程 run_target，状态文件 phase 依次 = ★serve.step_sequence(entry, switching=False)：
    image：install → download → convert → start → smoke；    llm：install → download → start
    ★engine.prepare(entry, progress)   # install / download / convert。image：磁盘 → 装栈 → ★GPU 核对 → 下载 + sha256 → 转换 + 产物哈希；llm：原逻辑
    engine.start() → 等 engine.healthy()（截止 = 本次部署开始 +30 分钟）
    ★engine.smoke()                    # image：冒烟图；llm：空
    phase=ready → 循环：每 5 秒看 ★切换文件 / 重启文件，每 60 秒 ★engine.measure() → decide()
deploy（VM ready 后）：★端口 = serve.PORT_BY_KIND[kind]
  → ★ssh_link.ensure_master（`ssh -O check` 通过就接管，不关不重开）→ ★ensure_forward(port)
  → ★身份核对（llm：/v1/models；image：/system_stats 的 argv 含 `--user-directory <user_directory>`，逐字，与摘要给 image-api 的同一个值）→ running
```

### 1.3 目标：切换（全是新增）
```
running（或 service_stopped 且心跳新鲜）
 → POST /api/deployment/switch{confirm?}（目标 = 当前 selection：条目 + 上下文）
 → deploy.switch：
   ① 前置：目标适配当前 GPU；与当前 (model, context) 不同（只改上下文也算，同一台机器重启 vLLM、不释放）；目录无错
   ② 当前是 image 且 /api/jobs 有 running/pending 且未 confirm → 409 confirm_required
   ③ 写意图（新 deployment_id、目标快照、switching）→ ④ vm.write_switch（经主连接原子写 /content/qwen-switch.json；失败 → 503 并回滚意图）
   ⑤ 新旧端口不同 → ssh_link.cancel_forward(旧端口)（llm → llm 端口相同，不动）
 VM：serving 与 failed-wait 循环每 5 秒查 SWITCH_FILE：
     读 → 校验（失败 = 确定性）→ ★deployment_id 等于当前目标的：删文件、记日志，忽略
     → ★先把新 deployment_id、phase=stop 写进状态文件 → 再删切换文件 → 旧 engine.stop()（杀整个进程组并等退出；image 引擎同时删 comfy-io-<旧 id>）
     → 重置空闲计时 → 新 Target → run_target：★step_sequence(entry, switching=True)
        image：stop → install → download（★skip_download）→ convert → start → smoke；    llm：stop → install → download（★skip_download）→ start（不跑冒烟，就绪判定同原方案）
 monitor：status.deployment_id == 意图.deployment_id 才采信（之前显示第一步 stop）→ deploying{step, progress}（「切换中」）→ ready
 deploy：ensure_forward(新端口) → 身份核对 → running
 控制台中途崩溃的恢复：状态文件仍报旧 id 且切换文件不在 → 重写；VM 已报新 id 后不再重写——所以 VM 必须先写状态再删文件
```

### 1.4 忙 / 空闲 / 失败 / 释放（★）
- `measure()`（image）一次 `GET /api/jobs`：busy = 有 in_progress/pending；activity = (任务总数, 已结束数)，变了即有过活动；stuck = 某个 in_progress 任务被观察到的时间超过 `max_run_minutes`；view = `{queue_running, queue_pending, images_done}`。任何异常 = 「未在服务」（同原方案，不静默）。
- 看门狗对 `stuck` 与 measure 报错同等处理：计入「未在服务」，N 分钟后释放；N=0 不释放。
- 失败分两类：`DeterministicFailure`（哈希、转换产物哈希、条目结构、**装栈后 GPU 不可用**、冒烟失败、磁盘不足且无可删）→ 状态文件写 `deterministic=true`；N>0 时**等 30 秒**（让控制台读到原因）再 `unassign()`；N=0 停在 failed-wait。其他异常是暂时性失败：沿用原方案。

### 1.5 一个场景走到底
选 G4、「Qwen-Image 2.1 无审查完整版」、空闲 30 → 启动：
1. 控制台生成 `deployment_id=ab12cd34ef56`，申请 G4；起 `colab exec -f serve.py --env QWEN_MODEL=<7 KB 条目快照> --env QWEN_DEPLOYMENT_ID=ab12cd34ef56 …`。
2. VM：磁盘余量够 `disk_gib=72` → `install`：装栈（uv venv py3.14、torch 2.14.1 + 条目的索引、ComfyUI@0b05cd8a 依赖、`huggingface_hub` 与 `gguf` 进 venv）→ **GPU 核对通过**（`torch.cuda.is_available()`、1 张卡）→ `download`：7 个文件共 55.34 GB，逐个核 sha256 → `convert`：GGUF 转成 14,230,284,584 B 的 safetensors，核 `convert[0].sha256` 后删 GGUF → `start`：`main.py --listen 127.0.0.1 --port 8288 --user-directory /content/comfy-user-ab12cd34ef56 --models-directory /content/store/qwen-image-2.1-uc/models --input-directory /content/comfy-io-ab12cd34ef56/input --output-directory …/output`，`/system_stats` 200，读 `Found comfy_kitchen backend …` 行记下计算后端 → `smoke`：冒烟图 completed → `phase=ready`。
3. 控制台看到 `deployment_id` 对得上，转发 8288，核 argv，页面「运行中」，显示计算后端、队列和已出图；摘要 `online` /「在线」。
4. 点「切换到此模型」选 Qwen3.8：先确认无任务 → 写切换文件 → 取消 8288 转发 → VM 先写新 id（`stop`）再删文件 → 停 ComfyUI 并删 `comfy-io-ab12cd34ef56` → `install`（已装，瞬间）→ `download`（`/content/store/qwen3.8-…/model` 已有则 `skip_download`）→ `start` 起 vLLM（无冒烟）→ ready → 控制台转发 8000，摘要 `llm` /「在跑对话模型」。
5. 再切回：`/content/store/qwen-image-2.1-uc/` 里文件齐全，`skip_download`，只重新启动和冒烟。
6. 30 分钟没人用：`measure()` activity 不变且无 busy → `decide()` 释放 → 页面「会话已结束」和花费；摘要 `off` /「未运行」。

## 2. 本地实证（均可复现，脚本在 `.pp/tmp/imgmap/`）

| 项 | 方法 | 结果 |
|---|---|---|
| UC GGUF 头 | HTTP Range 取前 4 MiB → 稀疏文件 → `gguf.GGUFReader`（0.19.0） | v3；**297 个张量全 BF16**；KV 3 项（`general.architecture=qwen_image21`）；对齐 32；数据区起点 23,328；Σ字节 14,230,249,472 = 文件 14,230,272,800 − 头 23,328 |
| GGUF 索引脚本 | 把 `GGUFReader` 的结果打成 JSON 的 5 行脚本（`gguf_index_script.py`），在装有 gguf 的 venv 解释器里对同一个稀疏文件实跑 | 297 项（名字、类型、GGML 形状、`n_bytes`、绝对偏移），JSON 39.8 KB；**偏移连续（间隙 0）、首项 23,328、末端 14,230,272,800 = 文件大小**；与此前整份解析逐项一致 → 内核里只用标准库按（偏移，字节数）读写即可，不需要 gguf |
| 官方 BF16 头 | Range 取前 64 KiB | 265 个张量全 BF16；头 31,136 B；数据 14,230,249,472 B（与 GGUF 数据量完全相同） |
| 两者对照 | 名字 / 形状（GGUF 维度反转后） | 233 个同名同形；GGUF 的 64 个（32 块的 `img_mlp.gate_layer`、`img_mlp.proj`）= 官方的 32 个 `img_mlp.gate_up`（合并布局）。**所以运行时头比对必失败，v2 已删** |
| 与本机 UC int8 | 读本机文件头 | GGUF 的 297 个名字在本机 int8 里**全部存在且形状相同**，int8 另有 448 个量化元数据（`.comfy_quant`、`.weight_scale`）。本机 UC int8 本身就是这个拆开布局，image-api 现在就拿它当底模（`IA/logic/comfy/config.py:24`） |
| 字节级 | Range 取同一张量的字节 | 9 个同名张量（norm、`img_in`、`proj_out`、`timestep_embedder.linear_1`）在两个文件里**逐字节相同**（偏移推算正确）；官方 `gate_up` 的前 / 后半 = GGUF 的 `gate_layer` / `proj`（块 0、1、7、15、23、31，各比前 8 KiB）→ **转换是纯拷贝** |
| 转换产物布局 | 用上述头信息推算 | 保持拆开、按名排序、紧凑头、补空格到 8 的倍数：头 35,104 B，**产物 14,230,284,584 B**，头 sha256 前缀 `577452321f5fb193` |
| gguf 读取 API | 读 `gguf/gguf_reader.py` 并实跑 | `ReaderTensor(name, tensor_type, shape, n_bytes, data_offset, data)`；`shape` 是 GGML 维度，要反转（330 行）；BF16 的 `data` 以 uint8 字节视图返回（358-359 行）；整个文件 memmap（133 行），不占内存 |
| `GET /api/jobs` | 本机 CPU 起 `main.py --cpu --port 18288`（临时目录），发完成 / 失败 / 慢任务 / 取消 | 返回 `{"jobs":[…],"pagination":{offset,limit(null=不限),total,has_more}}`；`status` 可多值过滤（`pending,in_progress,completed,failed,cancelled`）；**queue 项（pending/in_progress）只有 `id,status,priority,create_time,outputs_count,previewable_outputs_count`，没有开始时间**；完成项另有 `execution_start_time/end_time`、`preview_output{filename,subfolder,type,metadata{width,height},nodeId,mediaType}`；失败项带 `execution_error{exception_type,…}`；取消项 `status=cancelled`（`CU/server.py:913-1009`，`CU/comfy_execution/jobs.py:186-282,453-500`） |
| `GET /queue`（对照） | 同一实例 | `{"queue_running":[],"queue_pending":[]}`，项为 `[number, prompt_id, prompt, extra_data, outputs_to_execute]`（`CU/server.py:1156-1162`）：同样没有开始时间，还带整张 prompt（体积大）→ 不用，v2 的忙闲只读 `/api/jobs` |
| 客户端指定 job id | 读源码 | `POST /prompt` 接受规范 UUID 的 `prompt_id`（`CU/server.py:1182-1196`），`create_time` 由服务端打（1229）→ serve.py 自己生成 id，直接轮询 `/api/jobs/<id>` |
| `/system_stats` argv | 起带 `--user-directory`、`--models-directory` 的实例 | `system.argv` 含完整命令行（`CU/server.py:821`）；这两个目录参数都要求**已存在**（`CU/comfy/cli_args.py:248-266`）；`--models-directory` 替换 `<base>/models`（`CU/folder_paths.py:20-21`） |
| 输入 / 输出目录参数 | 读源码 | `--input-directory`、`--output-directory` 是 `type=str`，不要求已存在（`CU/comfy/cli_args.py:72,74`）；ComfyUI 在保存 / 上传时自己建子目录（`CU/folder_paths.py:573`、`CU/server.py:490`）。serve.py 仍先建好两个目录（行为确定，冒烟产物路径也靠它） |
| 冒烟图校验 | 在上述实例里放 6 个空占位模型文件，`POST /prompt`（第 6 节的图，`SaveImage` 前缀为空） | HTTP 200、`node_errors={}`（类名、输入名、类型、动态下拉都合法）；执行在第一个加载节点失败：`Error while deserializing header: header too small` → 失败任务带 `execution_error.node_id/node_type/exception_message`，可直接当失败原因。缩放模式两种都校验过：官方蓝图的 `scale by multiplier` 与 image-api 用的 `scale longer dimension`（`CU/comfy_extras/nodes_post_processing.py:262-264,316-330`），冒烟图取后者 |
| 日志格式 | 看本机实例日志 | 每行是 `ESC[32m[INFO]ESC[0m ` 前缀；`got prompt` 校验前就打、`Prompt executed` 成败都打（`CU/server.py:1166`、`CU/main.py:408-410`）→ 不适合计数，v2 已改；但**控制台日志面板要去 ANSI**（`CU/app/logger.py:35-44`） |
| 计算后端 | 读源码 + 本机日志 | 启动时每个后端打一行 `Found comfy_kitchen backend <名>: {'available':…,'disabled':…,…}`（`CU/comfy/quant_ops.py:43`）；torch 不是 cu13 时只禁用 cuda 并告警（22-28）；triton 默认禁用；选择顺序 `["ascend","cuda","triton","eager"]`（`CU/.venv/…/comfy_kitchen/registry.py:25`）。h3_colab 已有同类解析：`~/桌面/h3_colab/src/h3_colab_setup.py:305` |
| `hf download` | 真实下载一个带子目录的小文件 | `--local-dir` 保留仓库子目录（`assets/…`），写 `.cache/huggingface/`；sha256 与 HF API 的 `lfs.sha256` 一致；`hf` 入口在 venv 的 `bin/` 里（本机 `CU/.venv/bin/hf`） |
| 版本 | git | 本机 HEAD `0b05cd8a`（2026-10-26）在 master 上，比 `origin/master`（= 标签 `v0.43.0`）早 6 个提交；`comfyui_version.py` 仍写 0.42.0；标签 `v0.42.0` = `355cd6b1`（2026-10-18），**不是本机代码** |
| 本机栈 | 读 venv | Python 3.14.4、torch 2.14.1+cu130、torchvision 0.29.1+cu130、torchaudio 2.11.0+cu130、numpy 2.5.2；`comfy_kitchen` 轮子是 `cp312-abi3`；venv 占 4.5 GiB |
| 端口 | `ss -ltn` | **127.0.0.1:8765 已有外来监听**（backlog 5，GET 无响应）；**8766**、8000、8190、8288、18288 空闲 |
| 投递 | 读 `CC/commands/execution.py` | `.py`：整个文件一个单元（195-197）；`.ipynb`：每个代码单元各执行一次，每次前补 `--env` 前奏（182-194、242-270）；单元里 `cwd` 被设为 `/content`（225-227）；`--timeout 0` 才不限 |

## 3. 复用、删除、变更面、新增

**复用**
- 基础方案的骨架：心跳 / 看门狗线程、`decide()`、`runtime.unassign()` 重试、`/content/qwen-restart`、`qwen-status.json`；`serve.py` 的 `run()`（40-47）、`say`、`healthy` 写法。
- ComfyUI 自带接口：`/api/jobs`、`/api/jobs/<id>`、`/prompt`（客户端 `prompt_id`）、`/view`、`/system_stats`（含 argv）。
- 官方蓝图 `utility_seedvr2_3b_int8_upscale_image.json` 的接法（冒烟图的 `up_*` 段）；image-api 现有图的节点与输入名（`IA/logic/comfy/graphs.py:264-283,284-349`、`rewriter.py`，只作参照）。
- 外部：`hf` CLI（装在 ComfyUI 的 venv 里，`<venv>/bin/hf`）与 HF API 的 `lfs.sha256`、`gguf.GGUFReader`（钉 `gguf==0.19.0`，在 venv 里跑索引脚本）、`uv`。
- 控制台：基础方案的 `ssh_link`（主连接）、`vm`（偏移读日志）、`apitest`（骨架）、`logbook`、`procs`（命令行校验）、pydantic 契约。
- 不能复用：image-api 的 `ComfyClient` 是 aiohttp 异步（`IA/logic/comfy/client.py`），控制台是 stdlib 同步；项目内没有 sha256 / gguf / jobs / smoke / switch 相关代码（grep 无命中）。

**删除 / 替换（不留兼容分支）**
- `serve.py` 的 `PORT`、`CONTEXT` 前置注入与 `# noqa: F821`（20-21、35、57、78）：随 S2 重写删掉，换成 env 解析。
- 基础方案 S12 的「自己的旧主连接 → 关闭重开」：改为接管。
- `Config.api_port`（S1）：删，端口一律取 `serve.PORT_BY_KIND`；`StateView.api` 改名 `access`（两类各一块）。
- `console-plan.md` 里所有 8765（S0 闸门端口表、S1 `console_port`、S15 / S17 的 `--port 8765`）：改成 `Config.console_port`，代码里不留字面量。
- v1 的日志计数、驱动版本比较、头比对、临时文件清理、`upscale`：本映射里没有，也就没有要删的。（装栈后的 GPU 核对是 v2.3 新增，不是驱动版本比较。）

**变更面（改动项 → 读者）**：`contract.py` 新增项 → S3、S12–S15、F1/F2、夹具、测试；`/api/deployment/summary` → image-api 适配器（外部读者，格式不对它显示原文错误）；`serve.py` 常量、`step_sequence`、`user_directory`、`io_directory`、`smoke_prompt` → 只由 `vm.py` 加载（`importlib` 按路径），其余模块经参数拿值；状态文件新键 → `vm.py` 解析 → S13；切换文件 → `vm.write_switch` → serve.py；`Config.console_port` → 闸门、`__main__`、`qwen.sh`（`--print-url`）、摘要的 `console_url`。

**新增**
- `console/summary.py`（约 70 行）：摘要映射表与步骤 / 状态文案（`STEP_LABELS`、`step_label`、`summarize`）——v2 要的「唯一权威」，纯函数，独立可测；`app.py` 只调用。没有现成可复用的（项目里没有同类）。
- serve.py 内：`Target`、`Measure`、`DeterministicFailure`、`ComfyEngine`、转换三件套与索引胶水、`make_room`、`smoke_prompt`、`step_sequence`、`user_directory`、`io_directory`、GPU 核对。检索：项目内 grep 无命中；外部库只有 `gguf`（解析）可用，写入和布局必须自己定（产物哈希要逐字节可复现）。

## 4. 契约（唯一权威各一处）

### 4.1 `console/contract.py` 增量（前后端、控制台与 image-api 的唯一定义）
```python
class ModelKind(StrEnum): llm = "llm"; image = "image"
class LogSource(StrEnum): local; deploy; vllm; comfyui                 # + comfyui
class SummaryState(StrEnum): online; off; starting; llm; problem
class DeployStep(StrEnum): stop; install; download; convert; start; smoke     # 取代基础方案的 install / download / load；权威 serve.STEPS（单测比对）
class VmPhase(StrEnum): stop; install; download; convert; start; smoke; ready; failed; releasing   # = DeployStep + ready / failed / releasing；方案里的 stopping 即 phase=stop
class ErrorCode(StrEnum): ...; confirm_required                          # 409，新增

class SelectionUpdate(BaseModel):          # PUT /api/selection，extra=forbid；没有 upscale
    gpu: str | None; model: str | None; context: str | None; idle_minutes: Literal[0, 15, 30, 60] | None

class LlmModelView(BaseModel):  kind: Literal["llm"];  id; name; repo; weights_gib; contexts: list[ContextView]   # 基础方案 + kind
class ImageModelView(BaseModel): kind: Literal["image"]; id; name; repo; summary: str | None; weights_gib: float; need_gib: float; disk_gib: float; fit: dict[str, bool]
ModelView = Annotated[LlmModelView | ImageModelView, Field(discriminator="kind")]

class RunningLlm(BaseModel):   kind: Literal["llm"];   requests_running: int; requests_waiting: int; kv_usage: float; prefix_hit: float
class RunningImage(BaseModel): kind: Literal["image"]; queue_running: int; queue_pending: int; images_done: int
class StepView(BaseModel): step: DeployStep; label: str                  # 文案由 summary.step_label 生成，页面只渲染
class DeployingView(BaseModel):
    step: DeployStep; steps: list[StepView]                              # steps = serve.step_sequence(entry, switching) 的文案化
    since: float; overdue: bool; progress: float | None                  # progress：download 步骤 = 已落盘字节 / 条目总字节
    skip_download: bool                                                  # VM 发现文件都在，download 步骤直接跳过
class AlertView(BaseModel): kind: AlertKind; message: str = Field(min_length=1); pid: int | None = None; retryable: bool = True   # + retryable（确定性失败=False）
class DeploymentView(BaseModel):           # 基础方案字段 + 下列
    kind: ModelKind | None; deployment_id: str | None; switching: bool; compute_backend: str | None      # cuda/triton/eager，仅 image
    context: str | None; max_model_len: int | None                        # 仅 llm
    model: ModelRef | None                                                # root: str | None（image 没有）
    running: Annotated[RunningLlm | RunningImage, Field(discriminator="kind")] | None
class SwitchView(BaseModel): allowed: bool; reason: str | None            # StateView.switch，判定在后端
class AccessView(BaseModel): llm: LlmAccess; image: ImageAccess           # StateView.access，取代 api；ImageAccess{base_url, imageapi_url, comfyui_url}
TestResult = Annotated[LlmTestResult | ImageTestResult, Field(discriminator="kind")]   # ImageTestResult{kind, width, height, seconds}
class ConfirmBody(BaseModel): confirm: bool = False                        # stop / switch 的请求体

class DeploymentSummary(BaseModel):        # GET /api/deployment/summary（v2.3 6.1、14-10）
    state: SummaryState; message: str = Field(min_length=1); progress: float | None; gpu: str | None
    deployment_id: str | None; user_directory: str | None; console_url: str
    # message：每种状态都是非空短句（为空则契约校验失败，响应 500；image-api 把空 message 当「读不懂」显示成 problem）；progress ∈ [0,1] 或 None（只在 download 步骤有值）
    # state == online ⇒ deployment_id、user_directory 非空；user_directory = serve.user_directory(deployment_id)，只有 image 部署有

class VmStatus(BaseModel):                 # /content/qwen-status.json，extra=forbid；键名权威在 serve.STATUS_KEYS，单测比对
    deployment_id: str; kind: ModelKind; phase: VmPhase; progress: float | None; skip_download: bool
    idle_kind: IdleKind | None; idle_seconds: int | None; idle_minutes: int
    stuck: bool; error: str | None; deterministic: bool
    release_reason: Literal["idle", "not_serving", "deterministic"] | None; release_error: str | None
    compute_backend: str | None; view: dict | None; updated_at: float
```
持久化意图（`state.json`，由 contract 定义）：加 `deployment_id: str`、`switch: {from_model: str, requested_at: float, acked: bool} | None`。方案 6.1 说的状态文件里的 `step` = 这里的 `phase`（取值含步骤名）。

### 4.2 端点（只列新增 / 改动）
| 端点 | 变化 |
|---|---|
| `PUT /api/selection` | `upscale` 去掉。`running` / `service_stopped` 时 `model`、`context`、`idle_minutes` 可改（作切换目标；`context` 仅当所选条目是 llm），`gpu` 仍锁；其余非 idle 阶段只许 `idle_minutes`。`context` 给了 image 条目 → 400 `invalid_request` |
| `POST /api/deployment/start`（202） | 响应加 `{deployment_id}` |
| `POST /api/deployment/switch {confirm?}`（202） | **新**。目标 = 当前 selection（条目 + 上下文）；与当前 (model, context) 不同即可，包括只改上下文（14-12）。409 `not_running`（非 running / service_stopped）、`start_blocked`（不适配、与当前完全相同、目录有错）、`confirm_required`；503 `vm_unreachable`；响应 `{deployment_id}` |
| `POST /api/deployment/stop {confirm?}`（202，幂等） | image 且 `/api/jobs` 有 running/pending 且未 confirm → 409 `confirm_required`（message：「生图引擎正在处理 N 个任务（运行 R、排队 P），继续会让正在生成的图失败」）。**探测失败不拦**，记日志后照停 |
| `POST /api/deployment/restart` | `retryable=false` 时 409 `start_blocked`（「确定性失败，重启不会好；请停止或切换」） |
| `POST /api/test` | 响应 `TestResult`（按部署类型）；image = 跑一遍冒烟图 |
| `GET /api/deployment/summary` | **新**。200 `DeploymentSummary`；403 `forbidden_origin`（Host 不是 127.0.0.1 / localhost:端口）；500 `internal`（含 `message` 不满足非空这类契约校验失败，此时 image-api 会把它显示成 problem，所以必须在控制台这边保证每种状态都有文案）。没有业务 4xx：状态都在 `state` 里。服务端对服务端调用，无 Origin |
| `GET /api/state` | 加 `switch`、`access`（取代 `api`）、`models[].kind`、`deployment` 的新字段（含 `deploying.steps`） |

**摘要映射**（`console/summary.py` 一张表；`message` 每行都非空；image-api 只显示，例外见其 14-14）：
| 条件（自上而下，先到先得） | state | message | progress |
|---|---|---|---|
| 部署类型是 image 且有**影响 8288 通路**的告警：`forward_reconnecting`、`service_stopped`、`task_lost`、`port_busy`、`vm_unreachable` | `problem` | 告警原文 | — |
| phase = failed | `problem` | 失败信息（契约要求 failed 时 `deployment.message` 非空） | — |
| allocating | `starting` | 「部署中 · 申请 GPU（第 N 次重试）」 | — |
| deploying，且不是切换 | `starting` | 「部署中 · <当前步骤文案>」 | 仅 step=download 时取 `deploying.progress` |
| deploying，且是切换 | `starting` | 「切换中 · <当前步骤文案>」 | 同上 |
| running ∧ image | `online` | 「在线」 | — |
| running ∧ llm | `llm` | 「在跑对话模型」 | — |
| idle / ended | `off` | 「未运行」 | — |
| releasing | `off` | 「正在释放」 | — |
不改变 state 的告警（只在控制台显示）：`api_error`、`reauth_required`、`release_failed`（通路已断，按 phase 映射），以及 llm 部署上的通路告警（8288 通路不存在）。
字段取值：`deployment_id` = 当前部署的 id，没有部署（`off`）时 None；`gpu` = 当前部署的显卡（如 `G4`），没有部署时 None；`user_directory` = `serve.user_directory(deployment_id)`（**与 ComfyUI 启动参数是同一个函数**，只有 image 部署的任一 phase 有，其余 None）；`console_url` = `Config.console_url`（8766）。`state=online` 时 `deployment_id`、`user_directory` 必非空。端点只读内存里的部署状态，**不触发任何探测**（image-api 对它的请求总时限 2 秒，见其映射 §3.5）。

**步骤文案**（`summary.step_label(kind, step, entry, skip_download)`，页面与摘要共用，页面不另存文案表）：
| step | image | llm |
|---|---|---|
| stop | 停止当前服务 | 停止当前服务 |
| install | 安装 ComfyUI 环境 | 安装 vLLM |
| download | 下载模型（约 N GiB）；`skip_download` 时「下载模型（已有，跳过）」 | 同左 |
| convert | 转换权重（GGUF → safetensors） | 不出现 |
| start | 启动 ComfyUI | 加载模型 |
| smoke | 自检（冒烟图） | 不出现 |

### 4.3 VM 与控制台之间的文件与常量（权威：`serve.py`；控制台经 `vm.py` import）
| 项 | 写 → 读 | 内容 |
|---|---|---|
| `/content/qwen-status.json` | 看门狗 → `vm.probe` | `VmStatus`（上面）。新增：`deployment_id`、`progress`、`skip_download`、`stuck`、`deterministic`、`release_reason`、`compute_backend`、`view`；`phase` 取值 = `serve.PHASES` |
| `/content/qwen-switch.json` | `vm.write_switch`（经主连接，先写临时文件再 `mv`）→ serve.py（消费后删） | `{"deployment_id": str, "entry": {…快照}, "context": "1M"/"512K"/null}`。**VM 先写状态（新 id、`phase=stop`）再删文件；`deployment_id` 等于当前目标的文件忽略** |
| `/content/comfyui.log` | ComfyUI → `vm.read_log(comfyui)` | `LogSource.comfyui` |
| `/content/qwen-restart`、`qwen-idle-minutes`、`qwen-heartbeat` | 基础方案 | 不变 |
| env | `deploy.start` → serve.py | `QWEN_MODEL`、`QWEN_DEPLOYMENT_ID`、（llm）`QWEN_CONTEXT`、`QWEN_IDLE_MINUTES`、`TZ`；**没有 `QWEN_KIND`、没有 `QWEN_UPSCALE`** |
| `serve.py` 常量与函数 | → 控制台 | `PORT_BY_KIND={"llm":8000,"image":8288}`、`SERVED_NAME`、各文件路径、`SMOKE_PREFIX="consolesmoke_"`、`STEPS`、`PHASES`、`STATUS_KEYS`、`VIEW_KEYS`；`step_sequence(entry, switching)`；`user_directory(id) = "/content/comfy-user-" + id`（ComfyUI 启动参数与摘要共用）；`io_directory(id) = "/content/comfy-io-" + id`（其下 `input/`、`output/`；`vm.delete_smoke_outputs` 与 ComfyUI 启动参数共用） |

### 4.4 与 image-api 对齐（契约，两份映射要一致）
| 项 | 值 | 权威 |
|---|---|---|
| 端口 | 生图 8288（本机同号） | `serve.PORT_BY_KIND["image"]` |
| 文件名（ComfyUI `models/` 下，也是 `/object_info` 里看到的名字） | `diffusion_models/qwen-image-2.1-UC-BF16.safetensors`；`text_encoders/qwen3vl_8b_bf16.safetensors`；`vae/qwen_image_2.1_vae_bf16.safetensors`；`text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors`；`text_encoders/qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors`；`diffusion_models/seedvr2_3b_int8_convrot.safetensors`；`vae/seedvr2_ema_vae_fp16.safetensors` | `models.json` 生图条目的 `files[].target`、`convert[].target`。与 `image-plan-map-imageapi.md` §3.8 的文件名表逐项核对：目录、文件名、字节数（SeedVR2 3,458,259,704 / 501,324,814）一致，无冲突 |
| 加载器类型 | 编码器 `qwen_image`；PE t2i `stable_diffusion`；PE i2i `qwen_image`（与 `IA/logic/comfy/config.py:24-33` 相同） | image-api |
| 部署身份 | 控制台生成 12 位十六进制 id；ComfyUI 以两个独立参数词 `--user-directory <user_directory>` 启动（`user_directory = serve.user_directory(id)`）；摘要直接给 `user_directory`，image-api **逐字**比对 `/system_stats.system.argv`，**不拼路径、不需要知道前缀** | 控制台 `serve.user_directory()` |
| ComfyUI 版本串 | `/system_stats.system.comfyui_version` = `0.42.0`（提交 `0b05cd8a`） | `models.json` 的 `comfyui.ref` |
| 摘要 | `GET http://127.0.0.1:8766/api/deployment/summary` → `{state, message, progress, gpu, deployment_id, user_directory, console_url}`，映射与文案见 4.2。`message` 每种状态非空；`progress` ∈ [0,1] 或 null；`online` 必带 `deployment_id`、`user_directory`；image-api 读 `extra=ignore`；控制台 < 2 秒回（只读内存） | `contract.DeploymentSummary` |
| 4K 阶段 | SeedVR2 3B int8 + 分块 VAE（512 / 128 / 4096 / 8）。image-api 的链（其 §3.6）用 `resize_type="scale longer dimension"`、`resize_type.longer_size=<长边>`、`scale_method="lanczos"`；冒烟图 `up_resize` 取同一模式（长边 1024，v0.42.0 已校验），其余 `up_*` 节点与其链一致（官方蓝图，去掉 `JoinImageWithAlpha`） | 官方蓝图 |
| 控制台端口 | **8766**（v2.2 14-1）。只在 `console/config.py` 的 `Config.console_port` 定义；`console_url`、闸门、`qwen.sh`、README 都由它得出；image-api 默认管理地址同为 8766（环境变量可改） | `console/config.py` |
| R2 联合验证 | R2 的 install 步骤进行中（`state=starting`），在 image-api 仓库手动跑一次 `live_console`（`tests/live_console/test_manager_client_real.py`，marker `live_console`，按需运行、**不在任何闸门套件里**）：真 `ManagerClient` 读真控制台摘要，断言读到的是 `ManagerSummary`（不是 problem）、`state` 在五个词里、`message` 非空；输出原文贴进 R2 报告。控制台没开 → 它明确失败，不 skip。控制台一侧只提供运行中的控制台与时间点（第 8 节 R2） | 两份映射（image-api 映射 §5.4、§8-6） |

## 5. `serve.py`

### 5.1 单文件与分区
- 单文件的依据见第 0 节第 2 点（准确版：单元投递不是限制，**可测试、可 import、可按路径加载常量**才是理由）。导入安全（`if __name__ == "__main__": main()`；内核单元里 `__name__` 就是 `__main__`；重依赖都在子进程 / 函数内才用）。
- 分区（约行数）：常量与小工具 90 → `Target` / env / 切换文件解析 60 → 骨架（看门狗、状态文件、`decide`、serving 与 failed-wait 循环、释放、切换、步骤序列）280 → `Engine` 基类 + `VllmEngine` 140 → `ComfyEngine`（装栈 55、GPU 核对 20、存储与磁盘 35、下载与哈希 40、转换与索引胶水 70、启动 20、冒烟 45、测量 45、计算后端 15）约 340 → 合计约 910。
- 已知风险：接近「一个文件读得完」的上限。唯一不违背投递约束的拆法是发送时拼接（会推翻基础方案「`--env` 代替拼接」），不在本映射内做。

### 5.2 引擎接口
```python
STEPS = ("stop", "install", "download", "convert", "start", "smoke")      # = contract.DeployStep
PHASES = STEPS + ("ready", "failed", "releasing")                          # = contract.VmPhase
def step_sequence(entry: dict, switching: bool) -> tuple[str, ...]:
    # image：install, download, [convert 仅当条目有 convert[]], start, smoke；llm：install, download, start（没有 smoke）；switching 时最前面加 stop

@dataclass(frozen=True)
class Target:            # 一次部署的全部输入；环境变量与切换文件走同一个解析与校验函数
    deployment_id: str; entry: dict; context: str | None      # context 仅 llm

@dataclass(frozen=True)
class Measure:
    busy: bool                  # 有请求在跑或排队
    activity: tuple             # 两次相等 = 期间没有过活动。llm：(prompt_tokens, generation_tokens)；image：(任务总数, 已结束数)
    stuck: bool                 # 有任务超过 entry["max_run_minutes"]（llm 恒为 False）
    view: dict                  # 控制台 Running* 视图，键 = contract.Running* 去掉 kind（= VIEW_KEYS[kind]）

class DeterministicFailure(RuntimeError): ...   # 重启也不会好；message 写明收到什么、期望什么

class Engine:                   # ENGINES = {"llm": VllmEngine, "image": ComfyEngine}；每次部署新建一个：ENGINES[kind](target)
    name: str; port: int; log_path: Path; health_path: str     # name 同时是 LogSource
    def prepare(self, entry: dict, progress: Callable[..., None]) -> None
        # progress(step, fraction=None, skip_download=False)：进入 install / download / convert 时各调一次，下载中按比例再调；幂等；失败抛异常
    def start(self) -> subprocess.Popen        # 独立进程组，输出写 log_path
    def healthy(self) -> bool
    def smoke(self) -> None                    # 通过即返回；失败抛 DeterministicFailure；VllmEngine 为空操作
    def measure(self) -> Measure               # 任何异常 = 未在服务
    def stop(self) -> None                     # SIGTERM 进程组 → 最多等 30 秒 → SIGKILL → 等退出；ComfyEngine 另删 io_directory(id)
```
条目缺键、类型不对：所有读取经一个 `need(entry, "files", …)`，缺了抛 `DeterministicFailure("条目缺少 files[0].sha256")`（完整结构校验只在 `catalog.py`，VM 只保证「缺了就大声失败」）。

### 5.3 vLLM 搬迁对照（行为不变）
| 现在（serve.py） | 变成 |
|---|---|
| 89-94 安装 + 下载 | `VllmEngine.prepare`（`install` → `download`；路径改为 `/content/store/<id>/model`；`progress` = 已落盘字节 / `weights_gib`，上限 1；模型已在则 `skip_download`）。仍用系统 Python 与系统 `hf`（基础方案原样） |
| 50-69 `start_vllm` | `VllmEngine.start`（参数、`--served-model-name`、`VLLM_ALLOW_LONG_MAX_MODEL_LEN` 不变；`PORT` / `CONTEXT` 来自 `Target`）。原来的 `load` 步骤改名 `start` |
| 33-37 `healthy` | `VllmEngine.healthy`（`/health`） |
| 72-82 `metric` + `status_line` | `VllmEngine.measure`（`busy = running+waiting>0`，`activity = (prompt, generation 计数)`，`view = {requests_running, requests_waiting, kv_usage, prefix_hit}`；缺指标 = 抛错）+ `describe` 文本 |
| 95-103 等健康、30 分钟截止 | 骨架（两个引擎共用） |
| 112-128 心跳线程 | 骨架，原样 |
| 基础方案的「架构与条目一致」校验 | 留在 `prepare`；不一致 = `DeterministicFailure`（属「条目结构」） |
| （新）`smoke()` | 空操作：llm 的就绪判定同原方案，切换到 llm 也不加冒烟（14-12） |

### 5.4 ComfyUI 引擎步骤
| # | 阶段（`phase`） | 做什么 | 失败类别 / 说明 |
|---|---|---|---|
| 1 | 开头 | `make_room`：`shutil.disk_usage("/content").free` 与 `entry.disk_gib − 本条目目录已占` 比；不够 → 逐个删 `/content/store/<别的 id>`（每个记一行日志）；仍不够 | 仍不够 → 确定性，写明需要 / 可用 GiB |
| 2 | install | `pip install -q -U uv`（只装工具）；ComfyUI：`git init` + `git fetch --depth 1 origin <ref>` + `git checkout --detach FETCH_HEAD`，核 `rev-parse HEAD == ref`；`uv venv --python <python>`；`uv pip install --python <venv> --extra-index-url <torch.index> torch==<v> torchvision torchaudio`；再 `-r requirements.txt`；最后 `uv pip install --python <venv> "huggingface_hub[hf_xet]" "gguf==0.19.0"`（**进 venv，不进系统 Python**）。已装且 `/content/comfy-install.json` 的 `{ref, python, torch}` 一致 → 跳过 | 命令失败 = 暂时性。**命令未在 Colab 实测**（11-11） |
| 3 | install（续） | **GPU 核对**：`<venv>/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"`；版本须以 `<v>` 开头，`is_available()` 须为真且设备数 ≥ 1；否则读 `nvidia-smi` 表头的「CUDA Version」 | 版本被依赖文件改了 / GPU 不可用 = **确定性**：「torch 看不到 GPU：torch X（CUDA Y），驱动支持的 CUDA 版本 Z（或：nvidia-smi 不可用）；请换 models.json 里的 torch.index」。GPU 可用但 comfy_kitchen 走慢路径（步骤 8）只告警 |
| 4 | download | 对每个 `files[]`：目标已在 `models/<target>` 且大小等于 `bytes` → 跳过（最终路径只由校验后的 `os.replace` 产生，存在即已校验）；全部跳过 → `progress(..., skip_download=True)`；否则 `<venv>/bin/hf download <repo> <path> --revision <rev> --local-dir <store>/dl/<repo>`，期间每 5 秒按「store 下所有文件字节和 / 条目总字节」上报 `progress`；核 sha256；`os.replace` 进 `models/<target>`。`convert[]` 的产物已在且大小对 → 其 `source` 不再下载 | sha256 不符 = **确定性**（删文件，写期望 / 实际）；下载命令失败 = 暂时性 |
| 5 | convert | 转换（5.5）：`source` 来自 `files[]`（按 `role`）；产物先写 `.part`，核 `bytes` 与 sha256 == `convert[].sha256`，通过才 `os.replace`，然后删 GGUF。产物已在则瞬间过 | 不符 = **确定性** |
| 6 | start | 先建 `user_directory(id)`、`io_directory(id)/input`、`io_directory(id)/output`；`Popen([venv/python, "main.py", "--listen","127.0.0.1","--port","8288","--user-directory",user_directory(id),"--models-directory","<store>/models","--input-directory",<io>/input,"--output-directory",<io>/output,"--disable-auto-launch"], cwd=/content/ComfyUI, stdout=comfyui.log, stderr=STDOUT, start_new_session=True, env+PYTHONUNBUFFERED=1)` | 进程退出 = 暂时性（读日志末尾） |
| 7 | start（续） | `healthy()`：`GET /system_stats` 200。截止 = 本次部署开始 +30 分钟（骨架） | 超时 = 暂时性 |
| 8 | start（续） | 计算后端：读 `comfyui.log` 里 `Found comfy_kitchen backend <名>: {…}` 行（去 ANSI，`ast.literal_eval`），按 `["ascend","cuda","triton","eager"]` 取第一个 `available ∧ ¬disabled` → 状态文件 `compute_backend`；非 cuda → `say` 警告「int8 层走慢路径」 | **不失败**；读不到 → `null` + 警告 |
| 9 | smoke | `smoke()`：`POST /prompt`（`smoke_prompt(entry)`、自己生成的 `prompt_id`）→ 每 2 秒查 `/api/jobs/<id>` → `completed` 且 `outputs_count ≥ 1`，超时 `smoke.timeout_s`；成功后删 `io_directory(id)/output/consolesmoke_*` | failed / cancelled / 超时 / HTTP 400 = **确定性**，message 带 `execution_error` 的节点、类型、原文，或 `node_errors` 摘要 |
| 10 | ready 后 | `measure()`：一次 `GET /api/jobs`（不加过滤）。busy = 有 `in_progress`/`pending`；activity = `(len(jobs), 已结束数)`；images_done = `completed` 且 `preview_output.filename` 不以 `SMOKE_PREFIX` 开头的个数；stuck = 某 `in_progress` 的 id 首次被观察到后超过 `max_run_minutes`（见 11-1，维护 `id → 首次观察时刻`，不在运行列表的 id 即清掉） | 不可达、JSON 不对 = 抛错 = 未在服务 |
| 11 | 切换 / 停止 | `stop()` 杀进程组，并**删 `io_directory(id)`**（切走后 4K 图不再越积越多）；磁盘上的条目目录保留 | — |

### 5.5 GGUF → safetensors（确定性规格，产物哈希依赖它）
- 输入：GGUF v3，所有张量必须是 BF16（别的类型 → `DeterministicFailure("不支持的张量类型 …")`），不允许重名。
- **索引**：`read_gguf_index(venv_python, path, runner=subprocess.run)` 在 venv 解释器里跑 `GGUF_INDEX_SCRIPT`（5 行：`GGUFReader(path)` → 打印 JSON 数组，每项 `{name, type, shape(GGML 维度), n_bytes, offset(绝对偏移)}`）。内核里不 import gguf。
- 输出布局（固定）：8 字节小端头长 + 头 JSON（`json.dumps(…, separators=(",",":"))`；键序：先 `__metadata__={"format":"pt"}`，其后张量按名字排序；形状 = GGML 维度反转；每项 `{"dtype":"BF16","shape":[…],"data_offsets":[a,b]}`）+ 空格补到 8 的倍数；数据按同一顺序，用标准库按（偏移，字节数）从 GGUF 逐张量原样拷到产物（8 MiB 一块）。**不融合**。
- 拆成纯函数 `plan_safetensors(index) → (头字节, 写入顺序)`、`write_safetensors(out, 头字节, 数据块迭代器)` 和索引胶水。离线转换与 VM 用同一份代码。
- 预先算出：297 个张量，头 35,104 B，产物 14,230,284,584 B。sha256 在离线步骤得到。
- 正确性不能只靠「同一份代码算两遍哈希一致」（那只证明可复现）：交叉核对用 `tests/real/test_real_convert.py`（第 8 节）。

### 5.6 骨架新增
- **Target**：`target_from_env(os.environ)` 与 `target_from_switch(text)` 共用一个校验函数；解析失败 = `DeterministicFailure`。
- **步骤与状态**：`run_target` 按 `step_sequence(entry, switching)` 依次把 `phase` 写进状态文件；`prepare` 的 `progress` 回调推进 install / download / convert；`start()` 前写 `start`，`smoke()` 前写 `smoke`（llm 没有 `smoke` 步骤）；就绪写 `ready`。`skip_download` 与 `progress` 同写。
- **切换（含 B4）**：serving 与 failed-wait 循环以 5 秒为步长（`SWITCH_POLL_S`）查切换文件，每 60 秒测量一次。消费顺序：读 → 校验 → 若 `deployment_id` 等于当前目标则删文件、记日志、返回（忽略）→ **先写状态（新 `deployment_id`、`kind`、`phase=stop`）** → 再删文件 → `engine.stop()` → 重置空闲计时 → `run_target(新 Target)`。
- **确定性失败**：状态文件**立即**写 `phase=failed, deterministic=true, error=…, release_reason="deterministic"`（不等看门狗 15 秒周期）；N>0 → 等 `DETERMINISTIC_RELEASE_GRACE_S=30` 再走原有释放（停引擎、`unassign()`、60 秒重试）；N=0 → failed-wait（仍会消费重启 / 切换文件）。
- **存储**：`/content/store/<entry.id>/{model|models, dl}`；共享的只有 `/content/ComfyUI` 与 `/content/comfy-venv`（`comfy-install.json` 记 `{ref, python, torch}`，不一致就重建并记日志）。
- **进度**：`prepare` 内下载子进程用 `Popen` + 5 秒轮询，上报 `progress`；看门狗每 15 秒把它写进状态文件。
- **空闲**：`measure()` 返回 `stuck` 时与报错同等处理（未在服务）；`decide()` 本身不变。

## 6. `models.json` 真实生图条目

数据来源：HF API `?blobs=true`（2026-11-19 取）。`revision` = 各仓库当时的 `sha`；`sha256` = `siblings[].lfs.sha256`；`bytes` = `siblings[].size`。三个仓库均公开、未门控。`convert[0].bytes` 由头信息算出，`sha256` 待步骤 Δ3。llm 条目只需加 `kind: "llm"` 与 `disk_gib`（估 45，含 vLLM 安装）。

```json
{
 "kind": "image",
 "id": "qwen-image-2.1-uc",
 "name": "Qwen-Image 2.1 无审查完整版",
 "repo": "0xSojalSec/Qwen-Image-2.1-Uncensored-HF",
 "summary": "多参考图编辑（最多 10 张）· 原生 2K · 带 4K 放大",
 "comfyui": {"repo": "Comfy-Org/ComfyUI", "ref": "0b05cd8a3683cbf0c291b1472bb8b64da41de9ae"},
 "python": "3.14",
 "torch": {"version": "2.14.1", "index": "https://download.pytorch.org/whl/cu130"},
 "files": [
  {"role": "unet_gguf", "repo": "0xSojalSec/Qwen-Image-2.1-Uncensored-HF", "revision": "d94be5d7a09b47b0211b03d0f23d20bc18203358",
   "path": "qwen-image-2.1-UC-BF16.gguf", "sha256": "f151c683a8aed4b310777017ebbbe3f2180f1180f7867115171adb7d50b0762a", "bytes": 14230272800,
   "target": "gguf_src/qwen-image-2.1-UC-BF16.gguf"},
  {"role": "clip", "repo": "Comfy-Org/Qwen-Image-2.1", "revision": "aacf31a6d48e707f352ecba714cee0680da3479b",
   "path": "text_encoders/qwen3vl_8b_bf16.safetensors", "sha256": "68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9", "bytes": 17534334616,
   "target": "text_encoders/qwen3vl_8b_bf16.safetensors"},
  {"role": "vae", "repo": "Comfy-Org/Qwen-Image-2.1", "revision": "aacf31a6d48e707f352ecba714cee0680da3479b",
   "path": "vae/qwen_image_2.1_vae_bf16.safetensors", "sha256": "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9", "bytes": 675509688,
   "target": "vae/qwen_image_2.1_vae_bf16.safetensors"},
  {"role": "pe_t2i", "repo": "Comfy-Org/Qwen-Image-2.1", "revision": "aacf31a6d48e707f352ecba714cee0680da3479b",
   "path": "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors", "sha256": "9182abae56fe05459840a86d22abd21f972061c92fce032630af680c8c5178d3", "bytes": 9471072252,
   "target": "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors"},
  {"role": "pe_i2i", "repo": "Comfy-Org/Qwen-Image-2.1", "revision": "aacf31a6d48e707f352ecba714cee0680da3479b",
   "path": "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors", "sha256": "32707d01b427e488af252b95c551989aad59f9fec611a694f5db6bde7f0f1f6c", "bytes": 9471072252,
   "target": "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors"},
  {"role": "upscale_unet", "repo": "Comfy-Org/SeedVR2", "revision": "df48879708206a403d2a61acd55578c2e80fd233",
   "path": "diffusion_models/seedvr2_3b_int8_convrot.safetensors", "sha256": "c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157", "bytes": 3458259704,
   "target": "diffusion_models/seedvr2_3b_int8_convrot.safetensors"},
  {"role": "upscale_vae", "repo": "Comfy-Org/SeedVR2", "revision": "df48879708206a403d2a61acd55578c2e80fd233",
   "path": "vae/seedvr2_ema_vae_fp16.safetensors", "sha256": "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1", "bytes": 501324814,
   "target": "vae/seedvr2_ema_vae_fp16.safetensors"}
 ],
 "convert": [
  {"source": "unet_gguf", "target": "diffusion_models/qwen-image-2.1-UC-BF16.safetensors",
   "sha256": "<待本机离线转换后填入（Δ3）>", "bytes": 14230284584}
 ],
 "smoke": {"timeout_s": 900, "graph": { …见下… }},
 "max_run_minutes": 60,
 "vram_gib": 60,
 "disk_gib": 72
}
```
- 下载共 55,341,846,126 B（55.34 GB = 51.54 GiB；基础 51.38 GB + SeedVR2 3.96 GB）；稳态占 51.54 GiB（GGUF 转换后删）；转换时 GGUF 与产物并存的峰值 64.79 GiB，加 venv（本机实测 4.5 GiB）与检出 ≈ 69.5 GiB → `disk_gib=72`（初值，真机回填）。`vram_gib=60` 沿用模板的估算（真机回填）。
- `torch` 只钉 `version` + `index`；torchvision、torchaudio 由 uv 在同一索引按 torch 解出（本机是 0.29.1 / 2.11.0）。**`index` 的初值 `cu130` = 本机栈，在 gpu（语言模型）步骤记下 Colab 驱动支持的 CUDA 版本后确认或改写（Δ17）**；改成更低版本时要核对该索引上有 `torch==2.14.1`，没有就同步改版本与 `python`。
- `python: "3.14"` 按 v2「初值 = 本机栈」；备选 3.12（`comfy_kitchen` 轮子 `cp312-abi3` 起）。未在 Colab 实测（11-11）。
- `smoke.graph`（每个 `SaveImage` 的 `filename_prefix` 由 `serve.smoke_prompt` 写成 `SMOKE_PREFIX`，条目里留空）：
```json
{
 "pe_clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors", "type": "stable_diffusion", "device": "default"}},
 "pe_text": {"class_type": "TextGenerate", "inputs": {"clip": ["pe_clip", 0], "prompt": "a red apple on a wooden table", "system_prompt": "Describe the image in one short English sentence.", "max_length": 16, "sampling_mode": "off", "thinking": false, "use_default_template": true, "mtp": "auto"}},
 "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen-image-2.1-UC-BF16.safetensors", "weight_dtype": "default"}},
 "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image", "device": "default"}},
 "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
 "encode": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["clip", 0], "prompt": ["pe_text", 0], "negative_prompt": "", "vae": ["vae", 0], "resolution": 0}},
 "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
 "sample": {"class_type": "KSampler", "inputs": {"model": ["unet", 0], "positive": ["encode", 0], "negative": ["encode", 1], "latent_image": ["latent", 0], "seed": 1, "steps": 2, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
 "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
 "up_vae": {"class_type": "VAELoader", "inputs": {"vae_name": "seedvr2_ema_vae_fp16.safetensors"}},
 "up_unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "seedvr2_3b_int8_convrot.safetensors", "weight_dtype": "default"}},
 "up_resize": {"class_type": "ResizeImageMaskNode", "inputs": {"input": ["decode", 0], "resize_type": "scale longer dimension", "resize_type.longer_size": 1024, "scale_method": "lanczos"}},
 "up_pre": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["up_resize", 0]}},
 "up_enc": {"class_type": "VAEEncodeTiled", "inputs": {"pixels": ["up_pre", 0], "vae": ["up_vae", 0], "tile_size": 512, "overlap": 128, "temporal_size": 4096, "temporal_overlap": 8}},
 "up_cond": {"class_type": "SeedVR2Conditioning", "inputs": {"model": ["up_unet", 0], "vae_conditioning": ["up_enc", 0]}},
 "up_sample": {"class_type": "KSampler", "inputs": {"model": ["up_unet", 0], "positive": ["up_cond", 0], "negative": ["up_cond", 1], "latent_image": ["up_enc", 0], "seed": 1, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
 "up_dec": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["up_sample", 0], "vae": ["up_vae", 0], "tile_size": 512, "overlap": 128, "temporal_size": 4096, "temporal_overlap": 8}},
 "up_post": {"class_type": "SeedVR2PostProcessing", "inputs": {"images": ["up_dec", 0], "original_resized_images": ["up_resize", 0], "color_correction_method": "none"}},
 "save": {"class_type": "SaveImage", "inputs": {"images": ["up_post", 0], "filename_prefix": ""}}
}
```
`catalog.py` 额外核对：图里每个加载节点的文件名（`unet_name`、`clip_name`、`vae_name`）必须等于某个 `files[].target` 或 `convert[].target` 的文件名，防止改了文件名而冒烟图没改。

## 7. 逐 S 项改动

| S 项 | 文件 | 改动 | 新复用 / 依赖 | 读者 |
|---|---|---|---|---|
| S0 闸门 | `scripts/gate/runner.py`、`tests/fixtures/business.py`、`scripts/gate/ui_fixtures.py` | 审计钩子的禁用端口 = `{Config.console_port, serve.PORT_BY_KIND 的各端口, 18288}`（18288 是 image-api 假远端端口，闸门里命名常量）；**代码里没有 8765 字面量**，覆盖基础方案 S0 的「8000 或 8765」；夹具：生图条目取自真实 `models.json`（同源）、假 ComfyUI（`/api/jobs`、`/prompt`、`/view`、`/system_stats`，stdlib `ThreadingHTTPServer`）、切换文件样例、真实 kitchen 日志行；UI 夹具加 image / 切换 / 失败三类状态 | — | 全部单测、F3 |
| S1 契约 / 配置 | `console/contract.py` | 4.1 全部 | pydantic（既有） | S3、S12–S15、F1/F2、夹具；image-api（只读摘要） |
| | `console/config.py` | `console_port` 默认 **8766**（唯一定义处）、`console_url` 由它推出；加 `imageapi_url`（默认 `http://127.0.0.1:8190`）；删 `api_port` | — | S0、S12、S14、S15、S17 |
| S2 VM | `serve.py` | 第 5 节：骨架增量 + `Engine` + `VllmEngine` + `ComfyEngine` + 转换 + 冒烟 + 存储 + 步骤序列 + GPU 核对 | `hf`、`uv`、`gguf==0.19.0`（venv 内）、ComfyUI HTTP | 控制台经 `vm.py` 取常量与函数 |
| S3 目录 | `models.json` | 每个条目加 `kind`、`disk_gib`；新增生图条目（第 6 节） | HF API 数据 | catalog |
| | `console/catalog.py` | `load()` 按 `kind` 分派校验；生图规则：`comfyui.ref` 40 位十六进制、`python`、`torch{version,index}`、`files[]`（`role` 唯一、`sha256` 64 位十六进制、`revision` 40 位、`bytes>0`、`target` 相对且无 `..`）、`convert[].source` 指向存在的 `role` 且 `sha256` 合法（**占位符不通过**）、`smoke.graph` 含 `SaveImage` 且加载节点文件名与 targets 一致、`max_run_minutes`/`vram_gib`/`disk_gib` 为正；派生 `weights_gib`、`need_gib`；`fit(entry, gpu_vram)`；`snapshot(id)` | — | S12、S14 |
| S6 ssh_link | `console/ssh_link.py` | `ensure_master()`：`-O check` 通过就接管；`ensure_forward(port)`：端口无人 → `-O forward`，端口属于本主连接 → 视为已有，别人 → `port_busy`；`cancel_forward(port)`（`-O cancel -L`） | OpenSSH `-O` | S12 |
| S7 vm | `console/vm.py` | 加载 `serve.py`（`importlib` 按路径，唯一入口）；`probe` 解析新状态键（`VmStatus`，未知键报错）并同时回报切换文件是否在；`read_log(source)` 支持 `comfyui` 且文件变小从 0 重读；`write_switch(target)`；`delete_smoke_outputs(deployment_id)`（`find <io_directory(id)>/output -maxdepth 1 -type f -name 'consolesmoke_*' -delete`，参数 `shlex.quote`） | 既有主连接 | S12、S13 |
| S10 | `console/apitest.py` | `run_image_smoke(base_url, prompt, timeout_s)`（POST /prompt → 轮询 `/api/jobs/<id>` → `/view` → PNG 头取宽高 → 返回宽、高、秒）；`image_jobs_active(base_url) → (运行, 排队)`；`comfy_argv(base_url)`；PNG 头解析 | stdlib `urllib` | S12、S14 |
| | `console/logbook.py` | 入库前去 ANSI 与 `\r` 覆盖帧（对所有来源统一） | — | 日志面板 |
| S12 deploy | `console/deploy.py` | `start`：生成 `deployment_id`、env 按类型、意图加 `deployment_id`；**`switch(confirm)`** 新状态转移（1.3；含只改上下文：端口不变不动转发）；`stop(confirm)`；就绪后 `ensure_master` + `ensure_forward(serve.PORT_BY_KIND[kind])`；身份核对按类型；确定性失败：记原因、通知；恢复：意图为 switching 且 VM 仍报旧 id 且切换文件不在 → 重写（电平触发，崩溃安全）；VM 已报新 id 不重写 | S6、S7、S10 | S13、S14 |
| S13 monitor | `console/monitor.py` | 只采信 `deployment_id` 与意图相等的状态（切换请求发出后、VM 确认前显示第一步 `stop`）；`phase` ↔ `deploying.step`、`skip_download`、`progress`；`running` 视图按类型；`stuck` → idle.kind=not_serving；`compute_backend`；VM 的 `deterministic` → 告警 `retryable=false` + 通知；看到 `release_reason` 时记下原因，会话消失后显示在「已结束」里 | S7 | S14 |
| S14 门面 | `console/app.py` | 状态视图按类型（模型分组、`fit`、`switch{allowed,reason}`、`access`、`deploying.steps`）；选择规则（running 时 `model`/`context`/`idle` 可改）；`switch`、`stop(confirm)`；`test()` 按类型（image：`vm.serve.smoke_prompt(entry)` → `apitest.run_image_smoke` → 成功后 `vm.delete_smoke_outputs(id)`）；`deployment_summary()` 调 `summary.py` | S12、`summary.py` | S15 |
| | `console/summary.py`（新） | 4.2 映射表与步骤文案：`summarize(deployment, console_url, user_directory)`、`step_label`；`user_directory` 由 `app.py` 用 `vm.serve.user_directory(id)` 算好传入（summary 不依赖 serve）；`message` 非空由契约校验兜底 | — | S14 |
| S15 入口 | `console/server.py` | 路由 `GET /api/deployment/summary`、`POST /api/deployment/switch`；`stop` 接 `ConfirmBody`；`409 confirm_required` 映射 | route-mount 三件套（处理器、注册、挂载测试） | F2、image-api |
| | `console/__main__.py` | `--print-url`（打印 `Config.console_url`）、`--running`（pid 文件 + 命令行校验，**只认自己的进程，不看端口**）；启动时端口被占 → 退出码 1 并写明端口与（能识别时）占用者的 pid / 命令行；已有自己的实例 → 打印地址、退出 0 | `procs`（S10） | S17 |
| S17 入口(bash) | `qwen.sh` | 地址取 `"$PY" -m console --print-url`（脚本里没有端口字面量）；「已在运行」= `--running`；未运行 → 后台起 `-m console`，循环检查进程仍活着且 `/api/ping` 通；进程提前退出（端口被占）→ 打印日志末尾的明确原因、退出 1，**不把外来监听者当成已运行**。其余按基础方案（`claude`、`quit`） | S15 的 `--print-url` / `--running` | 用户 |
| F1 | `console/web/index.html` | 按 `console-img-a.html`，改两处：去掉「放大到 4K」；running 时模型清单与上下文都可选，选中另一个条目（或同一 llm 条目换上下文）时「停止并释放」旁出现「切换到此模型」，附「不释放机器，约 1–3 分钟」。另：子步骤清单按 `deploying.steps` 渲染（stop / install / download / convert / start / smoke，当前步骤高亮，download 带进度，`skip_download` 时显示「已有，跳过」）；运行页加一行「**计算后端**」（`compute_backend`，模板未画，小幅增补）；**失败卡按空闲分钟 N 区分文案**：N>0 =「部署失败：<原因>。约 30 秒后机器自动释放」，N=0 =「部署失败：<原因>。空闲自动释放已关闭，**不会**自动释放，仍在计费；请停止并释放或切换」；确认对话框；按类型的大小（取自 `weights_gib`，不写死「约 50 GB」）；「会话已结束」里的原因；`retryable=false` 时禁用「重启」 | 模板 CSS 变量 | — |
| F2 | `console/web/app.js` | 展示类型 = 非 idle 时取 `deployment.kind`，否则取所选模型的类型（纯 UI 推导）；`409 confirm_required` → 弹确认 → 带 `confirm:true` 重发；按类型渲染运行视图、接入卡、测试结果；步骤文案全部来自后端 `steps[].label` | 契约 JSON 原样 | — |
| F3 | `tests/fixtures/states/*.json`、`.pp/tmp/ui/` 截图 | 加 `image_idle`、`image_deploying_download`、`image_deploying_convert`、`image_switching_from_llm`（第一步 stop）、`image_switching_skip_download`、`llm_switching_context_only`（stop → install → download（跳过）→ start，无 smoke）、`image_running`（计算后端行、测试结果）、`image_failed_auto_release`（N=15）、`image_failed_no_release`（N=0）、`image_nofit`（A100 显存不足） | S0 夹具生成器 | — |
| S16 真机 | `tests/real/test_real_{cpu,gpu}.py`；新增 `tests/real/test_real_comfy_local.py`、`tests/real/test_real_convert.py` | 第 8 节 | — | — |
| S18 | `README.md` | 生图部署、同机切换、磁盘、**确定性失败（含切换失败）N>0 时 30 秒后释放整台机器，原来能用的模型也一起没了；N=0 不释放**、「空闲设为关闭时失败后也不自动释放」、控制台端口 8766、Colab 条款提醒 | — | — |
| 无改动 | S4 `colab_lib`、S5 `colab_cmd`（`start_exec(env)` 通用）、S8 `oauth`、S9 `store`、S11 `accounts` | — | — | — |

## 8. 测试计划（stdlib unittest；每个行为只在所属层测一次；全是新增行为，现有测试覆盖不到）

**单元（新增 59 条；文件按 `tests/test_<模块>.py`）**
| 层 / 文件 | 测试（行为） | 变异点（证明一次） |
|---|---|---|
| `test_serve`（21） | 按 `entry.kind` 选引擎，未知 kind 失败 | 把映射写错 → 红 |
| | env 与切换文件共用校验：llm 缺 `QWEN_CONTEXT`、条目缺键 → `DeterministicFailure` 点名字段 | 切换文件路径绕过校验 → 红 |
| | **步骤序列**（B3）：`step_sequence` 四种组合（image / llm × 部署 / 切换）；llm 序列无 `smoke`，切换的最前面是 `stop`，没有 `convert[]` 的 image 条目无 `convert`；`STEPS`、`PHASES` == `contract.DeployStep`、`VmPhase`；`prepare` 在文件齐全时上报 `skip_download` | llm 序列加上 smoke → 红 |
| | `make_room`：够就不删；不够只删**别的**条目目录并记日志；仍不够 → 确定性且写需要 / 可用 | 把当前条目也删 → 红 |
| | `ensure_file`：已在且大小对 → 跳过；用 venv 的 `hf`；下载后哈希对才 `os.replace`；哈希不符 → 确定性且不留在最终路径 | 先 replace 后校验 → 红 |
| | `plan_safetensors`：小例的头字节逐字节等于手算黄金值（排序、形状反转、偏移、补齐） | 去掉排序 → 红 |
| | 转换：索引胶水（注入 runner）→ 数据逐张量原样写入；非 BF16 → 确定性；产物哈希不符 → 确定性且 `.part` 被删 | 改写入顺序 → 红 |
| | 下载进度 = 目录字节和 / 条目总字节（含 `.incomplete`，上限 1） | 只数最终文件 → 红 |
| | `ComfyEngine.measure`（假 `/api/jobs`）：busy、pending、activity（创建 / 完成都变）、`images_done` 排除 smoke 前缀与失败 / 取消 | 把 smoke 算进去 → 红 |
| | stuck 靠观察（注入时钟）：超 `max_run_minutes` 才 True；任务消失清记录 | 用 `create_time` 判 → 红 |
| | measure 不可达 / JSON 不对 → 抛错 | 吞异常 → 红 |
| | `smoke`：completed 通过；failed 带节点与原文；超时；HTTP 400 带 `node_errors` | 失败当通过 → 红 |
| | `smoke_prompt`：每个 `SaveImage` 前缀写成 `SMOKE_PREFIX`，不改原条目 | 原地改 → 红 |
| | 计算后端：真实日志行（cuda 可用 → cuda；cuda 被禁 → eager 且警告；缺行 → None 且警告） | 不去 ANSI → 红 |
| | **装栈后 GPU 核对**（B6）：看得到 GPU → 通过；`is_available()` 为假或设备数 0 → `DeterministicFailure`，message 同时含 torch 的 CUDA 版本与 nvidia-smi 的 CUDA 版本（nvidia-smi 不可用时写明）；torch 版本被改 → 确定性 | 把 GPU 不可用当暂时性 → 红 |
| | `start` 命令行含 `--user-directory`（值 == `user_directory(id)`）、`--models-directory`、`--input-directory` / `--output-directory`（在 `io_directory(id)` 下）、端口 8288，目录已创建（注入 Popen） | 少一个参数或值与函数不一致 → 红 |
| | `view` 键 == `contract.RunningImage` 字段去掉 `kind`（`STATUS_KEYS` 同理） | 改一个键 → 红 |
| | 切换：serving 与 failed-wait 都消费文件；停旧引擎、重置空闲；llm 目标不跑 smoke | 不重置空闲 → 红 |
| | **切换竞态**（B4）：删切换文件之前，状态文件已含新 `deployment_id` 与 `phase=stop`；`deployment_id` 等于当前目标的切换文件被忽略（不停引擎、不重启） | 先删文件后写状态 → 红 |
| | 确定性失败：N>0 等 30 秒再释放且写 `release_reason`；N=0 不释放；暂时性失败不立即释放 | 去掉等待 → 红 |
| | `stop` 真起一个子进程组再停，进程消失；`ComfyEngine.stop` 同时删 `io_directory(id)` | 只杀父进程 / 不删目录 → 红 |
| `test_catalog`（5） | `kind` 缺 / 未知 → 目录错 | — |
| | 生图条目各项非法（参数化：哈希格式、重复 role / target、`convert.source` 不存在、占位 sha、缺 `disk_gib`、smoke 无 `SaveImage`、smoke 文件名对不上） | 放过占位 sha → 红 |
| | `fit`：G4 可、A100 / L4 / T4 不可；llm 的 contexts 不变 | — |
| | 派生大小：`weights_gib`、`need_gib` 来自 `files` | — |
| | 随仓库的 `models.json` 能加载（**Δ3 之前必红**，这是预期的闸） | — |
| `test_ssh_link`（3） | 已有主连接 `-O check` 通过 → 不关不重开 | 改成先关 → 红 |
| | `-O forward` / `-O cancel` 命令行带正确端口 | — |
| | 端口属自己的主连接 → 视为已有；别人 → `port_busy` | — |
| `test_vm`（4） | 状态文件新键解析（含 `skip_download`），未知键报错；回报切换文件是否在 | — |
| | `write_switch`：内容经 stdin，先临时文件后 `mv` | — |
| | `read_log(comfyui)`；文件变小从 0 重读 | — |
| | `delete_smoke_outputs(id)` 命令引用正确、路径取自 `io_directory(id)` | — |
| `test_apitest`（4） | `run_image_smoke`（假 ComfyUI）：成功返回宽、高、秒 | — |
| | `run_image_smoke`：失败带节点原文、超时；失败时不删产物（没有产物） | 失败当成功 → 红 |
| | PNG 头解析：合法 / 非 PNG | — |
| | `image_jobs_active`、`comfy_argv` 解析与异常 | — |
| `test_logbook`（1） | 去 ANSI 与 `\r` 帧（用真实日志行） | — |
| `test_deploy`（10） | `start` 按类型的 env（image 无 `QWEN_CONTEXT`，都有 `QWEN_DEPLOYMENT_ID`） | — |
| | 切换主路径：意图写入、旧端口取消、切换文件写出、VM 确认（id 相等）后新端口转发、running | 不取消旧转发 → 红 |
| | 切换前置与确认：不适配 / 与当前完全相同 / 非 running → 409；有任务未确认 → `confirm_required`；确认后通过 | — |
| | **只改上下文的切换**（14-12）：llm → llm、端口不变，不取消转发、走完回 running、`context` 更新、身份核对重做 | 当成「同目标」拒绝 → 红 |
| | 写文件失败 → 503 且意图回滚 | — |
| | **恢复竞态**（B4）：VM 仍报旧 id 且切换文件不在 → 重写；VM 已报新 id → 不再重写 | 不看 id 就重写 → 红 |
| | `stop(confirm)` 与「切换中再停止」 | — |
| | 确定性失败：记原因，会话消失后「已结束」带原因 | — |
| | 端口占用按类型（8288）；接管主连接 | — |
| | 身份核对按类型：image 的 argv 不含 `serve.user_directory(id)` → 明确报错（写明收到的 argv） | — |
| `test_monitor`（2） | 旧 `deployment_id` 的状态被忽略；`phase` → `deploying.step`；`progress`、`skip_download`、`compute_backend`、`stuck`；`running` 视图按类型；切换确认前显示第一步 `stop` | 不比 id → 红 |
| | VM 的 `deterministic` → 告警 `retryable=false` + 通知一次 | — |
| `test_summary`（1） | 参数化：phase × kind × 告警 × 切换 → state / **message 非空** / progress / gpu / deployment_id / user_directory；通路告警（仅 image 部署）→ `problem`，`api_error` / `reauth_required` / `release_failed` 不改 state；`failed` → `problem`；`online` 必带 `deployment_id`、`user_directory` | 改一条映射、让 message 为空或让 `online` 缺 `user_directory` → 红 |
| `test_app`（2） | 状态视图按类型（模型分组、`fit`、`switch`、`access`、`deploying.steps` 文案） | — |
| | 选择规则：running 时 `model`/`context` 可改、`gpu` 锁；image 给 `context` → 400 | — |
| `test_server`（2） | 新路由挂载可达（真 HTTP）：summary 200、Host 错 403；错误码映射含 `confirm_required` | 漏注册 → 404 红 |
| | `PUT /api/selection` 无 `upscale`；`POST /api/test` 联合体 | — |
| `test_main`（2） | 端口被别的进程占用 → 退出码 1，message 含端口（与能识别的占用者）；**占用者不算「已运行」** | 把占用当已运行 → 红 |
| | 单实例认自己的 pid：自己的 pid 文件 + 命令行匹配 → `--running` 为真、再启动不起第二个；陈旧 pid 文件 / pid 被别的进程复用 → 为假；`--print-url` 输出 `Config.console_url` | 只看端口 → 红 |
| `test_qwen_sh`（1） | 端口被外来监听者占用 → `qwen.sh` 退出 1 并打印明确原因，不当成已运行（旧子命令、`quit` 的既有测试照旧） | — |
| 夹具校验（1） | image / 切换 / 失败状态夹具全部过契约 | — |
| F3 UI | 十份状态的渲染截图对照模板（含失败卡两种文案、子步骤清单、计算后端行） | — |

**真实链（按需，不在隔离闸门里）**
| # | 文件 | 内容 | 花费 |
|---|---|---|---|
| R1 | `tests/real/test_real_comfy_local.py` | 本机真 ComfyUI（`QWEN_TEST_COMFYUI_DIR` 指向 `0b05cd8a` 检出，`--cpu`、临时目录、端口 18289，不用 8288 / 18288）+ 无权重小图：`healthy`、`measure`（pending / in_progress / completed / failed / cancelled 五种真实形状）、`stop`（含 `io_directory` 被删）；未设变量 → 明确 skip，不算通过 | 0 |
| R4 | `tests/real/test_real_convert.py` | 给 GGUF 路径（Δ3 已下载）：经 venv 索引胶水重转 → 与 `models.json` 的 `convert[0]` 比 bytes / sha256；与独立的 `GGUFReader` 清单比名字 / 形状；与官方头（Range）比：除 32 个 `gate_up` ↔（`gate_layer`、`proj`）外全部同名同形；抽 9 个张量与官方逐字节比 | 0（本机 14 GB 磁盘，`.pp/tmp/`） |
| R2 | `test_real_cpu.py` 增一条 | **CPU 机上 image 条目（真条目，Δ3 之后；N=15；沿用 cpu 套件的独立 config 与会话 `qwen-cputest`，目录适配放行 CPU 机器的做法同基础方案的 cpu 套件）**：`install` 真跑（uv venv py3.14、torch + 索引、requirements、`huggingface_hub` 与 `gguf` 进 venv、版本核对）→ **GPU 核对失败**（`is_available()` 为假、nvidia-smi 不可用）→ `DeterministicFailure`，message 含 torch 的 CUDA 版本 → 30 秒后自我释放 → 控制台「已结束」带原因 + 通知。同时验证：大单元投递、`--env` 传 7 KB JSON、状态文件新键（`phase` 依次 `install` → `failed`）、后台线程 `unassign()`。**控制台真起来之后（install 步骤进行中，`state=starting`、`message` 以「部署中 · 」开头），在 image-api 仓库（`~/桌面/image-api`）手动跑一次 `live_console`**：`.venv/bin/python -m pytest -m live_console tests/live_console -q`（image-api 映射 §5.4：真 `ManagerClient` 读真摘要，断言是 `ManagerSummary` 而不是 problem、`state` 在五个词里、`message` 非空），**输出原文贴进 R2 报告**；它不在任何闸门套件里，控制台没开会明确失败。同时由控制台一侧核对：`progress` ∈ [0,1] 或 null、`deployment_id` / `user_directory` 与 `/api/state` 一致；失败释放后再读一次得 `off` /「未运行」（可选）。控制台一侧只负责在 R2 期间提供运行中的控制台（`Config.console_url`）与这个时间点 | <0.5 单元 |
| R3 | `test_real_gpu.py` 增生图一段 | 见下 | 约 15 单元 |

**R3 与真机顺序**（v2.3 第 9 节第 4 点）：adopt → cpu（含 R2）→ 控制台自身启停验证 → S17 → **gpu（语言模型）**：除原有项外，顺手记 `nvidia-smi`（驱动版本、支持的 CUDA 版本）与 `df /content`（不另花钱）→ **Δ17 据此确定 / 改写生图条目的 `torch.index`**（cu130 或更低）→ **gpu（生图）**：① 部署生图条目：各步耗时（install、GPU 核对、download、哈希、convert、start、smoke）、`compute_backend`、`df /content`、显存峰值 → 回填 `vram_gib` / `disk_gib`；下载进度是否随落盘增长；② 一键测试出「出图正常 · 尺寸 · 用时」且产物被删；人眼看一张 2K 文生图和一张编辑图是否正常（防转换错误）；image-api 切 Colab 跑 10 张参考图、2K、蒙版、4K；③ 生成途中杀控制台再启动：主连接被接管、任务不中断；④ 切到语言模型：8000 可用、记切换耗时与 `df`、确认 `comfy-io-<旧 id>` 已删；切回：不重新下载（`skip_download`）；有任务时点停止 / 切换 → 弹确认；只改上下文的切换跑一次；⑤ 空闲 N=1 自我释放 → 已结束 + 花费，`colab usage` 速率 0。

**删除 / 守卫**：被删路径的测试：无（没有旧路径有测试）。新增守卫：0 条——「端口只在 `Config` / `serve.py` 定义」由结构（`ssh_link` / `apitest` 不 import serve、端口经参数传入；闸门端口表取自 `Config`）加 Δ0 的验收命令（`grep -rn 8765` 无命中）保证，行为测试（`test_deploy` 端口按类型、`test_main`）已能守住。

## 9. 子任务、归属与顺序（路径相对项目根）

| # | 基础步 | 层 | 文件 | 目的与验收（预期结果） | 负责 |
|---|---|---|---|---|---|
| Δ0 | S0 | 闸门 | `scripts/gate/runner.py`、`tests/fixtures/business.py`、`scripts/gate/ui_fixtures.py` | 端口表取自 `Config.console_port` 与 `serve.PORT_BY_KIND`，另加 18288；先写一个临时监听 `console_port` 的测试，闸门红，再删；`grep -rn 8765 console scripts tests qwen.sh` 无命中；夹具通过契约校验 | coder |
| Δ1 | S1 | 契约 | `console/contract.py`、`console/config.py` | 4.1；`console_port=8766`；契约单测（往返、判别联合、错误码映射含 `confirm_required`、`DeploymentSummary.message` 空则校验失败）绿 | coder |
| Δ2a | S2 | VM | `serve.py`（骨架 + `Engine` + `VllmEngine`，含 v2.3 骨架增量） | 5.2、5.3、5.6；`test_serve` 骨架与 vLLM 组绿，变异红 | coder |
| Δ2b | S2 | VM | `serve.py`（`ComfyEngine`、GPU 核对、转换与索引胶水、冒烟、存储、io 目录） | 5.4、5.5；`test_serve` ComfyEngine 组绿；R1 绿 | coder（与 Δ2a 同文件，顺序做） |
| Δ3 | — | 一次性数据 | `models.json`（`convert[0].sha256`） | 本机离线转换，**下载件、转换产物（合计约 28.5 GB）和临时 venv 都放 `.pp/tmp/` 下**：下载 GGUF（`hf download … --revision d94be5d7…`，核 `f151c683…`）→ 在装有 `gguf==0.19.0` 的临时 venv 里调 `serve` 的转换函数（同一份代码）→ 产物 bytes 必须是 14,230,284,584 → 取 sha256 写入 → R4 绿 → **删除 `.pp/tmp/` 下的全部临时文件** | coder |
| Δ4 | S3 | 逻辑 | `models.json`、`console/catalog.py` | 6 与 7；`test_catalog` 绿；Δ3 之后随仓库文件能加载 | coder |
| Δ5 | S6 | 逻辑 | `console/ssh_link.py` | 接管、转发、取消、端口归属；`test_ssh_link` 绿 | coder |
| Δ6 | S7 | 逻辑 | `console/vm.py` | 加载 serve、状态键、日志、切换文件、清产物；`test_vm` 绿 | coder |
| Δ7 | S10 | 逻辑 | `console/apitest.py`、`console/logbook.py` | 冒烟跑法、jobs 探测、argv、去 ANSI；`test_apitest`、`test_logbook` 绿 | coder |
| Δ8 | S12 | 业务 | `console/deploy.py` | `switch`（含只改上下文）、`stop(confirm)`、接管、按类型端口与身份核对、确定性失败、恢复竞态；`test_deploy` 绿 | coder |
| Δ9 | S13 | 业务 | `console/monitor.py` | 按 id 采信、步骤 / 进度 / `skip_download`、卡住、确定性告警；`test_monitor` 绿 | coder |
| Δ10 | S14 | 业务门面 | `console/app.py`、`console/summary.py`（新） | 状态视图、选择规则、摘要与步骤文案；`test_app`、`test_summary` 绿 | coder |
| Δ11 | S15 | 入口 | `console/server.py`、`console/__main__.py` | 新路由与错误码、`--print-url` / `--running`、端口被占明确报错；`test_server`、`test_main` 绿（真 HTTP，路由可达） | coder |
| Δ12 | F1 | UI | `console/web/index.html` | 与模板一致 + 两处改动 + 子步骤清单 + 计算后端行 + 失败卡按 N 区分；夹具渲染截图对照 | frontend |
| Δ13 | F2 | 前端业务 | `console/web/app.js` | 切换 / 确认 / 按类型渲染 / 步骤清单；夹具驱动页面与契约一致 | frontend |
| Δ14 | F3 | UI 核对 | `tests/fixtures/states/*.json`、`.pp/tmp/ui/` | 十份夹具（第 7 节 F3 行）+ 截图 | frontend |
| Δ15 | S16 | 真机 | `tests/real/test_real_comfy_local.py`、`test_real_convert.py`、`test_real_cpu.py`、`test_real_gpu.py` | 第 8 节 R1–R4 | coder |
| Δ16 | S17 | 入口(bash) | `qwen.sh` | 第 7 节 S17 行；`test_qwen_sh` 绿 | coder（基础方案位置：控制台自身启停在真机上验证通过之后） |
| Δ17 | — | 一次性数据 | `models.json`（`torch.index`、必要时 `torch.version` / `python`） | gpu（语言模型）步骤记下驱动 CUDA 版本后确认或改写；改写后 `test_catalog` 的随仓库文件加载仍绿 | coder |
| Δ18 | S18 | 文档 | `README.md` | 第 7 节 S18 行 | coder |

**并入控制台方案的执行顺序**（文件互不重叠的行才并行）：
1. S0（Δ0）→ S1（Δ1）→ **Δ2a 先落常量区**（S6 / S7 / S10 要 import）→
2. 并行：Δ2b ∥ Δ4（S3，验收等 Δ3）∥ Δ5 ∥ Δ6 ∥ Δ7 ∥ Δ12（F1）。Δ2b 完成后**立即跑 R1**。
3. Δ3（离线转换）→ 回填 `models.json` → R4 → Δ4 验收。
4. S11 → Δ8 → Δ9 → Δ10 → Δ11 + UI 夹具 → Δ13、Δ14。
5. 真机：adopt → cpu（含 R2）→ **控制台自身启停在真机上验证通过** → Δ16（S17 替换 `qwen.sh`）→ gpu 语言模型（记 `nvidia-smi`）→ **Δ17 定 `torch.index`** → gpu 生图 + 切换 + image-api（R3）→ Δ18（S18）。
6. image-api 线与 1–4 并行（契约见 4.4）；两个仓库每层各由 reviewer 审一次，最后一层最终验收（闸门跑一次 + 真实路径）。

## 10. 验收、收益与成本

**验收对照（v2.3 第 8 节）**
- 第 1 节场景 1–5：R3 逐项走通（场景 6 是 image-api 的本机后端）。
- 两个模板逐项对照（含 6.1 的两处改动与本映射的小幅增补）：F3 截图 + 夹具驱动页面。
- serve / catalog / deploy / monitor 的单元：第 8 节表；每条按 guard-effectiveness 变异一次，记录「命令、失败输出、还原后复核」。
- 隔离闸门：沿用基础方案，端口黑名单取自 `Config`。

**场景**：「当你在控制台选 G4、Qwen-Image 2.1 无审查完整版、空闲 30 分钟并点启动，系统会申请机器、装栈并确认拿得到 GPU、下载并核对约 55 GB 文件、转换 UC 权重并核产物哈希、启动 ComfyUI 并跑通冒烟图，最后你看到『运行中』、计算后端和队列；点『切换到此模型』选 Qwen3.8，同一台机器上停掉 ComfyUI、起 vLLM，1–3 分钟后 127.0.0.1:8000 可用，image-api 显示『在跑对话模型』；切回不重新下载；30 分钟没人用机器自己释放，页面显示『会话已结束』和本次花费。」

**收益与成本**（预计；依据标明）
- 收益：本机 16 GB 做不了的多参考图、完整精度、2K + 4K；对话与生图同机切换不重新排队；Colab 上自我释放（含确定性失败立即释放，少烧一次 ≈ 10 单元 / 小时）。
- 开发量（**已更正**）：Python 约 1,500 行（serve.py +480、contract +140、catalog +130、deploy +190、app +110、apitest +110、vm +70、monitor +50、ssh_link +50、summary +70、server +40、`__main__` +30、qwen.sh +15、logbook +10、config / gate +15，合计 1,510）；测试约 900 行（59 条）；页面约 220 行。依据：按本文逐项估算。上一版写的「1,250」与其分项之和（1,355）不符；v2.3 第 10 节的「+1250 / 750 / 200」应同步为「+1500 / 900 / 220」。
- 下载 / 时间（预计，依据：基础方案实测 31 GB ≈ 1.5 分钟、引擎初始化 ≈ 159 秒）：新机器 10–15 分钟（装栈 3–5、下载 55 GB 约 3、转换 1–2、启动 + 冒烟 2–4）；同机切换 1–3 分钟。
- 真机花费：CPU 套件 <0.5（含 R2）；GPU 语言模型 3–5；GPU 生图 + 切换约 15；合计约 20 单元，与 v2.3 一致。

## 11. 与逻辑方案不符或没定的地方（均已由 v2.2 / v2.3 定案）

| # | 发现与证据 | 本映射的处理 | 定案 |
|---|---|---|---|
| 1 | **运行中的任务没有开始时间**：`/api/jobs` 的 queue 项只有 `create_time`（入队时刻，含排队等待），无 `execution_start_time`（实测；`CU/comfy_execution/jobs.py:186-202`）。「同一任务运行超过 60 分钟」按字面做不到 | 引擎记「某 `in_progress` id 首次被观察到的时刻」，超过 `max_run_minutes` 即 stuck；误差 ≤ 一个测量周期（60 秒）。用 `create_time` 会把排队中的任务误判成卡住 | 14-4 |
| 2 | 「不计冒烟与测试任务」没有标记机制 | 冒烟 / 测试图的 `SaveImage` 前缀固定为 `SMOKE_PREFIX=consolesmoke_`；完成任务的 `preview_output.filename` 可见（实测），失败 / 取消任务不计入 | 14-5 |
| 3 | 转换产物哈希要求转换**逐字节可复现**，v2 只写「只换容器、维度反转」 | 5.5 规定布局；保持拆开布局（不融合）。产物大小可预先算出，**sha256 只能离线得到**，所以 `models.json` 在 Δ3 前过不了校验（目录错误横幅 + 禁止启动是设计内行为） | 14-9 |
| 4 | 切换文件只写「目标条目快照与新 deployment_id」，**llm 目标还需要 `context`**；首次部署的 `deployment_id` 也要传给 serve.py | 切换文件加 `context`；env 加 `QWEN_DEPLOYMENT_ID`（仍没有 `QWEN_KIND`） | 14-6 |
| 5 | 确定性失败后立即 `unassign()`，状态文件和日志随机器消失，控制台读不到原因 | 释放前等 30 秒；状态文件写 `release_reason` 与 `error`；控制台 5 秒一次探测（R2 真机确认读得到） | 14-7 |
| 6 | 「磁盘不够时先删非当前条目的文件」没说怎么知道文件归谁 | 每条目一个目录（`/content/store/<id>/`）+ `--models-directory`；`disk_gib` 同时覆盖 venv 与转换峰值 | 14-8 |
| 7 | `disk_gib` 只列在生图条目；切换目标可能是 llm，也要查磁盘 | llm 条目也要 `disk_gib`（目录校验必填） | 14-6 |
| 8 | `ref`：6.1 写「初值 = v0.42.0」，3 节写「@0b05cd8a」。标签 `v0.42.0`（`355cd6b1`）**不是本机代码**；本机 HEAD 早于 v0.43.0 标签 6 个提交 | `ref` 钉完整提交 sha（确认是 `origin/master` 的祖先），装完核 `rev-parse HEAD` | 14-2 |
| 9 | 摘要映射没列 `failed` 与 `releasing` | `failed` → `problem`（带失败原因）；`releasing` → `off`（「正在释放」） | 14-3、6.1 |
| 10 | 控制台默认端口 8765 **本机已被别的进程监听**（`ss -ltn`；GET 无响应）；8766 空闲 | 端口改 8766，只在 `Config.console_port`；被占 = `__main__` 明确报错；单实例认自己的 pid（S15 / S17 与测试） | 14-1 |
| 11 | 安装命令与 Python 版本未在 Colab 验证：`uv pip install --extra-index-url …`（nvidia 运行库来自哪个索引）、`--python 3.14` 的托管构建、`comfy_kitchen` 轮子 `cp312-abi3` | R2 在 CPU 机上真跑安装步骤；失败时备选 3.12 与 `--index-strategy unsafe-best-match`；GPU 能否使用由装栈后的 GPU 核对与 Δ17 确定 | 真机确认（9-4、11） |
| 12 | 「实际使用的计算后端」没说来源 | 来源 = ComfyUI 启动日志的 `Found comfy_kitchen backend` 行 + 注册表优先级（`CU/comfy/quant_ops.py:43`、`registry.py:25`）；记录并警告，不失败（6.2-1） | 采用 |
| 13 | 「下载进度 = 已落盘字节 / 总字节」：`hf_xet` 下载时 `.incomplete` 文件是否随落盘增长未验证 | 先数目录里所有文件字节（含 `.incomplete`）；R3-① 看是否增长，不增长则退回「已完成文件字节」（7 个文件，粒度粗但真实） | 真机确认 |
| 14 | 一键测试要「显示尺寸」：`/api/jobs` 的 `preview_output.metadata` 带宽高（实测 v0.42.0），但不是文档化字段 | 以 `GET /view` + PNG 头为准（同时证明产物能经隧道取回） | 采用 |
| 15 | 摘要字段的可空性与 `message` 文案（image-api 映射 §3.5 要求 `message` 为必填字符串，§8-4 指出 GPU 信息丢失） | v2.3：`message` 每种状态非空短句（契约 `min_length=1`）；`gpu`、`deployment_id`、`user_directory` 可为 None，`online` 时后两者必非空 | 14-10 |
| 16 | **（v2.3 更正）** 上一版写「`colab exec -f` 把整个文件当一个内核单元」并据此说单文件是约束 | 对 `.py` 成立，对 `.ipynb` 不成立（逐单元执行，`CC/commands/execution.py:182-194,242-270`）；单文件的理由改为可测试、可 import | 15 非阻塞 6 |
| 17 | **（v2.3 读法）** B4 写 `phase=stopping`，B3 写步骤 `stop` | 一个枚举：`VmPhase` 含 `stop`（不另设 `stopping`）；B4 的 stopping 即 `phase=stop` | 本映射的读法，请确认 |
| 18 | **（v2.3 读法）** 6.1 只列五种通路告警；`release_failed` 与 llm 部署上的通路告警没说 | 只有 image 部署上的五种告警 → `problem`；`release_failed`（通路已断）与 llm 部署上的告警不改 state，按 phase 映射 | 本映射的读法，请确认 |

其余已核对且与 v2.3 一致：`/system_stats.argv` 暴露启动参数（`CU/server.py:821`，实测）；转换产物「名字和形状与本机 UC int8 一致」（297 / 297，第 2 节）；官方 SeedVR2 蓝图用 3B int8 加分块 VAE（模板 JSON 实读）；PE 只有 `int8_convrot` / `w4a8`（HF API）；image-api 映射的文件名表与第 4.4 节一致。

## 12. 决定记录（原「待决定」，均已由 v2.2 定案；无新增待用户决定项）

1. **控制台端口 = 8766**（14-1）：只在 `Config.console_port` 定义；闸门、`qwen.sh`、README、`console_url`、image-api 默认地址都由它得出；被占 = 明确报错；单实例认自己的 pid。
2. **`comfyui.ref` = 完整提交 sha `0b05cd8a…`**（14-2）：装完核 `rev-parse HEAD`。
3. **摘要映射**（14-3、14-10、6.1）：`failed` → `problem`；`releasing` → `off`；`message` 每种状态非空短句；只有影响 8288 通路的告警才变 `problem`。
4. 方案第 12 节第 3、4 题（image-api 的 Host 检查、8288 的 DNS 重绑定暴露）属 image-api / 方案范围，与本映射无关。

## 附：复现

`.pp/tmp/imgmap/`：`*.json`（三个仓库的 HF API 原始返回、`gguf_tensors.json`、`gguf_index.json`、`ref_header.json`、`models_image_entry_v2.json`、`smoke_graph.json`）；`gguf_index_script.py`（5 行索引脚本）、`imgmap_read_gguf.py`（`GGUFReader` 读稀疏文件）、`imgmap_cmp_bytes.py` / `imgmap_cmp_fuse.py`（Range 取字节对比）、`comfy_live_probe.py` / `comfy_live_jobs_probe.py`（本机 CPU 实例探测）。取头命令：`curl -sL -r 0-4194303 <resolve URL>`（GGUF）、`-r 0-65535`（官方 safetensors）。`gguf` 取自另一项目的 venv（`~/桌面/ollama-voice-input/.cache/v3-feasibility/venv-asr`，0.19.0），只读使用。

## v2.3 修订记录

相对上一版（v2.1 对齐稿）：
- **B2**：摘要 `message` 每种状态非空短句（在线 / 未运行 / 正在释放 / 在跑对话模型 / 部署中 · 步骤 / 切换中 · 步骤 / 告警原文）；`DeploymentSummary.message` 加 `min_length=1`；4.2 映射表重写；`test_summary` 断言非空。
- **非阻塞 3**：只有 image 部署上的 `forward_reconnecting`、`service_stopped`、`task_lost`、`port_busy`、`vm_unreachable` → `problem`；`failed` → `problem`；`api_error`、`reauth_required`、`release_failed` 不改 state（4.2、`test_summary`）。
- **B3**：`DeployStep` / `VmPhase` 改为 `stop / install / download / convert / start / smoke`（+ `ready / failed / releasing`），权威 `serve.STEPS` / `PHASES`，序列函数 `step_sequence(entry, switching)`（image 部署、image 切换、llm 部署、llm 切换四种；llm 无 smoke）；`skip_download` 标志；`DeployingView.steps` 与统一的步骤文案（`summary.step_label`，页面不另存表）；vLLM 的 `load` 改名 `start`；已改 `test_serve`、`test_monitor`、F3 夹具、F1。
- **B4**：VM 先写新 `deployment_id`（`phase=stop`）再删切换文件，忽略同 id 切换文件；控制台只在「VM 仍报旧 id 且文件不在」时重写；`test_serve`、`test_deploy` 各加一条。
- **B6**：装栈后核对 `torch.cuda.is_available()` 且设备数 ≥ 1，否则确定性失败（写明 nvidia-smi 与 torch 的 CUDA 版本）；`torch.index` 在 gpu（语言模型）步骤记下驱动后确认（新 Δ17）；R2 因此改为「CPU 机上装栈后 GPU 核对失败」演练。
- **非阻塞 5**：`gguf`、`huggingface_hub` 装进 ComfyUI 的 venv（不进与 vLLM 共用的系统 Python），`hf` 用 venv 里的；GGUF 解析因此改为 venv 内 5 行索引脚本（已在真实头上实跑：297 项、偏移连续）+ 内核里标准库按偏移拷贝。
- **非阻塞 4**：`--input-directory` / `--output-directory` 指向 `io_directory(id)`，`stop()` 时删；冒烟产物与 `vm.delete_smoke_outputs(id)` 改用该目录（`COMFY_ROOT` 不再对外）。
- **B7**：端口 8766 只在 `Config.console_port`，闸门端口表取自 `Config` 与 `serve.PORT_BY_KIND`，代码无 8765 字面量（Δ0 验收 grep）；S15 `__main__`（`--print-url`、`--running`、端口被占明确报错）、S17 `qwen.sh`（单实例认自己的 pid）与 `test_main`、`test_qwen_sh`；只改上下文的切换（`test_deploy`）与 llm 切换不跑冒烟（`test_serve`）；删去所有「待定」，第 11 节标定案、第 12 节改为决定记录。
- **非阻塞 6**：更正单文件理由（`.ipynb` 多单元也被接受；理由是可测试、可 import）。
- **非阻塞 9**：R2 里控制台真起来后（install 步骤进行中），在 image-api 仓库手动跑一次 `live_console`（`.venv/bin/python -m pytest -m live_console tests/live_console -q`），输出贴进 R2 报告；它不在任何闸门套件里（措辞与 image-api 映射 §5.4、§8-6 一致，见第 8 节 R2 与 4.4）。
- **与 image-api 的协调点（两条）**：① 4.1、4.2、4.4 以及第 8 节不再有任何地方写 online / idle 的 `message` 是空串——image-api 把空 message 当「读不懂」显示成 problem（14-10），契约 `min_length=1` 在控制台这边兜底；② R2 行已加上述 `live_console` 一次。
- **非阻塞 10 / 11**：F1 失败卡按空闲分钟 N 区分文案；运行页加「计算后端」行；README 写明切换失败 N>0 会释放整机。
- **非阻塞 12**：Δ3 的下载件、转换产物和临时 venv 都放 `.pp/tmp/`，完成后全部删除。
- **数字更正**：上一版 Python「1,250」与其分项和（1,355）不符；v2.3 分项和 1,510、测试 59 条约 900 行、页面约 220 行；方案第 10 节需同步。
- **请 supervisor 确认的读法**：第 11 节第 17、18 行（`phase=stop`；只有 image 部署的通路告警才变 `problem`、`release_failed` 不改 state）。
