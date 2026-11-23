# Colab 生图 · image-api 代码映射（按逻辑方案 v2.3 · plan 模式，不写代码）

> 依据：`docs/image-plan.md` v2.3 的 6.3 / 6.4 / 6.5 / 12 / 14 / 15（相对上一版的改动见文末「v2.3 修订记录」），澄清记录 `docs/image-clarify.md`，界面验收 `design/ui-backend-a.html` 第二版（已含 4K 的两张图、`manage`、历史标记）。控制台一线见 `docs/image-plan-map-console.md`（另一位 coder），两份只在 §3.8 的契约处相接。
> 范围：只含 image-api（`~/桌面/image-api`）。没有改任何代码、没有碰本机 ComfyUI、没有跑 live 测试。
> 证据：本机当前代码的 file:line（2026-11-19 实测）。缩写：`IG/` = `packages/imagegen/src/imagegen/`；`APP/` = `src/image_api/`；`JS/` = `src/image_api/web/static/js/`；`T/` = `tests/`；`官方蓝图` = ComfyUI 自带的 SeedVR2 图片放大蓝图 `~/ComfyUI/.venv/lib/python3.14/site-packages/comfyui_workflow_templates_json/templates/utility_seedvr2_3b_int8_upscale_image.json`。
> 基线（实测）：非 live 单测 524 个全绿，live 23 个；`scripts/gate/floors.json` 的底线（unit 417 / live 18）落后于实际。ppwiki 工具没用：决策读自 image-api 的 `.pp/decisions.db`（只读），复用库读自 `.pp/wiki/assets/reusable_code/imagegen.json`。

| 任务书条目 | 在本文 |
|---|---|
| 1 接口改动（能力、配置、后端、请求、状态、拒绝码、不可用码、套件、历史、组合根） | §3.1–§3.4 |
| 2 控制台摘要客户端（层、契约、超时、失败语义、状态合成） | §3.5 |
| 3 4K（规划、SeedVR2 节点链、进度、文件名契约） | §3.6、§3.8 |
| 4 前端改动 | §4 |
| 5 测试（含 CPU 假远端） | §5 |
| 6 子任务与文件归属 | §6 |
| 7 逻辑方案里不可行 / 欠缺 / 与决策冲突 | §8（选择项在 §9） |

## 0. 结论

可行，不需要改 ComfyUI（决策 #1 不受影响）。改动落在 logic（能力 / 模型 / 清理、4K 放大操作、远端适配器）、biz（每个后端一套「套件」、4K 独立阶段、契约、状态读取的隔离）、web（Host / Origin 检查，待批准）和页面。

1. **套件**：`Bundle{backend, Limits, Availability, JobRunner}` 每后端一个，由 `factory.create_service` 装配（`IG/factory.py:19-22` 现在只接一个）。`VersionState` 与升级阻断只给本机套件；两个 `JobRunner` 各一个 worker，互不等待。
2. **能力**：`BackendCapabilities` 加 `max_edge / presets / upscale_edge / models`；产品常量改成最大值 10 / 2048；本机的 4 / 1920 / None 由 `ComfyConfig` 默认值声明 → 本机行为不变。
3. **模型**：新 `ModelId.QWEN_IMAGE_2_1_FULL` 带自己的 profile（UC bf16 DiT + qwen3vl bf16 编码器，PE / VAE 同本机）；Colab 的 `ComfyConfig` 只改 `cleanup / 限额 / models`，不再写 Qwen 文件名。
4. **4K**：不进生成图。新后端操作 `Upscaler.upscale(png, long_edge)`（LoadImage → 官方 SeedVR2 链 → Save）；`JobRunner` 在 2K 图（含蒙版贴回）入库后调用，第二张图带 `upscaled_from`；放大失败只记在放大阶段，2K 保留，任务继续；`$prev` 指 2K。
5. **适配器**：`ManagedBackend` + `ManagerClient`（核心 logic 层，通用命名；核心里没有「Colab」，也没有提示文案）读控制台摘要（默认端口 **8766**）→ 通用码 `backend_not_ready` + `manage{url,state,message,progress,gpu,hint,raw}`；在线时用摘要给的 `user_directory` **逐字**比对 `/system_stats` 的 `argv`。适配器只合成它自己的组合状态：控制台没开 / 读不懂、控制台说在线但 8288 连不上、身份不符。`hint`（如「运行 ./qwen.sh 打开控制台」）由 app 经 `RemoteSettings` 传入。
6. **状态读取的隔离（对称，一处）**：每个套件的 `Availability._fetch` 是读它状态的唯一入口；读状态 / 读版本抛出的任何 `Exception`（`UnexpectedResponse` 或别的）都变成**这个套件自己的 problem 条目**（`state=problem`、`message`「{host} 回的内容读不懂」、`raw` = 原文），不再往上抛。`/api/status` 不会因某个后端而 500，另一个套件的条目照常；在 problem 套件上生成仍走现有的可用性路径被拒（503 `backend_not_ready`）。**本机同样适用，这是对现有行为的有意改变**（现在本机回读不懂的内容会让 `/api/status` 500）；受影响的现有测试见 §5.1。远端条目保留控制台链接：`BackendSpec.manage_url`（可空，由 factory 从 `RemoteSettings.manager_url` 填，本机 None）经 `Availability` 给隔离出的条目用。
7. **状态契约**：`/api/status` 加 `backends[]`，原有顶层字段保留 = 第一个后端（派生，不是第二份数据）。理由：image-api 是对外 HTTP 接口，页面之外还有程序 / 脚本在读这些字段，不能破；现有测试不用改只是这个选择的结果。
8. **历史**：每张图记 `backend / model / upscaled_from`；页面按模板在历史里标「本机 / Colab」和「4K · 放大自 第 n 步」。
9. **规模（预计）**：非测试代码约 +1.3–1.4k 行（与 v2.3 §10 一致）；新增单测约 +80 个、live 约 +7 个；子任务 S1–S7（含 S4a / S4b）+ F1 / F2 + 闸门。
10. **待用户批准**：Host / Origin 检查（plan §12 Q3，推荐：加；S6 在批准前不开工）与 8288 的 DNS 重绑定暴露（Q4，推荐：接受；Unix 套接字备选对客户端的改动见 §3.9）。其余冲突 / 欠缺见 §8，选择项见 §9。

---

## 1. 代码里的逻辑流程（★ = 改动）

**现状**（单后端、状态单例）：
```
POST /api/plan|generate                      APP/web/routes_generate.py
 → ImageGenService.plan|generate             IG/biz/service.py:111,117   一个 Availability / Planner / JobRunner（:54-60）
 → Availability.refresh → ComfyBackend.status IG/biz/availability.py:62 → IG/logic/comfy/backend.py:64
 → Planner.plan（上限 MAX_IMAGES 4 / MAX_EDGE 1920） IG/biz/planner.py:65；IG/biz/routing.py:18-19
 → JobRunner（升级阻断 jobs.py:172）→ ComfyBackend.run（backend.py:80）
      prepare → graphs.build → 上传 → run_prompt(progress_node="sample") → history → view
      → remove_run_files（backend.py:110 ← files.py:14，只能删本机文件）
 → ImageStore.save（logic/storage.py:73）→ HistoryItem
```

**目标**：
```
POST … {★backend?, steps[].★upscale?}            ★Host / Origin 检查（APP/web/security.py，待用户批准）
 → ★ImageGenService 按 request.backend 取 Bundle（biz/service.py）；未配置的后端 → 422 invalid_request
      Bundle = {backend, Limits, Availability, JobRunner}，★由 factory 装配；VersionState / 升级阻断只在本机套件
 → ★Planner（该套件的 Limits）：模型不在 caps.models → 每步 reject model_unsupported；
      upscale 且 caps.upscale_edge 为 None → upscale_unsupported；output = 4K 尺寸，★upscaled_from = 2K 尺寸
 → ★Availability._fetch（每套件一处隔离）：读状态 / 读版本抛任何 Exception → 该套件的 problem 快照，不 500（本机同样）
      └ ★ManagedBackend.status：读控制台摘要（2 s）→ 摘要 online 才问 ComfyUI → ★用摘要的 user_directory 逐字比对 argv
        适配器只合成自己的组合状态（控制台没开 / 读不懂、说在线但端口连不上、身份不符）
      不就绪 → 通用码 backend_not_ready + 控制台（或适配器）原话；★manage{url,state,message,progress,gpu,hint,raw}
 → 该套件自己的 JobRunner（★两套件各一个 worker）
      ComfyBackend.run（★cleanup=remote：不碰本机文件系统）→（蒙版贴回）→ 存 2K 图（★记 backend、model）
      → ★放大阶段：Upscaler.upscale(png2k, 4096) → 存 4K 图（★upscaled_from）；失败只记在放大阶段，2K 保留
 → ★GET /api/status：backends[]（每个后端：状态、上限、版本、manage）
```

**走一遍场景**（plan §1 第 2–3 步：Colab 已在线，页面切到 Colab，6 张参考图，第 1 张 3000×1688，勾 4K）：
1. 页面轮询 `GET /api/status`（`JS/main.js:14` 每 10 s；后端缓存 5 s，`IG/biz/availability.py:23`）→ colab 套件 `ManagedBackend.status()`：摘要 `online`，部署 id `d7` → 查 ComfyUI（`/system_stats`、`/object_info`）→ `argv` 里 `--user-directory` 的值与摘要的 `user_directory` 逐字相同 → `online=true`，`limits={10, 2048, upscale 4096}`。
2. `POST /api/plan {backend:"colab", model:"qwen-image-2.1-full", steps:[{images:[6 个 id], upscale:"4k"}]}` → 取 colab 套件；模型在 `caps.models` ✓；6 ≤ 10；路由 REF；2K 尺寸 = `edit_size(3000×1688)` = 2048×1152（`IG/biz/routing.py:98-100`）；4K 尺寸 = `upscale_size` = 4096×2304 → 响应 `{route:"ref", output:{4096,2304}, upscaled_from:{2048,1152}, unavailable:null}`。
3. `POST /api/generate` → 先 `refresh()` 拿最新状态（`IG/biz/service.py:123-124` 的做法）→ `RunStep(upscale=True, model=FULL)` → colab 的 `JobRunner.submit` → 202。
4. runner：`ComfyBackend.run`（6 张 PNG 上传、FULL profile 的图、`run_prompt`、取图；`cleanup=remote` 直接返回）→ 2048×1152 → 存 2K 图（`backend=colab`，`model=qwen-image-2.1-full`）→ 步骤 `done`。
5. 放大阶段：`upscale.state=running` → `ManagedBackend.upscale` → `ComfyBackend.upscale`（上传 2K、官方链、`run_prompt` 三段进度、取图）→ 4096×2304 → 存 4K 图（`upscaled_from=<2K id>`）→ `upscale.state=done`，任务 `done`。
6. 若 SeedVR2 文件缺：放大前的可用性检查抛 `BackendUnavailable(missing_file)` → `upscale.state=failed` + 原文，2K 图和步骤不受影响，任务继续（`$prev` 指 2K 图）。

---

## 2. 复用与删除

### 2.1 模块（改动清单）
| 层 | 路径 | 改动 |
|---|---|---|
| logic（核心，通用命名） | `IG/logic/types.py` | `ModelId.QWEN_IMAGE_2_1_FULL`；`MODEL_LABELS`、新 `MODEL_NOTES`；`UpscaleOutput` |
| | `IG/logic/backend.py` | `BackendCapabilities` +4 字段；`UnavailableCode.NOT_READY`；`ManageInfo`；`BackendStatus` +`manage / launch_args / upscale_problem`；`ImageBackend.host`；`Upscaler` 协议；中性函数 `unavailable_status(backend, problem, manage=None)` |
| | `IG/logic/comfy/config.py` | `cleanup`、限额字段、`upscale_unet / upscale_vae`、`status_timeout_s`；`remote_config(url)`；改写「不支持远程」注释（:16-18） |
| | `IG/logic/comfy/catalog.py` | FULL profile（`:34-63` 加一支） |
| | `IG/logic/comfy/backend.py` | capabilities / models 来自 config（`:56-62`、`:73-75`、`:163`）；cleanup 策略（`:110`、`:154-159`）；`upscale()`；`_generate` 抽成两个操作共用的 `_execute`；status 超时 + `launch_args`；改写文件头（`:3-4`） |
| | `IG/logic/comfy/upscale.py`（新） | SeedVR2 放大图、进度分段 |
| | `IG/logic/comfy/availability.py` | `check_upscale`（复用 `_node_problems`） |
| | `IG/logic/comfy/events.py`、`prompt.py` | `progress_node: str` → `progress: Mapping[node, (lo, hi)]`（`events.py:21,34`；`prompt.py:23,45`） |
| | `IG/logic/comfy/manager_client.py`（新）、`managed.py`（新） | 适配器（§3.5） |
| | `IG/logic/comfy/files.py` | 只改文档（:18-19 的「see ComfyConfig.root」保留，补一句 remote 不调用） |
| | `IG/logic/storage.py` | `ImageMeta` +`backend / model / upscaled_from`（`:33-52`、`save :73-101`） |
| 组合根 | `IG/factory.py` | `RemoteSettings`；装配两个套件 |
| biz | `IG/biz/bundles.py`（新） | `BackendSpec`、`Bundle`、`build_bundle` |
| | `IG/biz/routing.py` | 产品常量改最大值；`Limits` 取自 caps；`upscale_size` |
| | `IG/biz/planner.py` | 模型 / 放大规则；`$prev` 用 2K 尺寸 |
| | `IG/biz/availability.py` | 版本 / 升级状态可为空；`info()`；放大问题；版本提示；**`_fetch` 的隔离**（§3.3） |
| | `IG/biz/jobs.py` | 每套件一个 runner；放大阶段；记 backend / model |
| | `IG/biz/service.py` | 按套件分发；`status()` 汇总 |
| | `IG/biz/models.py`、`status_models.py` | 契约（§3.4） |
| app | `APP/config.py`、`APP/cli.py` | 两个环境变量（远端 ComfyUI、控制台地址，默认 8288 / 8766）与管理方连不上时的提示文案（核心里不写）；`RemoteSettings`；`create_app(service, port)`（随 Host 检查，待批准） |
| | `APP/web/security.py`（新）、`app.py`、`errors.py` | Host / Origin（§3.7，**待用户批准**） |
| 页面 | 见 §4 | |

### 2.2 复用（已有的怎么接）
| 复用对象 | 证据 | 怎么接 |
|---|---|---|
| 可用性检查「从要跑的图里读需求」 | `IG/logic/comfy/availability.py:1-3,58-97` | `check_upscale` 直接对放大图跑同一套 `_node_problems`；`LOADER_FILES`（`:15-19`）已覆盖 `UNETLoader / VAELoader`，SeedVR2 缺文件自然报 `missing_file`，不加第二份清单 |
| `ComfyClient` / `run_prompt` / `follow` / `_saved_image` | `client.py:42-45`、`prompt.py:18-45`、`events.py:17-37`、`backend.py:180-203` | 放大操作走同一套上传 → 提交 → 跟进度 → 取图，只换图和进度分段 |
| 「全路由同一个问题」状态的构造 | `backend.py:161-164`（`_offline`） | 提升成 `logic/backend.py` 里的中性函数 `unavailable_status(backend, problem, manage=None)`：`ComfyBackend` 的离线状态、适配器的不就绪状态、biz 隔离出的 problem 状态三处共用，路由 / 模型的形状只在一处造（模型取自 `caps.models`，保持顺序） |
| `Limits.for_backend` 的启动时校验 | `routing.py:63-96` | 每套件一次；多校验 `models / presets / upscale_edge`，错了 `ValueError` 启动即失败 |
| `edit_size`、`round_to_multiple`、`scale_down` | `routing.py:98-100`、`logic/imaging.py:41,63` | 2K 尺寸规则不变；4K 尺寸不取整（§3.6） |
| 套件内串行 runner 与 `_abort` | `jobs.py:75-89`、`_abort` | 不改结构，每套件实例化一个 |
| `ImageStore` | `logic/storage.py:67-101` | 两个 runner 共用；`upload_image` 已经和 worker 并发写（`service.py:81-83`），随机后缀保证 id 唯一，不加锁 |
| 环境变量读取方式 | `APP/config.py:18-20,74-89` | 新增两个变量沿用 `*_ENV` + `*_from_env` |
| 异常中间件与契约错误体 | `APP/web/errors.py:38-72` | Host / Origin 拒绝（待批准）复用 `ErrorBody` 与 `_body`（暴露为公共函数） |
| 测试替身 | `T/unit/logic/test_comfy_backend.py:40-97`（`LocalComfy`）、`T/unit/biz/biz_fakes.py:24-79`（`FakeBackend`）、`client.py:42` 的 `transport=` 参数（`httpx.MockTransport`） | 单元测试都扩这些，不另造 |
| 真服务启动 | `T/live/test_api_live.py:54-79`（`free_port`、uvicorn 线程） | 控制台替身用标准库 `ThreadingHTTPServer`，不依赖这套 |

### 2.3 冗余与删除（旧路径被替换，同改动里删）
- `progress_node` 参数（`events.py:21`、`prompt.py:23`、`backend.py:139`）整体换成 `progress` 映射；9 处测试调用（`T/unit/logic/test_comfy_events.py:34-103`、`test_comfy_prompt.py:78`）一并改。
- `routing.py:18-19` 的 4 / 1920 产品常量 → 最大值 10 / 2048；`DEFAULT_SIZE`（`:21`）删，默认尺寸 = 第一个预设（现状两者相等，是同一个值的两份）；`Limits` 的 `max_edge / default_size / presets` 默认值（`:57-60`）改由 caps 给。
- `planner.py:106-110` 第二处「超过后端张数」检查并入 `:90-93` 那一处，统一用 `limits.max_images`、沿用旧措辞 → 本机的拒绝文案逐字不变（没有测试断言这两句，已 grep）。
- `ImageGenService.backend / .limits / ._availability / ._planner / ._jobs`（`service.py:54-60`）整体换成套件表；外部没有引用（已 grep）。
- 「不支持远程 ComfyUI」三处注释（`config.py:16-18`、`backend.py:3-4`、`reusable_code` 的 deps 文字）改写成两种清理策略的说明。
- 没有发现死代码。

### 2.4 变更面（每个被改的签名，谁在调）
| 被改 | 调用方（全部同改） |
|---|---|
| `BackendCapabilities(...)` | `backend.py:57`；`T/unit/biz/biz_fakes.py:40`、`test_biz_sizes.py:115-116` |
| `Limits.for_backend` | `service.py:55`；`test_biz_availability.py:147`、`test_biz_jobs.py:258`、`test_biz_sizes.py:112-117` |
| `Availability(...)` / `.status()` | `service.py:58,165`；`test_biz_availability.py:147` |
| `JobRunner(...)` | `service.py:60`；`test_biz_jobs.py:257` |
| `ImageGenService(...)` | `factory.py:22`；`biz_fakes.py:82-83`（`make_service`，所有 biz / web 测试经它） |
| `follow / run_prompt(progress_node=)` | `backend.py:139`；9 处测试 |
| `create_app(service)` | `APP/cli.py:59`；`T/unit/web/conftest.py:32`、`test_web_errors.py:93,120`、`T/live/test_api_live.py:65` |
| `StatusResponse` | `availability.py:126`；`routes_status.py`；`test_web_contract.py:98-102,155-167` |
| `ErrorCode` 集合 | `T/unit/web/test_web_errors.py:127-139`（逐个列出的集合） |
| `ImageBackend`（新成员 `host`） | 实现者：`ComfyBackend`、`ManagedBackend`（新）、`T/unit/biz/biz_fakes.py:24`（`FakeBackend`）；全仓只有这三个（已 grep `def capabilities`） |
| `Availability._fetch` 的异常语义（不再抛，§3.3） | 读者：`status()`、`plan()`（经 `cached()`，`service.py:113`）、`generate()`（经 `refresh()`，`:123-124`）、`JobRunner` 的 `refresh_soon`；`version_checks.py:69` 直接调 `backend.status()`、不经 `Availability`，不变；断言旧行为的测试：`test_web_errors.py` 的 `BrokenStatusBackend`（§5.1） |

### 2.5 新增（先搜过没有可复用的）
搜索：`grep -rniE "seedvr|upscale|colab|summary|console"` 过 `packages/ src/ tests/ scripts/`，只有无关命中（HTML `<summary>`、`console.log`）；复用库只有 `imagegen` 一条，没有放大 / 远端管理能力。新增项：`upscale.py`、`manager_client.py`、`managed.py`、`bundles.py`、`web/security.py`、`Upscaler` 协议、`ManageInfo`、`UpscaleOutput`、`JS/manage.js`。

---

## 3. 接口

### 3.1 logic 接口（`IG/logic/`）
| 项 | 现状 | 目标 |
|---|---|---|
| `ModelId` | 两个（`types.py:17-21`） | + `QWEN_IMAGE_2_1_FULL = "qwen-image-2.1-full"`；`MODEL_LABELS` 加「Qwen-Image 2.1 完整版」；新 `MODEL_NOTES`（`int8 / int8 / None`，模板「这台能做」一行用） |
| `BackendCapabilities` | `routes / max_images / size_multiple / max_seed`（`backend.py:33-40`） | + `max_edge: int \| None = None`、`presets: tuple[tuple[str, Size], ...] \| None = None`、`upscale_edge: int \| None = None`、`models: tuple[ModelId, ...] = (QWEN_IMAGE_2_1,)`（有序：状态里的显示顺序，第一个是默认）。`None` = 用产品值 / 不能放大 → 外部后端实现不用改 |
| `UnavailableCode` | 3 个（`backend.py:16-20`） | + `NOT_READY = "backend_not_ready"`（通用：后端在，但它的管理方说还没就绪） |
| `BackendStatus` | `backend / host / online / version / routes / models`（`backend.py:51-57`） | + `manage: ManageInfo \| None = None`；`launch_args: tuple[str, ...] \| None = None`（ComfyUI `system.argv`，`server.py:821`）；`upscale_problem: Unavailable \| None = None`（放大链的可用性，不依赖路由） |
| `ManageInfo`（新） | — | `url: str \| None, state: str, message: str, progress: float \| None, gpu: str \| None, hint: str \| None, raw: str \| None`（plan 14-13）；`state` 是管理方的词，image-api 不解释；`hint / raw` 只由适配器或隔离给；`url` 为 null = 没有管理方可去（本机的 problem 条目）；隔离出的远端条目的 `url` 取自 `BackendSpec.manage_url`（§3.3） |
| `ImageBackend`（协议） | `name`、`capabilities()`、`status()`、`run()`（`logic/backend.py:108-137`） | + `host: str`（后端在哪儿：状态读不出来时没有别处可拿，而读失败的 problem 快照要一个 `host`，§3.3）。`ComfyBackend.host` = `config.host`（`comfy/backend.py:77,164` 现在直接读它，改读属性），`ManagedBackend.host` 委托内层，`FakeBackend` 把写死的 `"fake:0"`（`biz_fakes.py:59-60`）改成属性。`status()` 的文档照旧写「读不懂才抛 `UnexpectedResponse`」，补一句：业务层把它隔离成该套件的 problem 条目（§3.3）。协议多一个成员，库外实现者要补一行（§8 #9） |
| `unavailable_status`（新函数） | `ComfyBackend._offline`（`backend.py:161-164`） | `unavailable_status(backend, problem, manage=None) -> BackendStatus`：`backend = backend.name`、`host = backend.host`、`online=False`、`version=None`、`caps.routes` 的每条路由和 `caps.models` 的每个模型都是同一个 `problem` |
| `Upscaler`（新协议） | — | `async upscale(png: bytes, long_edge: int, on_progress=None) -> UpscaleOutput`；只有 `caps.upscale_edge` 非 None 的后端实现；`build_bundle` 启动时核对「声明了就必须实现」（`isinstance(backend, Upscaler)`，不符 `ValueError`） |
| `UpscaleOutput`（新） | — | `png, width, height` |
| `StepInput` | `types.py:59-74` | **不变**（放大不进生成图） |

### 3.2 `ComfyConfig` 与 `ComfyBackend`（核心里的通用字段）
新增字段，默认值 = 本机现状：
| 字段 | 默认（本机） | 说明 |
|---|---|---|
| `cleanup: "local_files" \| "remote"` | `local_files` | `remote`：不碰本机文件系统，成功也不报 `CleanupFailed`；`root` 只在 `local_files` 与本机版本读取时用 |
| `max_images: int` / `max_edge: int` | 4 / 1920 | 声明进 caps；`ComfyBackend.__init__` 校验 `max_images ≤ graphs.MAX_ENCODER_IMAGES`（16，`graphs.py:24`） |
| `size_presets` | `None`（用产品预设） | |
| `upscale_edge: int \| None` | `None` | 非 None 才实现 `Upscaler` |
| `models: tuple[ModelId, ...]` | `(QWEN_IMAGE_2_1, FLUX3_KLEIN)` | 顺序 = 状态里的显示顺序，第一个是默认模型 |
| `upscale_unet / upscale_vae` | `seedvr2_3b_int8_convrot.safetensors` / `seedvr2_ema_vae_fp16.safetensors` | 官方蓝图用的 3B int8；7B 备选只换这个名字 |
| `status_timeout_s` | 15.0 | `status()` 总时限（v2.3 6.3「远端状态读取有总时限」）；现状一个 `http_timeout_s=60` 管全部请求（`client.py:45`），半开的转发会让 `/api/status` 卡 60 s（`availability.py:66-70` 在等它） |

`remote_config(base_url)`（`config.py` 里的函数，通用命名）= 默认值 + `cleanup="remote"`、`max_images=10`、`max_edge=2048`、2K 预设（1:1 2048² / 16:9 2048×1152 / 9:16 1152×2048，取自模板 `ui-backend-a.html:512`）、`upscale_edge=4096`、`models=(QWEN_IMAGE_2_1_FULL,)`。**不写 Qwen 文件名**：`catalog.profile_for` 的 FULL 分支自带 `unet="qwen-image-2.1-UC-BF16.safetensors"`、`clip="qwen3vl_8b_bf16.safetensors"`，其余（VAE、PE、采样）读 config，与本机相同（v2 6.3）。

`ComfyBackend`：
- `capabilities()` 由 config 生成（现在 `max_images=graphs.MAX_ENCODER_IMAGES` 写死，`backend.py:56-62`）；`status()` 的 `models` 只含 `config.models`（现在是全部 `ModelId`，`:73-75`、`:163`）；`status()` 带 `launch_args`（`system.argv` 有但不是字符串列表 → `UnexpectedResponse`，同 `_version`，`backend.py:173-177`；没有 → None）、`upscale_problem`，整体受 `status_timeout_s` 约束，超时当「连不上」处理（离线状态 + 原因，不抛）。
- `_offline` 改成调用 `logic.backend.unavailable_status(self, problem)`（见 §3.1，适配器和 biz 的隔离共用）。
- `run()`：`cleanup=="remote"` 时跳过两处 `remove_run_files`（`:110`、`:157`），其余不变；签名不变。
- `upscale(png, long_edge, on_progress)`（§3.6）：与 `run()` 共用 `_execute`（上传 → 可用性检查 → `run_prompt` → 取图 → 按 cleanup 策略清理），避免复制 `_generate` 的骨架。

### 3.3 套件与组合根
| 类 | 现状 | 目标 |
|---|---|---|
| `BackendSpec`（新，`biz/bundles.py`） | — | `id, label, backend, version: VersionReader \| None, manage_url: str \| None = None`（`version` 为 `None` = 无版本文件、无升级阻断；`manage_url` = 管理方（控制台）的地址，读状态失败的 problem 条目用它给控制台链接，本机 `None`；由 factory 从 `RemoteSettings.manager_url` 填，与适配器的 `ManagerClient` 用的是同一个配置值，不是第二份） |
| `Bundle`（新） | — | `id, label, backend, limits, availability, planner, jobs, version_state \| None`；`build_bundle(spec, store, version_state)` 里做 `Limits.for_backend`、`Availability`、`Planner`、`JobRunner` |
| `Availability`（`availability.py:44-60`） | `(backend, read_version, state, limits)` 都必填 | 多收可选 `manage_url`（`build_bundle` 从 `BackendSpec` 传入，只在隔离出 problem 条目时用）；`read_version` / `state` 可为 `None`（远端：没有 git 版本、没有升级标记 → `block()` 恒为 None，`last_check / last_operation / upgrading` 为 None）；`Snapshot.version` 与 `BackendInfo.version` 可为 `None`（远端没有版本读取；读失败的 problem 快照没有版本）；`status()` 改名 `info() -> BackendInfo`；`problems(..., model)` 在模型不属于本后端时返回 `{}`（规划器先拒绝）；新增 `upscale_problem(snapshot)`；**`_fetch` 把读状态 / 读版本的异常隔离成本套件的 problem 快照**（下一段） |
| `JobRunner`（`jobs.py:75-89`） | 一个 | 每套件一个；`version_state` 可为 None；多收 `backend_id` 用于记历史；`on_unavailable` 绑本套件的 `refresh_soon` |
| `ImageGenService`（`service.py:50-60`） | `(backend, data_dir, read_version)` | `(bundles, store, version_state)`；`plan / generate` 先 `_bundle(request.backend)`；`job / wait` 逐个 runner 找 `JobNotFound`；`status()` 并发取各套件 `info()`；`start / stop` 起停全部 runner；`service.version_state` 仍指本机的（`T/unit/**` 用） |

```python
# IG/factory.py（要点）
@dataclass(frozen=True, slots=True)
class RemoteSettings:              # app 能给的全部：核心里没有「Colab」，也没有提示文案
    id: str                        # 请求里的 backend 值（app 传 "colab"）
    label: str                     # 页面上的名字（app 传 "Colab"）
    url: str                       # 转发到本机的远端 ComfyUI，app 默认 http://127.0.0.1:8288
    manager_url: str               # 管理方（控制台），app 默认 http://127.0.0.1:8766
    manager_down_hint: str | None = None   # 管理方连不上时页面显示的「怎么办」，文案在 app 层（如「运行 ./qwen.sh 打开控制台」）

def create_service(data_dir, comfy: ComfyConfig | None = None, remote: RemoteSettings | None = None):
    local = comfy or ComfyConfig()
    specs = [BackendSpec("local", "本机", ComfyBackend(local), partial(read_installed_version, local.root))]
    if remote is not None:         # 不传 = 只有本机，核心包的其他使用者行为不变（决策 #4）
        managed = ManagedBackend(ComfyBackend(remote_config(remote.url)), ManagerClient(remote.manager_url), down_hint=remote.manager_down_hint)
        specs.append(BackendSpec(remote.id, remote.label, managed, None, manage_url=remote.manager_url))
    store, state = ImageStore(data_dir / "images"), VersionState.in_data_dir(data_dir)
    return ImageGenService([build_bundle(s, store, state) for s in specs], store, state)
```
`APP/cli.py:run_serve`（`:56-59`）读两个环境变量（`IMAGE_API_COLAB_URL`、`IMAGE_API_COLAB_CONSOLE_URL`，默认值与提示文案常量都在 `APP/config.py`）后传 `RemoteSettings("colab", "Colab", url, manager_url, CONSOLE_DOWN_HINT)`；`create_version_manager`（`factory.py:25-33`）不动（只管本机，决策 #3）。

**状态读取的隔离（v2.3，对称，一处）**：每个套件的 `Availability._fetch`（现 `availability.py:154-159`）是读它状态的唯一入口——`status / plan / generate` 都经它。读后端状态或读版本时抛出的任何 `Exception`（`CancelledError` 不算）都变成**这个套件自己的 problem 快照**，不再往上抛：
- 快照 = `unavailable_status(backend, Unavailable(NOT_READY, message, raw), manage=ManageInfo(url=manage_url, state="problem", message, progress=None, gpu=None, hint=None, raw))`（`manage_url` = 套件的 `BackendSpec.manage_url`：远端是配置的控制台地址，本机 `None`；与适配器合成状态里的 `url`（§3.5）是同一个配置值 `RemoteSettings.manager_url`）：`online=False`、全路由同一个问题、`BackendStatus.version=None`（`Snapshot.version` 也是 `None`）；`info()` 把 `snapshot.backend.manage` 原样放进条目的 `manage`，适配器的和隔离的走同一条路。
- `message`：`UnexpectedResponse` →「{host} 回的内容读不懂」，`raw` = `str(exc)`（期望的 + 收到的原文）；其他异常 →「读 {host} 的状态出错了（{异常类名}）」，`raw` =「类名: 异常文字」。`{host}` 来自 `ImageBackend.host`。两种都 `logger.error(…, exc_info)`：不是吞掉——条目里有原文、日志里有堆栈、该套件上生成照旧被拒。`CancelledError` 是 `BaseException`，`except Exception` 不拦它。
- 因为 `info()`、`problems()` 都读这份快照：`GET /api/status` 仍 200，**另一个套件的条目照常**；`/api/plan` 该套件的步骤 `unavailable.code = backend_not_ready`；`/api/generate` 在该套件上 503 `backend_not_ready`（走现有的可用性路径，不是新路径）；下一次刷新读成功，条目自己恢复。
- 背景刷新（`cached()` 发起、没人等的那种）失败：原先只记日志、继续给上一份好快照（`_fetch` 抛异常时 `_snapshot` 没动），现在快照换成 problem——不再把已经读不懂的后端显示成在线；下一次读成功自己恢复。这是同一个有意改变的一部分。
- **对本机同样生效，是对现有行为的有意改变**：现在本机 ComfyUI 回读不懂的内容（`backend.py:173-177`）或读版本失败（`VersionReadError`），`_fetch` 把异常一路抛上去，`/api/status`、`/api/plan`、`/api/generate` 都 500；改后是本机条目 problem + 503。受影响的现有测试见 §5.1。
- 不在隔离范围：`Availability.problems()` 里「后端声明了路由却没有这个模型的状态」的 `ValueError`（`availability.py:95-99`，后端实现的 bug，不是读状态失败），仍然响。适配器**不再**对 `UnexpectedResponse` 做特例：它从 `ManagedBackend.status()` 原样冒出，由这一处统一隔离。
- 页面：problem 条目带 `manage`，页面据此走受管路径。远端条目的 `manage.url` = 配置的控制台地址，控制台链接照常；本机条目没有控制台可去（`url` 为 null），`manage.js` 在 `url` 为 null 且没有 `hint` 时不画链接、不写「在 {label} 控制台里做」那句，胶囊显示「本机 · {message}」（不是本机分支的「没开」）。模板没画本机这个情形，是小增补（§8 #4）。

### 3.4 HTTP 契约（唯一权威：`IG/biz/models.py` + `IG/biz/status_models.py`；页面侧检查 `JS/shapes.js`，一致性由 `T/unit/web/page_shapes.py` 用真响应跑 node 保证）
| 端点 | 请求 | 响应 / 错误 |
|---|---|---|
| `POST /api/plan`、`POST /api/generate` | 加 `backend: str = "local"`；步骤加 `upscale: "4k" \| null`（其他值 → 422 `invalid_request`）；`model` 不变（默认 `qwen-image-2.1`） | plan 步骤加 `upscaled_from: {width,height} \| null`，`output` = 最终（4K）尺寸；`reject.code` +`upscale_unsupported`、`model_unsupported`；`unavailable.code` +`backend_not_ready`。`generate`：202 `{job_id}`；422 `rejected`（带 plan）/ `invalid_request`（后端没配置）；503 `{code, message, raw}`，`code` +`backend_not_ready`；403 `{code:"forbidden"}`（§3.7） |
| `GET /api/jobs/{id}` | — | 步骤加 `upscale: JobUpscale \| null`（见下）；图加 `upscaled_from: string \| null` |
| `GET /api/status` | — | `backends[]`；顶层字段 = `backends[0]`（派生）。见下 |
| `GET /api/history` | — | 项加 `backend / model / upscaled_from`：`backend` 是 id（页面按 `backends[].label` 显示「本机 / Colab」），`upscaled_from` = 2K 图的 id，「放大自 第 n 步」用该项自己的 `step`；旧记录三项为 null，如实表示「当时没记」，不推测 |
| `POST /api/images`、`GET /api/images/{id}` | 不变 | 加 403 规则 |

```jsonc
// backends[] 的一项（本机：现状字段 + id / label / limits.upscale_edge / comfy_version / models[].note，manage 与 version_note 为 null）
{ "id":"colab", "label":"Colab", "backend":"comfyui", "host":"127.0.0.1:8288", "online":false,
  "upgrading":null, "version":null, "last_check":null, "last_operation":null,
  "comfy_version":null, "version_note":null,                // 就绪时 comfy_version = 远端 /system_stats 的版本串；与本机不同 → biz 生成「和本机版本不同（本机 0.42.5）」，页面原样显示
  "routes":{"t2i":{"available":false,"reason":"部署中 · 下载模型"}, "ref":{…}, "mask":{…}},
  "models":[{"id":"qwen-image-2.1-full","label":"Qwen-Image 2.1 完整版","note":null,"routes":{…}}],
  "limits":{"max_images":10,"max_edge":2048,"size_multiple":32,"default_size":{"width":2048,"height":2048},"upscale_edge":4096},
  "size_presets":[…],
  "manage":{"url":"http://127.0.0.1:8766","state":"starting","message":"部署中 · 下载模型","progress":0.62,"gpu":"G4","hint":null,"raw":null} }
// 任务步骤（放大阶段是独立记录，状态值与步骤同一套）
{ "step":1,"route":"ref","state":"done","progress":null,"image":{…2K…,"upscaled_from":null},"error":null,
  "upscale":{"state":"running","progress":0.4,"image":null,"error":null} }   // done 时 image = 4K（upscaled_from = 2K 的 id）；failed 时 error.raw = 后端原文
```
- 任务状态：全部步骤 `done` 且每个放大阶段 `done / failed / skipped` 才是 `done`；放大 `failed` **不**让任务 `failed`（plan 6.4「只记在放大阶段」），后面的步骤照跑（`$prev` 是 2K 图）。`Job._consistent`（`models.py:227-248`）按此改。
- `manage` = plan 14-13 的 `{url, state, message, progress, gpu, hint, raw}`：前五项在读到摘要时原样取自摘要（`message` 恒非空，v2.3 14-10），`hint / raw` 只由适配器（§3.5）或隔离（§3.3）给；页面据此着色和显示，不解释 `state`。
- 读状态失败的套件（本机也一样）：条目 `online=false`、`version=null`、`manage = {url, state:"problem", message, raw, …}`（`url`：远端 = 配置的控制台地址，本机 null），路由的 `reason` = `message`（§3.3 的隔离）；`GET /api/status` 仍 200。本机失败时 `backends[0]` 就是它，顶层字段随之 `version: null`、`manage` 为该 problem（原先这种情况是整个 `/api/status` 500，没有这些字段）：外部读者要容忍 `version: null`，页面的 `shapes.js` 同步（§4 F2）。
- 本机条目 `manage / version_note` 通常为 null；`StatusResponse(BackendInfo)` 继承并多一个 `backends`：顶层字段 = `backends[0]`，由同一个对象派生，不是第二份数据。保留它的理由是 **image-api 是对外 HTTP 接口**（页面之外还有程序、脚本在读 `/api/status`），不能让它们的读法破；「现有测试不用改」只是这个选择的结果，不是理由。
- 「版本不同」的比较口径：两边都用 `/system_stats.system.comfyui_version` 的字符串（本机 `version` 是 git 的 tag / commit，口径不同，直接比会永远「不同」）；提示文字由 biz 生成，页面不含比较规则。
- 规划检查顺序（`planner.py` 的「第一个失败的就是这一步的 reject」）：`model_unsupported`（新，放最前，整个请求同一个原因，每步都带）→ 现有各项（张数改用 `limits.max_images`）→ `upscale_unsupported`（紧跟 `route_unsupported`，`planner.py:106`）→ 尺寸 / seed / 指令。`Availability.problems` 对不属于本后端的模型返回 `{}`，不会走到 `ValueError`（`availability.py:168-174`）。

### 3.5 控制台摘要客户端 = 托管后端适配器（任务 2）
**位置**：`IG/logic/comfy/manager_client.py`（HTTP 客户端）+ `managed.py`（`ManagedBackend`：包住 `ComfyBackend`，实现 `ImageBackend` 与 `Upscaler`；状态里只合成它自己的组合情况（下表）；读不懂的内容它不特例、原样抛出，由 §3.3 的隔离统一处理；`run / upscale / capabilities / host` 委托）。logic 层，不认识调用方；通用命名，核心包里没有「Colab」、也没有提示文案（`hint` 由 app 经 `RemoteSettings` 传入，决策 #4），由 `T/test_layering.py` 的扫描守卫保证（§5.3）。由 `factory` 装配（§3.3）；分层规则不用改（都在 `imagegen.logic.comfy` 前缀下）。

**读什么**：`GET {manager_url}/api/deployment/summary`，默认 `http://127.0.0.1:8766`（常量在 `APP/config.py`，环境变量可改；端口权威是控制台 `Config.console_port`，v2.3 14-1）→ `{state, message, progress, gpu, deployment_id, user_directory, console_url}`（权威 = 控制台 `console/contract.py`）。pydantic 读取，`extra="ignore"`（控制台可加字段）。必填：`state` 非空字符串；**`message` 非空字符串**（v2.3 14-10：每种状态都是非空短句，空串按「读不懂」）；`progress` ∈ [0,1] 或 null；`gpu` 字符串或 null；`console_url` 字符串；`state == "online"` 时 `deployment_id`、`user_directory` 都必须非空。没有 Origin 头，Host 由 httpx 按 URL 带（`127.0.0.1:8766`，过控制台的 Host 检查）。

**总时限与失败语义**：摘要请求整体 `asyncio.timeout(2 s)`（控制台只读内存）；`ManagerClient.summary()` 永不抛，返回 `ManagerSummary` 或 `ManagerProblem(kind, raw)`：连不上 / 超时 → `unreachable`；非 2xx、不是 JSON、字段不对、`message` 为空、`online` 缺 `deployment_id` / `user_directory` → `unreadable`，`raw` = 收到的前 2000 字符（不猜）。

**`manage` 视图**（plan 14-13）：`{url, state, message, progress, gpu, hint, raw}`。读到摘要时前五项原样取自摘要（`url` = `console_url`），`hint / raw` 为 null。下面由适配器合成的情况都是 `state="problem"`、`url` = 配置的 `manager_url`；`message` 不带「Colab」（页面自己在前面加 label，模板 `noconsole` 就是「Colab · 控制台没开」）：
| 情况 | 之后 | `message` | `hint` / `raw` |
|---|---|---|---|
| 摘要连不上 / 超时 | 不问 ComfyUI | 控制台没开 | `hint` = app 传入的文案（如「运行 ./qwen.sh 打开控制台」，页面据此不给打不开的链接）；`raw` = 异常原文 |
| 摘要读不懂 | 不问 ComfyUI | 控制台回的内容读不懂 | `raw` = 收到的内容 |
| 摘要 `off / starting / llm / problem` 或其他词 | 不问 ComfyUI（省一次约 2 MB 的 `/object_info`，转发也可能没起） | 控制台给的 `message`（`state / progress / gpu` 同样原样） | 无 |
| 摘要 `online`，问 ComfyUI 连不上 / 超 `status_timeout_s` | — | 控制台显示运行中，但 {port} 连不上（转发可能断了） | `raw` = 连接异常原文；**不用**本机的 `comfy_down`「ComfyUI 没开」说法 |
| 摘要 `online`，`argv` 里没有 `--user-directory` 接着摘要的 `user_directory`（逐字；`--user-directory X` 与 `--user-directory=X` 两种写法都认；`argv` 缺失同） | — | {port} 上不是这次部署的 ComfyUI | `raw` = 实际 argv |
| 摘要 `online`，身份对得上 | — | 控制台的 `message`（「在线」） | 无；`ComfyBackend` 的真实状态 + `gpu`，路由各自的 `missing_file / missing_node`（现有检查） |
`{port}` 取自配置的远端 URL（默认 8288），核心里不写端口号。身份比对**不拼路径、不知道前缀**：`user_directory` 由控制台 `serve.user_directory()` 生成，与 ComfyUI 的启动参数是同一个函数（v2.3 6.1）。

**状态与错误码**：除最后一行外，都是 `online=False`、全路由同一个 `Unavailable(NOT_READY, message, raw)`（经 `unavailable_status`（§3.1）构造）、`manage` 如上；`/api/plan` 的 `unavailable` 与 503 的 `code` 都是 `backend_not_ready`，`message` = `manage.message`，路由的 `reason` 也是它。

**读不懂的内容不在这里特例**：`ComfyBackend.status()` 抛的 `UnexpectedResponse`（`/system_stats` 缺版本、`argv` 不是字符串列表、`/object_info` 形状不对）从 `ManagedBackend.status()` 原样冒出，由 `Availability._fetch` 统一隔离成该套件的 problem 条目（§3.3，本机同样）；适配器自己合成的只有上表。`ManagedBackend.run / upscale` 里的 `UnexpectedResponse` 照旧走任务步骤的错误原文（`jobs.py` 的 `_raw_error`）。

**委托**：`generate()` 之前刚 `refresh()` 过（`service.py:123-124`）；中途被切走则 ComfyUI 连接断，按现有 `BackendUnavailable(comfy_down)` 报，任务步骤带原文。

### 3.6 4K 放大（任务 3）
**规划规则（biz）**：
- `Limits.upscale_edge = caps.upscale_edge`；`for_backend` 启动时校验：非 None 则必须是偶数、大于 `max_edge`（后端是否实现 `Upscaler` 由 `build_bundle` 核对）。
- 步骤 `upscale == "4k"` 且 `limits.upscale_edge is None` → `reject upscale_unsupported`（核心里的文案不含「Colab」：「当前生图后端不能放大到 4K：关掉放大，或换用能放大的后端」；页面自己的说明再写「切到 Colab」），位置在 `route_unsupported` 之后（`planner.py:106`）。蒙版 + 4K **允许**（v2：先贴回再放大）。
- 尺寸：`output` = `limits.upscale_size(gen)`，`upscaled_from` = `gen`（2K 尺寸）。`upscale_size` 与 ComfyUI 的 `ResizeImageMaskNode`「scale longer dimension」同一个算术（`comfy_extras/nodes_post_processing.py` 的 `scale_longer_dimension`：短边 `round(短/长 × 4096)`），再按 `SeedVR2PostProcessing` 的对齐把奇数边向下取偶（`comfy_extras/nodes_seedvr.py:219-221`）；**不取到 16 / 32 的倍数**（v2）。例：2048×1152 → 4096×2304；960×544 → 4096×2320；1152×2048 → 2304×4096。预测只用于显示：存下来的图尺寸取自 PNG 实测（`backend.py:152`），GPU 真机时对一次预测与实测。
- `$prev` 取 `upscaled_from or output`（2K 尺寸），即 `planner.py:70` 的 `previous` 改读这一个；任务里 `previous` 本来就是 2K 的 `ImageMeta`（放大图不进 `previous`）。
- 放大模型缺文件 / 节点：`BackendStatus.upscale_problem`（`check_upscale` 的结果）→ 步骤 `unavailable`（`problems[route] or upscale_problem`）→ `generate` 503 `missing_file / missing_node`。静态能力 + 现有检查，没有「部署没带放大模型」这种状态（v2：总是带）。

**执行（biz，`jobs.py`）**：`_run_step`（`:184-`）存 2K 图后返回；`RunStep.upscale: bool`；紧接着 `_upscale_step`：`backend.upscale(png2k, limits.upscale_edge, on_progress)` → `store.save(png4k, …, upscaled_from=2K 的 id)`；异常走现有 `_raw_error` 的分类（`jobs.py` 末段），写进 `upscale.error`；`CleanupFailed`（只有 `local_files` 策略会有）同 `_run_step`：图是好的，记日志，用 `e.output`；`_abort` 也要把进行中的放大置 failed。进度：生成与放大各自 0–1（v2.3 6.4 已定；`JobStep.progress` 只属于生成阶段，`JobUpscale.progress` 属于放大阶段），没有要调的「两段占比」常量；页面按阶段显示。放大失败不使任务失败、后面的步骤照跑（同 6.4，`$prev` 是 2K 图）。

**节点链（`IG/logic/comfy/upscale.py`，来自官方蓝图 + v0.42.0 源码；子图节点 48–61 与连线见蓝图 JSON）**：
| id | class_type | inputs |
|---|---|---|
| `load` | `LoadImage` | `image` = 上传名（`imageapi_<token>_source.png`） |
| `resize` | `ResizeImageMaskNode` | `input=["load",0]`；`resize_type="scale longer dimension"`；`resize_type.longer_size=<long_edge>`；`scale_method="lanczos"` |
| `pre` | `SeedVR2Preprocess` | `resized_images=["resize",0]` |
| `vae` | `VAELoader` | `vae_name=config.upscale_vae` |
| `unet` | `UNETLoader` | `unet_name=config.upscale_unet`；`weight_dtype="default"` |
| `encode` | `VAEEncodeTiled` | `pixels=["pre",0]`；`vae=["vae",0]`；`tile_size=512`；`overlap=128`；`temporal_size=4096`；`temporal_overlap=8` |
| `cond` | `SeedVR2Conditioning` | `model=["unet",0]`；`vae_conditioning=["encode",0]` |
| `sample` | `KSampler` | `model=["unet",0]`；`positive=["cond",0]`；`negative=["cond",1]`；`latent_image=["encode",0]`；`seed=0`；`steps=1`；`cfg=1.0`；`sampler_name="euler"`；`scheduler="simple"`；`denoise=1.0` |
| `decode` | `VAEDecodeTiled` | `samples=["sample",0]`；`vae=["vae",0]`；`tile_size=512`；`overlap=128`；`temporal_size=4096`；`temporal_overlap=8` |
| `post` | `SeedVR2PostProcessing` | `images=["decode",0]`；`original_resized_images=["resize",0]`；`color_correction_method="none"` |
| `save`（沿用 `graphs.SAVE`） | `SaveImage` | `images=["post",0]`；`filename_prefix=<token>_out` |
与官方蓝图的差别：不接 `JoinImageWithAlpha`（我们存的是 RGB 输出，没有 alpha；`SeedVR2Preprocess` 本来就丢 alpha）；缩放用「scale longer dimension」而不是蓝图的「scale by multiplier」，才能得到「长边 4096、等比」；`seed` 用固定常量，同一张 2K 图得到同一张 4K 图。节点类名、输入名在本机 v0.42.0 的 `nodes.py:348,399`、`nodes_seedvr.py:136,161,363`、`nodes_post_processing.py:417-445` 核对过。

**进度（`upscale()` 内）**：ComfyUI 的 `progress` 消息对任何用 `ProgressBar` 的节点都带节点 id（`main.py:460-475`；SeedVR2 自己的分块 VAE 用 `ProgressBar(len(tile_ranges))`，`comfy/ldm/seedvr/vae.py:133`），所以 `follow(progress=…)` 把 `encode / sample / decode` 映射到一个 0–1：`{encode:(0,0.35), sample:(0.35,0.6), decode:(0.6,1.0)}`（预计值，比例待 GPU 真机计时回填）。生成阶段 `{sample:(0,1)}`，与现状一致。

**后端校验（`ComfyBackend.upscale`）**：`png` 须是 PNG；`long_edge` 须大于图的长边且 ≤ `config.upscale_edge`；`config.upscale_edge is None` → `ValueError`；返回前核对输出长边 == `long_edge`，不符 `UnexpectedResponse`（不静默）。可用性检查先于上传（同 `backend.py:132`）。`remote` 不清理，`local_files` 照现有方式清理。

### 3.7 Host / Origin（v2.3 6.3；web 层）——**待用户批准**（plan §12 Q3，推荐：加）
批准前 S6 不开工；不批准则 `create_app(service)` 的签名和相关测试都不变，本节整体不做。代价（Q3 原文）：用 `--host 0.0.0.0` 或主机名从别的设备访问会被 403（`APP/config.py:23` 本来就是「没有登录、只给本机」）。

`APP/web/security.py`（新，ASGI 中间件，加在 `CatchUnexpected` 之外，`errors.py:35` 旁）：
- Host 必须是 `127.0.0.1:<port>` 或 `localhost:<port>`，否则 403；对所有请求（含页面和静态文件）生效。
- `POST / PUT / PATCH / DELETE` 带 `Origin` 时，必须是 `http://127.0.0.1:<port>` 或 `http://localhost:<port>`，否则 403；没带 Origin 放行（命令行 / 服务端调用）；`Origin: null` 不匹配 → 403。
- 错误体沿用契约 `{code:"forbidden", message, raw}`（`ErrorCode.FORBIDDEN`，403）；`errors.py` 把 `_body` 暴露成公共函数供它用。
- `<port>` 来自 `run_serve` 的监听端口 → `create_app(service, port)`（`app.py:22`）；`TestClient` 要用 `base_url="http://127.0.0.1:<port>"`，`served()`（`test_web_errors.py:100`）改成先定端口再建 app。
- 不加控制台那条「修改类请求必须 application/json（415）」：image-api 的上传是 multipart。

### 3.8 两个项目之间的契约（唯一权威各一处；控制台那份映射里要和这里对齐）
| 契约 | 权威 | image-api 一侧 | 对不上时 |
|---|---|---|---|
| 控制台端口 **8766** + 摘要接口 `{state, message, progress, gpu, deployment_id, user_directory, console_url}`；`message` 恒非空；`online` 必带 `deployment_id`、`user_directory` | 控制台 `Config.console_port`、`console/contract.py` | 默认地址常量在 `APP/config.py`（环境变量 `IMAGE_API_COLAB_CONSOLE_URL` 可改）；`manager_client.py` 只读这些字段 | 读不懂 → problem + 原文（空 `message` 也算） |
| 状态映射 `online / off / starting / llm / problem` | 控制台 `console/summary.py` | 只显示，不解释；`state` 只给页面选颜色 | — |
| 远端 ComfyUI 端口 8288 | `serve.py` 常量 | `APP/config.py` 默认值（`IMAGE_API_COLAB_URL` 可改） | 连不上 / 身份不符 → problem |
| 部署身份 | 控制台 `serve.user_directory()`：ComfyUI 的启动参数与摘要的 `user_directory` 同一个函数 | `managed.py` 把 `argv` 里 `--user-directory` 的值与摘要的 `user_directory` **逐字**比对；不拼路径、不知道前缀 | 「{port} 上不是这次部署的 ComfyUI」 |
| 管理方连不上时的「怎么办」文案 | image-api 的 app 层（`APP/config.py`） | 经 `RemoteSettings.manager_down_hint` 传入，核心里不写（决策 #4） | — |
| 文件名（`models.json` 生图条目的 `target`） | 控制台 | 下表：`catalog.py` 的 FULL profile、`ComfyConfig.upscale_*`、PE / VAE 沿用本机默认名；控制台映射 §4.4 已与此表逐项核对 | `missing_file`，点名缺哪个（现有检查） |
| 远端 ComfyUI 版本 | `models.json` 的 `comfyui.ref` | 显示远端版本，与本机 `/system_stats` 的版本串不同 → `version_note` | 缺节点 → `missing_node` |
| 跨仓库的真读取 | — | 控制台 R2 起来后，image-api 的 `ManagerClient` 读一次真摘要（§5.4 的 `live_console`），不只靠手写样例 | 读不懂 → 先修契约 |

**建议的文件名（供两边对齐；任何一边改了，另一边同步）**：
| 角色 | ComfyUI 目录 | 建议文件名 | image-api 里写在 | 来源（plan §3） |
|---|---|---|---|---|
| UC bf16 DiT（GGUF 转换产物） | `models/diffusion_models/` | `qwen-image-2.1-UC-BF16.safetensors` | FULL profile 的 `unet` | `0xSojalSec/Qwen-Image-2.1-Uncensored-HF` 的 `.gguf`，转换后换扩展名 |
| 文本编码器 | `models/text_encoders/` | `qwen3vl_8b_bf16.safetensors` | FULL profile 的 `clip` | `Comfy-Org/Qwen-Image-2.1`（17.53 GB） |
| VAE | `models/vae/` | `qwen_image_2.1_vae_bf16.safetensors`（同本机，`config.py:27`） | `ComfyConfig.vae` | 同上 |
| PE t2i / i2i | `models/text_encoders/` | `qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors` / `…_pe_i2i.int8_convrot.safetensors`（同本机，`config.py:30,32`） | `ComfyConfig.prompt_enhancer*` | 同上（只有 int8_convrot） |
| SeedVR2 DiT | `models/diffusion_models/` | `seedvr2_3b_int8_convrot.safetensors`（3,458,259,704 B，HF `Comfy-Org/SeedVR2`，官方蓝图默认） | `ComfyConfig.upscale_unet` | HF API 2026-11-19 实查；7B 备选 `seedvr2_7b_int8_convrot.safetensors`（8,334,897,976 B）/ `seedvr2_7b_fp16.safetensors`（16,480,583,960 B） |
| SeedVR2 VAE | `models/vae/` | `seedvr2_ema_vae_fp16.safetensors`（501,324,814 B） | `ComfyConfig.upscale_vae` | HF 同上 |
ComfyUI 须是 0.42.0 级别（含 `ResizeImageMaskNode`、`SeedVR2*` 五个节点、`VAEEncodeTiled / VAEDecodeTiled`）；`/object_info` 里缺则 `missing_node`。

### 3.9 8288 的暴露与 Unix 套接字备选（plan §12 Q4，用户决定；推荐：接受现状）
接受现状：image-api 一侧什么都不改。若用户选 Unix 套接字转发：image-api 只动传输层——`ComfyConfig` 加 `unix_socket: Path | None`，`ComfyClient`（`client.py:42-45` 的 `httpx.AsyncClient`、`:114` 的 `connect`）在它非空时给 httpx 用 `AsyncHTTPTransport(uds=…)`、给 websockets 用 `unix_connect(…)`（venv 里的 httpx 0.28.1 与 websockets 都已核对有这两个入口），`RemoteSettings.url` 换成套接字路径，状态里的 `host` 显示套接字名。适配器、套件、4K 阶段、`manage` 契约都不变；约 +40 行，`test_comfy_client` 加 2 个用例，CPU 假远端要多一步用套接字桥接本地 ComfyUI（桥与原生界面要的 TCP 转发由控制台线定）。

---

## 4. 前端（任务 4）：改到 `design/ui-backend-a.html`（第二版，已定稿）

页面规则（`T/web/test_static_page.py`）要守：只有 `api.js` 调 `fetch`；JS 里不能有 4 / 32 / 256 / 1024 / 1920 等规则数字、`Math.round`、`% 数字`（`:141-170`）；颜色字体间距只来自 `theme.css`；不能有 `MOCK / 演示 / hashchange`；单文件 ≤ 400 行（`T/test_layering.py:50`）。进度百分比用 `Math.floor`（模板的 `pct` 就是）。模板里 `planOf` 的 4K 取整只在替身里，不进真页面（尺寸来自 `/api/plan`）。

**F1（标记、样式、纯渲染；与 S1–S4 并行）**
| 文件 | 改动 | 读的契约字段 |
|---|---|---|
| `index.html` | 去掉 `#modelName` 小字；`#model` 后加 `<div class="seg be" id="backend">`；`#status / #pop` 标题改「后端状态」 | — |
| `css/theme.css` | 加 `--tray-max-cols:5`（模板 `:90`） | — |
| `css/components.css`（253 行） | 模板新增的规则：`.status.idle .dot`（`:118`）、`.seg.be`（`:123-124`）、`.pop-h .sdot`（`:154-155`）、`.pop-note`（`:157`）、`.m-hint`（`:158`）、`.c-head .k4b`（`:253`）、`.f .up-note`（`:279`）、`.prog-phase`（`:374-377`）、`.fimg / .k4 / .fbe / .fi .fm`（`:404-411`），再加 `a.chip`、`.pop-cli .chip`、`.pop .prog-bar`；`.model / .seg / .prog-bar` 已有（`:4,169,225`） | — |
| `js/icons.js` | 加 `ext`、`expand` 两个图标 | — |
| `js/manage.js`（新，纯渲染） | 受管后端的胶囊、浮层、生成按钮下那行、横幅，照模板 `MANAGE_STYLE / manageLine / managePill / managePop / manageAction / manageBanner`：文案就是 `manage.message`（带进度时 + 进度条），`state`（`online / off / starting / llm / problem`，未知词按中性）只决定颜色、图标、链接文字；`hint` 非空就说 hint、不给链接（链接打不开）；`url` 为 null 且没有 `hint`（本机的 problem 条目走这里，§3.3）也不给链接、不写「在 {label} 控制台里做」那句（模板没画这个情形，小增补，§8 #4）；浮层有「现在 / 怎么办（hint）/ 原文（raw）/ 地址 / 机器（gpu · ComfyUI 版本 · version_note）/ 现在能用 / 这台能做」；胶囊只在 `online` 时带 `gpu` | `backends[].label / online / host / comfy_version / version_note / routes / limits / models`、`manage.{url,state,message,progress,gpu,hint,raw}` |

**F2（接线；S5 之后，S6 不挡它）**
| 文件 | 改动 | 读的契约字段 |
|---|---|---|
| `js/shapes.js`（`:45-48`、`:56-75`） | `status` 验 `backends[]`（`manage` 七个字段，`url` 可空；`version / comfy_version / version_note` 可空；顶层与 `backends[]` 项同一个形状——读状态失败的本机条目 `version: null` 也要被接受，§3.3）；`planStep` +`upscaled_from`；`unavailable.code` +`backend_not_ready`；图 +`upscaled_from`；`jobStep` +`upscale`（null 或 `{state, progress, image, error}`）；history 项 +`backend / model / upscaled_from`（旧记录三项为 null）；`limits` +`max_edge / upscale_edge` | 全部新字段 |
| `js/store.js` | `S.backends`、`S.backend`（`localStorage`，同 `image-api.model` 的做法）、`applyStatus`（选中项 → `S.status`，模型不在选中后端时回退第一个）；`newStep.upscale`；`bodyFor` 加 `backend`、`steps[].upscale`（`'4k'` / null）；`gate()`：受管后端没就绪 → 原因 = `manage.message` + hint 或链接；`runningIdx / pctOf`（`:52-53`，现在只认 `state==='running'`）换成模板的 `phaseOf`（生成 / 放大各自 0–1）+ `upImage / upFailed / prevUp` | `backends[].id / models / limits`、`manage`、`job.steps[].upscale` |
| `js/sync.js` | `refreshStatus` 走 `applyStatus`；变化判断用整个 `backends` | `backends[]` |
| `js/topbar.js`（80 行） | `renderPick`（后端两段切换 + 按后端过滤的模型选择，跑图时锁）；本机胶囊前缀「本机 ·」；本机浮层加「这台能做」「版本提示」；本机分支只在 `manage` 为 null 时用，受管后端（以及读状态失败、带 `manage` 的本机条目）交给 `manage.js`，不读它的 `version` | `label / limits / models[].label,note / comfy_version / version_note` |
| `js/steps.js` | `GLOBAL_UNAV` +`backend_not_ready`（`:8`）；`FIX` +`upscale_unsupported → 关掉放大`（`:10`）；托盘列数与空位（`:90-95`，用 `--tray-max-cols`）；「更多」里「放大到 4K」一行 + `upNote`；卡片头：「生成 n%」→「放大 n%」→「4K」小按钮 /「放大失败」；上一步的连线、图块、画布标题标「2K」（`prevUp`）；`msgHTML`：「已生成，放大失败（2K 图留着）」+ 原文可展开；`roundHint / moreSum`（`:161-165`）读 `upscaled_from` | `limits.max_images / upscale_edge`、`plan.upscaled_from`、`job.steps[].upscale` |
| `js/canvas.js` | `resolveView`：`v.up` 时看 4K 图，历史项是 4K 时标题「… · 4K · 放大自 第 n 步」并带 `from`（对应的 2K 历史项）；结果切换里 2K / 4K 两个按钮；`bannerHTML`（`:80`）：放大失败的黄色横幅、受管后端未就绪横幅（`manageBanner`，替换「ComfyUI 没开 · 重新检测」）；进度卡「①生成 → ②放大」两段；脚注（`:109`）的「4K」标签与「放大自 {2K 尺寸}」 | `manage`、`plan.upscaled_from`、`upscale.image`、`history.items[].upscaled_from` |
| `js/dock.js` | 运行标签 `phaseLabel`（「生成 n% / 放大 n%」），填充条取当前阶段（`:27`）；`chainItem`（`:14`）的「+ 4K」；原因行用 `manage.js` 的 gate 文案 | `manage.url / message / hint`、`upscale.progress` |
| `js/history.js`（`:43-48` `isShowing`、`:50-67` `renderFilm`） | **做**（模板已画）：每张图左下角标后端——`x.backend && S.backends.find(b => b.id === x.backend)` → `.fbe` 显示 `label`，旧记录（null）不标、不猜；`x.upscaled_from` → 右上 `.k4`「4K」角标，底行「放大自 第 {x.step} 步」（用该项自己的 `step`，4K 与它的 2K 同一步）；`isShowing` 认 4K 图（`v.up`） | `history.items[].backend / upscaled_from / step`、`backends[].id / label` |
| `js/run.js`（`:89-96`） | `poll()`：`js.upscale.state === 'done'` 且这步还没有 4K 图 → 也把 `js.upscale.image.id` 算新图（现在只在步骤变 `done` 时收 `js.image.id`）；放大阶段照常轮询；任务结束后选中最后一步结果时带 `up`，某步放大失败时提示「出图了，第 n 步放大失败」；503 后 `refreshStatus` 已有（`:48`） | `job.steps[].upscale.{state,image,error}` |
| `js/render.js`（`:61-62`） | `updateProgress` 读阶段进度（经 store 的 `phaseOf`） | — |
| `js/main.js` | `backend`、`upscale`、`upscale-off` 三个动作；`TOUCHING`（`:82`）加后两个；`view-result` 带 `data-up`；模型选择沿用 `:135-141` | — |
| `js/api.js` | 只改注释 | — |

页面验证（frontend 负责，不进闸门）：把页面接到 `biz_fakes` 风格的假后端（本机 + 一个能切 `manage` 各状态的远端、能出 2K / 4K 两张图的 `upscale`）上，浏览器里逐态对照 `ui-backend-a.html`：模板自己的网址参数 `#场景&c-online / c-off / c-starting / c-llm / c-problem / c-foreign / c-noconsole`、`&local`、`&ver`、`&more` 和四个 4K 场景（生成中 / 放大中 / 完成 · 2K + 4K / 放大失败）；截图放 `.pp/tmp/`。

---

## 5. 测试（任务 5）

### 5.1 已有测试怎么处理
全部保留，除下表外原样通过（这是「本机后端行为不变，现有测试全绿」的验收含义）：
| 文件 | 必须的改动 | 原因 |
|---|---|---|
| `T/unit/biz/biz_fakes.py:33-40,82-83` | `FakeBackend` 的 caps 默认声明 `max_images=4, max_edge=1920`（镜像本机，之前靠产品常量）；加 `upscale()`、`manage`、`models`、`status_error`（`status()` 抛指定异常）选项和 `host` 属性（`status()` 里写死的 `"fake:0"` 改读它）；`make_service` 改走 `build_bundle` | 产品常量变成最大值 10 / 2048 |
| `T/unit/biz/test_biz_sizes.py:112-117` | `BackendCapabilities` 构造补新字段；`max_images=16` 现在被产品最大值 10 截（不是 4） | 同上 |
| `T/unit/biz/test_biz_jobs.py:257-263` | 直接构造的 `JobRunner` 改签名 | 构造器变了 |
| `T/unit/biz/test_biz_availability.py:147` | `Availability(...)` 改签名 | 同上 |
| `T/unit/logic/test_comfy_events.py`（8 处）、`test_comfy_prompt.py:78` | `progress_node="sample"` → `progress={"sample": (0.0, 1.0)}` | 参数换了 |
| `T/unit/web/conftest.py:32`、`test_web_errors.py:93,100,120`、`T/live/test_api_live.py:65` | `create_app(service, port)`；`TestClient(base_url=…)`；`served()` 先定端口 | Host 检查 |
| `T/unit/web/test_web_errors.py:87-97,120-125` | `BrokenStatusBackend` 的触发方式：`status()` 抛 `RuntimeError` 不再是 500（隔离成 problem 条目）；改成让 `status()` 返回缺它声明过的路由的状态——`Availability.problems()` 的 `ValueError`（后端实现的 bug，不在隔离范围）；断言里的原文换成该异常的文字。两个测试的意图不变：意外异常 → 500 契约错误体；500 后同一条 keep-alive 连接仍可用 | 对称隔离是有意的行为改变（§3.3） |
| `T/unit/web/test_web_errors.py:127-139` | `ErrorCode` 集合 +`backend_not_ready`、`forbidden` | 新码 |
| `T/web/test_shapes.py:35-45` | `STATUS` 样本换成 `backends[]` 形状 + 新用例（见下） | 页面契约 |
要删的测试：**无**（没有被删掉的路径；`progress_node` 的调用是改写不是删除）。
有意改变的行为（本机读状态 / 读版本失败：500 → problem 条目 + 503）只有上面这一个替身、两个测试在断言：已 grep 全部让 `status()` 抛异常的测试替身——只有 `BrokenStatusBackend`；`test_biz_jobs.py:254` 的 `broken_status_refresh` 是传给 `JobRunner` 的回调桩，不经 `Availability`，不受影响；`T/unit/logic` 里对 `ComfyBackend.status()` 抛 `UnexpectedResponse` 的断言不变（logic 层照旧抛）；`version_checks.py:69` 直接调 `backend.status()`，不变。

### 5.2 要新增的测试（每个只在自己那层测一次；「为什么还没有」= 对应功能是新的）
| 文件（层） | 测什么 | 数量（约） |
|---|---|---|
| `T/unit/logic/test_comfy_backend.py`（扩，logic） | `cleanup="remote"`：成功不报 `CleanupFailed`（本地没有文件、`root` 不存在也行）、失败不加「清理也失败」备注；`capabilities()` 与 `models` 取自 config（本机 4/1920/None；`remote_config` 10/2048/4096/FULL）；状态超时 → 离线；`launch_args`；`upscale()` 成功 / 输出长边不符 → `UnexpectedResponse` / 不能放大 → `ValueError` | 7 |
| `T/unit/logic/test_comfy_upscale.py`（新，logic） | 节点链逐项对（class_type、输入、连线，与 §3.6 表一致）；`check_upscale` 对内联的 `/object_info`：齐全 → None，缺 SeedVR2 文件 → `missing_file`（点名路径），缺节点 / 输入 → `missing_node`；进度分段映射单调且到 1 | 6 |
| `T/unit/logic/test_comfy_manager_client.py`（新，logic，`httpx.MockTransport`） | 各状态词解析；连不上 / 超时 / 非 2xx / 非 JSON / 缺字段 / `message` 为空 / `online` 缺 `deployment_id` 或 `user_directory` → `ManagerProblem` 带 raw；请求路径、无 Origin、2 s 时限；一律用假地址（`T/unit/logic/offline.py` 加 `http://manager.invalid`） | 10 |
| `T/unit/logic/test_comfy_managed.py`（新，logic） | §3.5 表逐行：摘要 5 种状态原样透传（`message / progress / gpu`）；连不上（`hint` 来自构造参数、`raw` 是异常原文）；读不懂；online 但 ComfyUI 连不上（文案是「控制台显示运行中，但 {port} 连不上（转发可能断了）」，不是 `comfy_down`）；**`user_directory` 逐字比对**（两种 argv 写法、不一致、缺 `--user-directory`、`argv` 缺失、只是前缀相同的路径也算不一致）；消息里没有「Colab」、端口取自配置；`run / upscale / capabilities / host` 委托 | 11 |
| `T/unit/logic/test_comfy_events.py`（扩） | 分段映射：多节点进度落到各自区间 | 2 |
| `T/unit/biz/test_biz_availability.py`（扩，biz） | **对称隔离**（§3.3，用 `FakeBackend.status_error`）：`UnexpectedResponse` → `info()` 是 problem 条目（`online=false`、`manage.state="problem"`、`message` 含 `backend.host`、`raw` = 原文、`manage.url` = 构造时给的 `manage_url`（没给为 null）、全路由 `reason` = `message`）；别的异常（`VersionReadError`）→ 同样的条目，`message` 带异常类名；下一次读成功 → 条目恢复；problem 快照上 `generate` → `ServiceUnavailable(backend_not_ready)`、`plan` 的 `unavailable.code = backend_not_ready`，都不是原异常 | 4 |
| `T/unit/biz/test_biz_bundles.py`（新，biz） | 请求选后端、缺省 `local`、没配置的后端 → 422；两套件各自的上限 / 预设 / 模型（`status` 里 4/1920 与 10/2048）；模型不属于所选后端 → 每步 `model_unsupported`；本机升级阻断不影响远端；两个套件的任务同时跑（一个 hold 着，另一个照样完成）；`job / wait` 跨 runner 查找；历史记 `backend / model`；`version_note`；`backends[0]` = 顶层；**一个套件读状态失败**（本机失败、远端失败各一条）：`status()` 仍返回，另一个套件的条目照常；远端的 problem 条目 `manage.url` = 它的 `manage_url`（控制台链接保留），本机的为 null；失败的套件上 `generate` → `ServiceUnavailable(backend_not_ready)`，另一个套件照常生成 | 12 |
| `T/unit/biz/test_biz_upscale.py`（新，biz） | `upscale_unsupported`；尺寸例（§3.6）、奇数短边取偶；`output / upscaled_from`；`$prev` 用 2K；蒙版 + 4K（`upscale` 收到的是贴回后的图）；放大失败保留 2K、任务继续、步骤带原文；两张图入历史且 `upscaled_from` 对；放大不可用 → plan `unavailable` / generate 503；`Limits.for_backend` 对 `upscale_edge` 的校验 | 9 |
| `T/unit/web/test_web_security.py`（新，web；**待批准**） | Host 不对 / 端口不对 → 403 契约错误体；`127.0.0.1` / `localhost` 放行；POST 外来 Origin → 403，GET 外来 Origin 放行，无 Origin 放行；静态页也检查 | 7 |
| `T/unit/web/test_web_contract.py`（扩） | `backends[]`、带 `backend / upscale` 的 plan、带放大阶段的任务、历史新字段，都用页面自己的 `shapes.js` 验过（`assert_page_accepts`）；503 `backend_not_ready`；**读状态失败一条**：两个套件、远端的 `status()` 抛 `UnexpectedResponse` → `GET /api/status` 200，`backends[1]` 是 problem 条目（`manage.url` = 配置的控制台地址）、`backends[0]` 照常 | 5 |
| `T/unit/web/test_web_cli.py`（扩） | 两个新环境变量：默认值、格式不对 → 一行报错（沿用 `:114,146-165` 的做法） | 3 |
| `T/web/test_shapes.py`（扩） | 新字段合法 / 缺失 / 矛盾的用例，含读状态失败的本机条目（`version` 与 `manage.url` 为 null）页面接受 | 5 |
合计约 +80 个单测（v2.3 §10 写「约 +75」，数字相近；相对上一版：适配器少 4 个，隔离多 6 个，总数持平）；`unit` 底线由监督员 / reviewer 在绿的整轮之后用 `gate.py floors --raise` 抬（现在底线 417 已落后于 524）。

### 5.3 守卫（只放行为测试守不住的规则，扩现有扫描）
| 位置 | 规则 | 为什么不能用行为测试 |
|---|---|---|
| `T/test_layering.py`（加一条） | `packages/imagegen/` 下任何文件（`.py` / `.txt`）不含「colab」「qwen.sh」（不分大小写）：前者是命名规则，后者保证 `hint` 文案不进核心（决策 #4） | 命名 / 归属规则，没有行为能表达 |
| `T/unit/conftest.py`（新，autouse） | 任何单测连 `127.0.0.1` 的 8766 或 8288（端口取自 `image_api.config` 的默认地址，不重写数字）就失败，写明「单测要注入假地址」；`T/unit/logic/conftest.py` 的 `no_network` 已挡住 logic 层，这条补 biz / web / versions / gate 各层；`T/live*` 不在 `T/unit/` 下，不受影响 | 防的是「某个单测经默认配置碰到真控制台 / 真 8288，结果看机器上开没开而变」；行为测试看不见这种环境依赖 |
| `T/web/test_static_page.py:141-148`（`RULE_NUMBERS` 加 2048、4096） | 页面不出现新的产品上限数字 | 同一个守卫的延伸；上限只来自 `/api/status` |

### 5.4 真链路（不 mock）
- **现有 live**（`T/live/`，本机 8188）不改，作「本机不变」的回归。
- **CPU 假远端**（plan §8）：`T/live/conftest.py`（新）里一个 session 级 fixture 起第二个 ComfyUI：`<root>/.venv/bin/python main.py --cpu --listen 127.0.0.1 --port 18288 --base-directory <临时目录> --disable-all-custom-nodes --user-directory <临时目录>/comfy-user-t1`（该目录要先建，`comfy/cli_args.py:248-254` 校验存在），`root` 取 `ComfyConfig().root`（不写死路径）；轮询 `/system_stats` 等就绪（条件等待，不 sleep；`version_checks.py:27` 注明约 10 s 在线）；结束时终止进程组；18288 被占用 → 明确报错。控制台替身 = 标准库 `ThreadingHTTPServer`（绑 0 号端口），按测试切换摘要内容。
- `T/live/test_remote_comfy_live.py`（新，marker `live`，约 7 个，**只用不依赖权重的图**）：
  1. `ManagedBackend.status()` 对真 ComfyUI + 真 HTTP 控制台替身：摘要 `online`、`user_directory` = 假远端启动时的 `--user-directory`（逐字）→ `online=True`、`launch_args` 里有它、版本是真实的；`user_directory` 不符 → 「{port} 上不是这次部署的 ComfyUI」；`off / starting / llm / problem` 原话透传；控制台没开（没人监听的端口）→ 「控制台没开」+ hint。
  2. 上传 → 提交「LoadImage → SaveImage」身份图 → 跟进度 → `history` → `view` 取回 → 解码后逐像素一致（`SaveImage` 会重新编码 PNG，字节不会相同）→ 远端 `input/ output/` 里文件**仍在**（没人清理）、本机目录没被碰。
  3. `/queue` 跑完为空。
  4. 放大图的服务器校验：把 `upscale.build(...)` 的图交给假远端 `/prompt`，**只应**报两个权重文件不在列表里（`value_not_in_list`：SeedVR2 的 unet / vae 名），`node_errors` 里不能有任何别的错 → 证明节点名、输入名、连线、类型在真 v0.42.0 上都对，且不需要权重、不跑推理。
  5. `check_upscale` 对真 `/object_info`：节点齐全、只缺两个文件 → `missing_file`。
  6. **读状态失败的真链路（对称，两个方向各跑一次）**：控制台替身给 `online` 的摘要；一个「ComfyUI」是另一个标准库替身（`/system_stats` 回垃圾），另一个是真的（本机 8188 / 假远端 18288）；真 uvicorn + 真 `create_service`。方向一：远端坏、本机好；方向二：本机坏（`ComfyConfig(host=垃圾替身)`）、远端好。两个方向都断言：`GET /api/status` 200；坏的那条 `online=false`、`manage.state == "problem"`、`manage.url`（远端 = 控制台替身的地址，链接保留；本机 = null，同时验到 factory 把 `manager_url` 传成了 `manage_url`）、`message` 含它的 host、`raw` 含那段垃圾；另一条 `online=true`；坏的那个后端上 `POST /api/generate` → 503 `backend_not_ready`（不是 500）。
  第 4、5 条是「weight-free」范围内对 plan §8 的增补（协调者已确认，由协调者写进 plan §8）；不跑 Qwen（int8 / 9B PE 在 CPU 上不现实）。
- **`ComfyBackend.run` 成功路径的「不清理」**只能由单元测试（`LocalComfy` 替身）与真机 GPU 覆盖——CPU 上出不了图。
- **真控制台读一次（v2.3 非阻塞 9）**：`T/live_console/test_manager_client_real.py`（新，marker `live_console`，按需运行，**不在任何闸门套件里**）：用 app 自己的设置读法（`IMAGE_API_COLAB_CONSOLE_URL`，默认 8766）让真 `ManagerClient` 读真控制台一次，断言读到的是 `ManagerSummary`（不是 problem）、`state` 在五个词里、`message` 非空、`online` 时 `deployment_id` 与 `user_directory` 非空，并把读到的原文打印出来贴进报告。在控制台映射的 R2（CPU 真机，控制台已真起来）这一步手动跑一次：`.venv/bin/python -m pytest -m live_console tests/live_console -q`；控制台没开 → 明确失败（连不上的原因），不 skip。要改两处共享文件（归 S7）：`pyproject.toml` 的 markers 加 `live_console`，`scripts/gate/suites.py:92-94` 的 `unit` 选择串加 `and not live_console`（否则这条会被 `unit` 套件收进去）。
- **真机 GPU**（plan §8）：不进闸门，人工执行，记录显存峰值与各步耗时，回填进度分段比例与 `vram_gib`。

### 5.5 证明测试真的在守（`guard-effectiveness`，每个行为一次破坏，记录命令、失败输出、还原检查）
1. remote 清理：让 `run()` 在 remote 时也调用 `remove_run_files` → 单测红。
2. 套件隔离：让 `Availability` 给远端也挂本机 `VersionState` → 「升级不影响远端」红。
3. 状态表：互换 `off` 与 `llm` 的映射 / 去掉身份核对 → `test_comfy_managed` 红。
4. 摘要读不懂：把「非 2xx」当成功解析 → `test_comfy_manager_client` 红。
5. 放大链：改 `resize` 的 `longer_size` 输入名 → `test_comfy_upscale` 与 live 第 4 条红（后者证明服务器校验真在拦）。
6. 蒙版 + 4K 顺序：把放大放到贴回之前 → `test_biz_upscale` 红。
7. 放大失败保留 2K：让放大异常顶掉步骤 → 红。
8. 本机默认：`backend` 缺省改成 `colab` → `test_biz_bundles` 红。
9. Host 检查：去掉端口比较 → `test_web_security` 红。
10. 核心不含「Colab」「qwen.sh」：在 `IG/` 里各加一行注释 → 守卫红。
11. 页面数字守卫：在某个 JS 里放 `4096` → 红。
12. 契约一致：后端响应多一个必填字段而 `shapes.js` 没有 → `assert_page_accepts` 红。
13. **对称隔离**：删掉 `Availability._fetch` 里的 try / except（读失败原样抛）→ `test_biz_availability` 的隔离用例、`test_biz_bundles` 的两个方向、`test_web_contract` 的读状态失败用例、live 第 6 条（两个方向；那里是 `/api/status` 500）都红；还原后绿。
14. 身份逐字比对：改成「前缀 + 部署 id」拼路径比对，或只比前缀 → 逐字用例红。
15. 单测网络守卫：临时加一个连 `127.0.0.1:8766`（再换 8288）的单测 → 守卫红；删掉 → 绿。
16. 摘要 `message` 非空：把空串当合法 → `test_comfy_manager_client` 的空 `message` 用例红。
17. **远端 problem 条目保留控制台链接**：(a) 隔离里把 `url=manage_url` 改成 `url=None` → `test_biz_availability`、`test_biz_bundles` 的 url 断言红；(b) factory 不给远端传 `manage_url` → live 第 6 条（方向一）红（单测直接构造 `BackendSpec`，看不见这根接线）。

---

## 6. 子任务与文件归属（执行顺序）

顺序按 v2.3 §9：能力 / 模型 / 清理 → 套件与组合根 → 适配器 → 请求 / 状态 / 历史 → 4K → Host 检查 → 页面 → CPU 真后端测试。`logic/backend.py`、`logic/types.py` 的接口增补都归 S1，之后的子任务不再碰这两个共享文件；`pyproject.toml`、`scripts/gate/suites.py` 只由 S7 改，`scripts/gate/floors.json` 只由 `gate.py floors --raise` 改。

| # | 层 · 模块 | 文件（全路径从 `~/桌面/image-api` 起） | 复用基础 | 验收（预期） | owner | 序 / 并行 |
|---|---|---|---|---|---|---|
| S1 | logic · 能力、模型、清理、接口 | `packages/imagegen/src/imagegen/logic/{types,backend,storage}.py`、`logic/comfy/{config,catalog,backend,files}.py`；`tests/unit/logic/test_comfy_backend.py`、`test_comfy_availability.py`（FULL 的 `check_routes`） | `profile_for`、`_offline`（提升为 `unavailable_status`）、`LocalComfy` | `.venv/bin/python -m pytest -q tests/unit/logic tests/test_layering.py` 全绿；本机 `capabilities()` = 4 / 1920 / None / 两个模型 | coder | 1 |
| S2 | biz · 套件、请求 / 状态 / 历史、状态读取的隔离 | `…/biz/{bundles,routing,planner,availability,jobs,service,models,status_models}.py`（`bundles.py` 新；`models.py` 只加 `backend`、`model_unsupported`、`backend_not_ready`、历史的 `backend / model`；`status_models.py` 加 `BackendInfo / ManageInfo / backends`）；`tests/unit/biz/{biz_fakes,test_biz_sizes,test_biz_jobs,test_biz_availability,test_biz_bundles}.py`、`tests/unit/web/test_web_errors.py`（只改 `BrokenStatusBackend` 的触发方式；`create_app` 签名那几行归 S6，S6 在 S2 之后改同一个文件） | `Limits.for_backend`、`FakeBackend` | `pytest -q tests/unit/biz tests/unit/versions tests/unit/web/test_web_errors.py` 全绿；`test_biz_availability` 的隔离用例、`test_biz_bundles` 的隔离（两个方向）/ 并行用例通过 | coder | 2（S1 之后） |
| S3 | logic · 适配器 | `…/logic/comfy/{manager_client,managed}.py`（新）；`tests/unit/logic/{offline,test_comfy_manager_client,test_comfy_managed}.py`（`offline.py` 加假管理方地址） | `ComfyClient(transport=)` 做法、`unavailable_status` | 状态表逐行通过：`user_directory` 逐字比对、空 `message`、消息里没有「Colab」；`.venv/bin/python -m pytest -q tests/unit/logic` | coder | 3（S1 之后；与 S4a 文件不重叠，可并行） |
| S4a | logic · 4K 放大操作 | `…/logic/comfy/{upscale,availability,events,prompt,backend}.py`；`tests/unit/logic/{test_comfy_upscale,test_comfy_events,test_comfy_prompt,test_comfy_backend}.py` | `_node_problems`、`follow`、`_execute` | 节点链与进度用例通过 | coder | 3'（与 S3 并行） |
| S4b | biz · 4K 阶段 | `…/biz/{models,status_models,routing,planner,jobs,availability,service}.py`（`upscale` 请求字段、`upscale_unsupported`、`upscaled_from`、`JobUpscale`、`LimitsInfo.upscale_edge`、`upscale_size`、放大阶段、`upscale_problem`）；`tests/unit/biz/test_biz_upscale.py`、`tests/unit/web/test_web_contract.py` | `RunStep`、`_raw_error` | `test_biz_upscale` 通过；页面验 `assert_page_accepts` 通过（含读状态失败一条：`shapes.js` 只检查它列出的字段，旧版不看 `backends`，所以这一步不依赖 F2；顶层 `version: null` 的页面验证在 F2 的 `test_shapes`） | coder | 4（S2、S3、S4a 之后） |
| S5 | 组合根、应用配置、单测网络守卫 | `…/factory.py`、`src/image_api/{config,cli}.py`、`tests/unit/conftest.py`（新）；`tests/unit/web/test_web_cli.py` | `fill_from_env`、`no_network` 的做法 | `create_service(data_dir)` 仍只有本机；带 `RemoteSettings` 有两个套件，远端套件的 `manage_url` = `manager_url`（live 第 6 条方向一验）；守卫：临时放一个连 127.0.0.1:8766 的单测 → 红，删掉 → 绿 | coder | 5；**完成即报「接口就绪」，前端接线可开工** |
| S6 | web · Host / Origin（**待用户批准**，plan §12 Q3；未批准不开工） | `src/image_api/web/{security,app,errors}.py`；`tests/unit/web/{conftest,test_web_errors,test_web_security}.py` | `CatchUnexpected`、`_body` | `pytest -q tests/unit/web` 全绿 | coder | 6（批准后；与 S5 文件不重叠，可并行） |
| F1 | UI · 标记、样式、纯渲染 | `src/image_api/web/static/{index.html,css/theme.css,css/components.css,js/icons.js,js/manage.js}` | 模板对应片段 | `tests/web` 静态守卫全绿；浏览器里 `manage` 七种情况（online / off / starting / llm / problem / foreign / noconsole）的渲染对照模板；另加一种 `url` 为 null 的 problem（本机的；模板没画，只验不画链接、文案是 `message`） | frontend | 与 S1–S4 并行 |
| F2 | 前端接线（含历史页） | `…/static/js/{shapes,api,store,sync,topbar,steps,canvas,dock,history,run,render,main}.js`；`tests/web/{test_shapes,test_static_page}.py` | 现有模块 | `tests/web` 全绿（含读状态失败的条目：`version: null`、`manage.url: null` 页面接受）；逐态对照模板（含四个 4K 场景、历史的「本机 / Colab」标记与「4K · 放大自 第 n 步」、本机读状态失败的显示） | frontend | S5 之后（S6 不挡它） |
| S7 | live · CPU 假远端、真控制台按需读 | `tests/live/{conftest,test_remote_comfy_live}.py`（新）、`tests/live_console/test_manager_client_real.py`（新）；共享文件：`pyproject.toml`（markers）、`scripts/gate/suites.py`（`unit` 选择串） | `ComfyInstall.python` 的路径规则、`free_port` 做法 | live 约 7 个通过（第 6 条两个方向各一个）；每个行为一次破坏的证据（§5.5）；`live_console` 在控制台 R2 起来后手跑一次，输出贴进报告 | coder | 7（S3、S4a 之后，与 F2 并行；`live_console` 的手跑等控制台 R2） |
| G | 闸门 | `scripts/gate/floors.json`（只由 `gate.py floors --raise` 改） | — | `uv run python scripts/gate.py check` 全绿 | reviewer / 监督员 | 最后 |
记录类（监督员）：决策 #6 修订（每后端最大边，本机 1920 不变）、决策 #7 适用范围（只本机）——plan 6.3 写明「ppwiki 接上后写入」；`reusable_code` 的 `imagegen` 条目（新导出 `RemoteSettings / ManagedBackend / Upscaler`、改写 deps 文字）。

---

## 7. 验收与收益成本

**逐条验收（plan §1 / §8）**
| 验收 | 怎么验 |
|---|---|
| 场景 2–3：切 Colab、6 图、4K、两张图并标明关系 | 单元 `test_biz_upscale / test_biz_bundles`；页面历史的「本机 / Colab」标记与「4K · 放大自 第 n 步」（F2 浏览器核对）；CPU 假远端（上传 / 取图 / 身份 / 放大图校验）；真机 GPU 第 2 步 |
| 场景 4–5：切换、释放后的显示 | 单元 `test_comfy_managed`（摘要五态透传 + 适配器自己查出的几种）；页面按 `manage` 显示（F2 浏览器核对）；真机 |
| 场景 6 与「本机行为不变、现有测试全绿」 | 524 个单测除 §5.1 列出的之外原样通过（唯一有意改变的本机行为：读状态 / 读版本失败，500 → problem 条目 + 503，§0 第 6 点）；本机套件 `capabilities()` 逐值对 |
| 两个模板逐项对照 | frontend 浏览器核对 `ui-backend-a.html`（第二版已定稿）：`manage` 七种情况、四个 4K 场景、历史标记；没有已知差异（模板里 `planOf` 的取整只是替身） |
| Host / Origin（批准后） | `test_web_security` |
| 读状态失败（对称隔离，协调者决策 4） | `test_biz_availability`、`test_biz_bundles`（两个方向）、`test_web_contract` 一条、live 第 6 条（两个方向）：`/api/status` 仍 200，另一个条目照常，坏的套件上生成 503 |
| 真控制台摘要读得懂（非阻塞 9） | 控制台 R2 起来后手跑一次 `live_console`，原文贴进报告 |

**一个场景**：当你在 image-api 顶栏切到 Colab、控制台里生图部署在线、一步里放 6 张参考图并勾「放大到 4K」点生成时，系统会先在 Colab 的 ComfyUI 上出 2K 图并存进历史（标明 `backend=colab`、`model=qwen-image-2.1-full`），再把它送去 SeedVR2 放大并存成第二张图（`upscaled_from` 指向 2K 图），最后你在历史里看到两张图，各标「Colab」，4K 那张还标「4K · 放大自 第 n 步」；若此刻在控制台停掉机器，顶栏约 15 秒内变成「Colab · 未运行」，「生成」按钮下写明原因并给控制台链接，切回「本机」照常出图。

**成本**
- 测得：非 live 单测 524 个、live 23 个（`pytest --collect-only`）；模板比其基底多 188 行（`ui-backend-a.html` 1644 行 vs `ui-a-studio.html` 1456 行）。
- 预计：非测试代码约 **+1.3–1.4k 行**（logic 约 480：`upscale` 90、适配器 200、config / backend / availability / 接口 190；biz 约 455；app 与 web 约 150；页面约 300）——比 v2 的 700–1000 高，主因是 v2 没估到 4K 独立阶段的任务 / 历史契约、每套件 runner 的管线，以及 Host 检查要带动的测试改动；测试约 +900 行。依据：按 §2.1 每个文件的改动量加总。
- 预计：CPU 假远端 session 启动 ≈ 10–30 s（依据 `version_checks.py:27` 的「约 10 s 在线」加 CPU 导入时间），整轮 live 增加 < 1 分钟。
- 真机花费沿用 v2（约 20 单元），本映射不增加。

**残留风险**
- 进度分段比例是预计值（`encode 0.35 / sample 0.25 / decode 0.4`），GPU 真机后回填。
- 4K 尺寸预测镜像了 ComfyUI 的取整（§3.6），ComfyUI 改了会偏 1–2 像素，只影响显示。
- 读状态失败由每个套件的 `Availability` 统一隔离成 problem 条目（本机同样，有意改变，§0 第 6 点）：下一次读成功自己恢复；代价是本机的 problem 条目没有控制台可去（`manage.url` 为 null，页面不给链接；远端的保留控制台链接）、本机失败时顶层 `version` 为 null（外部读者要容忍）、背景刷新失败不再保留上一份好快照（§8 #4）。
- 8288 的 DNS 重绑定暴露见 plan §11 / §12 Q4 与 §3.9（用户决定）；image-api 自己的 8190 由 §3.7 覆盖（待批准）。

---

## 8. 与逻辑方案 / 旧记录的冲突与欠缺（任务 7）

v2.3 已定下、本文已照它改的（不再列为冲突）：适配器放核心 logic 且通用命名；摘要给 `user_directory`、逐字比对；4K 阶段的任务 / 历史契约、「任务继续」、进度各自 0–1；`manage` 七个字段；历史标记；`/api/status` 保留顶层字段；工作量估算；决策 #6 / #7 的修订（ppwiki 接上后写入）；协调者已确认的两条：「控制台没开」按模板（原 #2）、三条无权重增补检查（原 #5，由协调者写进 plan §8）——两行已删，其余编号不变；#4、#9 也已由协调者接受（留作后果说明）。仍要说的：

| # | 问题 | 证据 | 处理 / 建议 |
|---|---|---|---|
| 1 | 两份映射在摘要 `message` 上暂时不一致：控制台映射 4.1 / 4.2 / 4.4 仍写「online 空串、idle 空串」，v2.3 14-10 已改成每种状态非空短句 | 控制台映射 `DeploymentSummary` 注释与摘要映射表；plan 14-10 | image-api 把空 `message` 当「读不懂」（显示原文）。请监督员确认控制台映射的 B2 已改（`online` →「在线」，idle / ended / releasing →「未运行」） |
| 3 | 提示里带端口 / 地址（「8288 …」「127.0.0.1:8288 …」）会把 `serve.py` 的常量写进核心 | plan 14-14 | 适配器的 `{port}` 取自配置的远端 URL（默认 8288），隔离的 `{host}` 取自 `ImageBackend.host`，核心不写数字 |
| 4 | **对称隔离（协调者决策 4）的后果**（协调者已接受）：本机也变——读状态 / 读版本失败从「`/api/status`、`/api/plan`、`/api/generate` 都 500」变成「本机条目 problem + 503 `backend_not_ready`」，有意的行为改变，现有测试只有 `BrokenStatusBackend` 两个受影响（§5.1）。后果：① 本机的 problem 条目带 `manage`（`url` 为 null：没有控制台可去）、走受管路径，显示「本机 · {message}」而不是本机分支的「没开」，不画控制台链接——模板没画这个情形，`manage.js` / `shapes.js` 小增补；远端的 problem 条目带配置的控制台地址（`BackendSpec.manage_url`），链接保留；② 本机失败时顶层 `version` 为 null（原先是 500）；③ 背景刷新失败原先保留上一份好快照，现在换成 problem（§3.3） | `availability.py:154-165`、`comfy/backend.py:173-177`；模板 `:932-936,979-982` | 协调者已接受，按此实现 |
| 6 | 「真控制台读一次」需要一个不进闸门的运行方式：新增 `live_console` 标记，要改两处共享文件（`pyproject.toml:36-38` 的 markers、`scripts/gate/suites.py:92-94` 的 `unit` 选择串）；闸门不允许 skip（`scripts/gate/run.py`） | `suites.py`、`run.py` | 归 S7；备选是手跑一次性命令，违反「不写一次性验证脚本」。**请监督员让控制台映射的 R2 行加一句**：控制台真起来后，在 image-api 仓库跑 `live_console` 一次，输出贴进报告 |
| 7 | 小件（plan 没逐条写，实现需要）：默认尺寸取第一个预设（模板要 Colab 默认 2048²，`:511`）；`ModelInfo.note`（模板本机浮层写「Qwen-Image 2.1（int8）」，`:490`）；`version_note` 由 biz 生成（模板示例「和本机版本不同（本机 0.42.5）」，`:508`；比较口径见 §3.4）；「放大」做成独立可选协议 `Upscaler`，外部后端实现不用改（决策 #4）；`manage.url` 读不到摘要时回落到配置值 | 模板 `:490,508,511` | 按此实现；都可单独去掉 |
| 8 | 观察（不阻塞）：`floors.json` 的底线落后（417 / 18 vs 实际 524 / 23）；`ImageStore.save` 的 `_last_ns` 本来就被上传线程与 worker 并发写，两个 runner 不新增这类问题（id 带 3 字节随机后缀） | `scripts/gate/floors.json`；`logic/storage.py:85-87` | 首次 `floors --raise` 会一次抬高；`save` 不加锁 |
| 9 | `ImageBackend` 协议加 `host`（决策 #4 的可插拔接口多一个成员）：读状态失败的 problem 快照要一个 `host`，状态读不出来时只能向后端本身要 | `logic/backend.py:108-137`；全仓实现者只有 `ComfyBackend`、`ManagedBackend`（新）、测试 `FakeBackend`（`def capabilities` 的 grep） | 协调者已接受，按此实现（库外实现者要补一行） |

---

## 9. 待选（推荐项在前）

| # | 选择 | 推荐 |
|---|---|---|
| U1 | Host / Origin 检查（plan §12 Q3，**用户决定**） | **加**（防恶意网页借 8190 在 Colab 上花钱、读图）；批准前 S6 不开工，不批准则 `create_app` 的签名与测试都不变；代价：`--host 0.0.0.0` / 主机名访问会 403 |
| U2 | 8288 的 DNS 重绑定暴露（plan §12 Q4，**用户决定**） | **接受**（与本机 8188 同级，image-api 不改）；备选 Unix 套接字：image-api 一侧见 §3.9（约 +40 行，只动传输层） |
| O1 | `model` 缺省（`{"backend":"colab"}` 不带 model 会被 `model_unsupported` 拒绝） | 本期不做（页面总是显式带）；备选：缺省取该后端第一个模型 |
| O2 | 真控制台读一次的做法 | **`live_console` 按需标记**（§5.4，要改两处共享文件）；备选：手跑一次性命令 |

---

## v2.3 修订记录（相对上一版映射）
| 项 | 改动 |
|---|---|
| B1 | 端口 8765 → **8766**（`RemoteSettings.manager_url` 默认值、示例、Host 说明、契约表）；身份改为摘要的 `user_directory` **逐字**比对 `argv`，删掉「前缀 + 部署 id」的拼法和 `user_dir_prefix`；读取字段加 `gpu`、`user_directory`，`online` 要求 `deployment_id` 与 `user_directory` 非空；`manage` = `{url,state,message,progress,gpu,hint,raw}`，`hint` 由 app 经 `RemoteSettings.manager_down_hint` 传入，核心里不写（扫描守卫加「qwen.sh」）；「控制台说在线但 8288 连不上」改为适配器合成的 problem（不再用 `comfy_down` 说法）；历史页进 F2（`history.js` 等：本机 / Colab 标记、「4K · 放大自 第 n 步」），删「先不做，等模板」；前端整节按模板第二版重写（F1 / F2 分开） |
| B2 | 摘要 `message` 必须非空短句，空串按「读不懂」显示；与控制台映射暂时不一致的地方列在 §8 #1 |
| B5 → 对称隔离（协调者决策 4） | 不再由适配器特例：每个套件的 `Availability._fetch` 把读状态 / 读版本的任何异常隔离成该套件自己的 problem 条目（`manage.state=problem`、`message`「{host} 回的内容读不懂」、`raw` = 原文），**本机同样**（有意的行为改变：原先本机读不懂的内容会让 `/api/status` 500）；适配器只留自己的组合状态（控制台没开 / 读不懂、说在线但端口连不上、身份不符）；problem 套件上生成仍走现有可用性路径（503 `backend_not_ready`）。改动处：§0 第 6 点、§1 目标流程、§2.1 / §2.2 / §2.4、§3.1（`ImageBackend.host`、中性函数 `unavailable_status`）、§3.3 隔离一段、§3.4、§3.5（删适配器的读不懂行与 B5 段）、§4（`manage.url` 可空）、§5.1（`BrokenStatusBackend` 两个测试换触发方式）、§5.2（适配器少 4、`test_biz_availability` +4、`test_biz_bundles` +2）、§5.4 live 6（两个方向）、§5.5 证明 13、§6 S1 / S2 / S3 / S4b / F1 / F2、§7、§8 #3 / #4 / #9。**协调者追加：远端的 problem 条目保留控制台链接**——`BackendSpec` 加可空的 `manage_url`（factory 由 `RemoteSettings.manager_url` 填，与 `ManagerClient` 用的是同一个配置值，本机 None），经 `Availability` 给隔离出的条目用：§0 第 6 点、§3.1、§3.3、§3.4、§4、§5.2、§5.4 live 6、§5.5 证明 17、§6 S5、§7、§8 #4 |
| 协调者的确认 | 「控制台没开」按模板（原 §8 #2）、三条无权重增补检查（放大图的服务器校验、`check_upscale`、读状态失败的真链路；原 §8 #5）已确认，两行从 §8 删除，编号不变；`ImageBackend.host`、`unavailable_status` 移到 `logic/backend.py`、本机 problem 条目经 `manage`（`url` 为 null）显示（`manage.js` / `shapes.js`）、本机失败时顶层 `version` 为 null、失败的刷新换掉缓存快照、有序的 `models` tuple 已接受（§8 #4、#9 留作后果说明） |
| 小修 | `BackendCapabilities.models` 由 `frozenset` 改成有序 `tuple`（与 `ComfyConfig.models` 同序；`frozenset` 的遍历顺序在进程间不确定，而「第一个是默认模型」靠顺序） |
| 非阻塞 8 | `/api/status` 保留顶层字段的理由改为「外部 HTTP 调用方不变」，不再用「现有测试不用改」当理由（§0、§3.4） |
| 非阻塞 9 | 单测只用假地址（`offline.py` 加 `http://manager.invalid`）；`T/unit/conftest.py` 守卫禁止单测连 8766 / 8288（变异证明 15）；真控制台读一次：`live_console` 按需标记（§5.4，改两处共享文件，归 S7） |
| §12 Q3 / Q4 | Host / Origin 标「待用户批准」（§0、§3.7、§6 S6、§9 U1）；Unix 套接字对客户端的改动写成一段（§3.9） |
| 从冲突 / 待选里删掉的 | 适配器位置、`user_directory`、4K 阶段契约与任务继续、进度各自 0–1、`manage` 字段、历史标记、顶层字段保留、工作量估算、SeedVR2 默认、模板补画（v2.3 已定或模板已画）；§8 #2、#5（协调者已确认） |
