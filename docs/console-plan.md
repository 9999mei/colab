# 本地控制台方案（已过审查，待批准执行）

> 状态：方案经「分身攻击 → coder 代码映射 → reviewer 审查（9 阻塞 + R1 全部解决，PASS）」，**等待用户批准**。2026-11-13 用户决定「方案保存以后做」。
> 恢复时：先把第 9 节「待用户决定」问用户，批准后按第 6 节顺序执行。UI 验收标准：`design/console-a.html`。
> 实测方法与踩坑见全局技能 `colab-llm-deploy`。

## 1. 目的
本机网页控制台（只监听 127.0.0.1）替代 `qwen.sh` 的 up/check/logs/env/down：多个 Colab 账号切换；按账号列出可用 GPU；从可编辑目录选模型；同一时间只跑一个部署；API 固定 `http://127.0.0.1:8000/v1`、对外模型名固定 `qwen3.8-27b`（MYAI 不用改）；显示余额/消耗/日志；一键测试；**空闲自动释放在 Colab 上执行，本机关机也不会一直扣费**。

## 2. 用户已定决策
| 项 | 决定 |
|---|---|
| 形式 | 独立本地网页（127.0.0.1） |
| 账号 | 多账号切换，同时只跑一个部署，固定 8000 端口 |
| 模型目录 | 先放 Qwen3.8-27B 无审查版 + 官方版，配置文件可自行增加 |
| 附加功能 | 余额和消耗、实时日志、空闲自动释放、一键测试 |
| 界面 | 草稿 A（单栏顺序式）`design/console-a.html` |
| git | 项目为 git 仓库（main，基线 1109992） |
| 旧部署 | 已于 2026-11-13 停止；不再需要「接管旧部署」 |

## 3. 已实测事实（方案依据）
1. 多账号：把钥匙串令牌导出为 authorized_user 文件，`GOOGLE_APPLICATION_CREDENTIALS=<文件> colab --auth adc --config <sessions.json> usage|whoami` 可用。
2. `/tun/m/ccu-info` 返回 `eligibleGpus/ineligibleGpus`；colab_cli 的 CcuInfo 模型丢弃这两个字段，其请求助手（client.py ~199-247）加 Accept-JSON 与 X-Colab-Client-Agent 头并去 XSSI 前缀，直接 GET 不行。
3. 内核里 `google.colab.runtime.unassign()`（经 `colab exec`、无浏览器）数秒内释放机器。
4. 一台机器只允许一条 SSH 连接（第二条 429），远程命令须复用主连接。
5. `colab ssh --proxy-mode` 做 ProxyCommand 时 `-L` 转发可用。
6. 本机 `colab exec` 进程被杀，内核任务继续运行。
7. `colab status` 对不存在的会话也返回 0；`colab sessions` 与服务器同步。
8. `colab new`：503=没货可重试；412=TooManyAssignments；G4+high-mem→400。
9. vLLM 0.33.0 / G4：权重 28.08 GiB，FP8 KV 1,668,740 token，新机器 ≈6 分钟；`/v1/models` 返回 id、max_model_len、root。
10. 重大隐患：`colab ssh --proxy-mode -s NAME` 在本地记录里没有 NAME 时会**自动新建计费机器**（ssh.py:574-576 → `_auto_create_session`）。

## 4. 逻辑方案（修订后，权威）
### 4.1 入口
`./qwen.sh`：若控制台未运行，用 colab 可执行文件 shebang 指向的解释器（`~/.local/share/uv/tools/google-colab-cli/bin/python`）后台启动 `python -m console --port 8765`，单实例，等 `GET /api/ping` 就绪后 `xdg-open`。保留 `./qwen.sh claude`（Claude Code 接本地 API）；新增 `./qwen.sh quit`（校验 pid 的 cmdline 后停止控制台）；其他子命令 → usage，退出码 1。**qwen.sh 最后才替换**（见 6）。

### 4.2 账号
- 每个账号：`~/.config/qwen38/accounts/<email>.json`（0600，`{"type":"authorized_user",client_id,client_secret,refresh_token}`）+ 自己的 `<email>.sessions.json`（含首个导入账号，**不共用** `~/.config/colab-cli/sessions.json`）。
- 所有 colab 调用由**一个构造器**生成：参数 `--auth adc --config <绝对路径 sessions>` + 环境变量 `GOOGLE_APPLICATION_CREDENTIALS=<绝对路径凭据>`；凭据缺失直接拒绝，不回落默认 ADC；ProxyCommand 及其环境也来自它。
- 钥匙串现有登录**只导入一次**（state.json 记标记）。
- 添加账号：页面显示授权网址（colab CLI 自带 OAuth 客户端配置，同样的远程复制粘贴流程）→ 粘贴授权码 → 写凭据 → tokeninfo 取邮箱。流程状态在服务端内存，控制台中途重启 → 「授权已过期，请重新获取网址」。
- 授权失效 → 账号标「需要重新授权」，原地重新授权（换了邮箱 → `reauth_email_mismatch`）；重新授权后仍可停止其部署。
- 可删除账号，但拥有当前部署的账号不可删。当前账号存 `~/.config/qwen38/state.json`。

### 4.3 GPU 与模型目录
- GPU 列表来自 ccu-info 的 eligibility；不可用的灰显；VRAM 表不认识的加速器显示可用但「显存未知」，无模型可选。
- `models.json` 单一来源：`gpus` VRAM 表（G4 96、A100 40、L4 24、T4 16、H100 80）；每个模型 `id/name/repo/revision/weights_gib/architecture/hf_overrides/vllm_args/contexts{1M:{tokens,vram_gib:65,hf_overrides factor 4}, 512K:{tokens 524288, vram_gib 50, factor 2}}`。无审查版 `dancinlab/Qwen3.8-27B-Uncensored-FP8@728b2ac520a3e61ca715dab8d219be89b558ba4f`；官方版 `Qwen/Qwen3.8-27B-FP8@c3a462cc3d38cf351f3b26cbd763469eeb74ef81`。
- 适配 = VRAM ≥ 需求[上下文]；不适配灰显；无可用 GPU/无可放模型 → 「启动」禁用并写原因。目录格式错误 → 页面横幅报错并禁止启动；运行中的部署保存模型条目快照。
- 选 512K 时提示客户端不得超过 524,288 token。

### 4.4 部署状态机（服务端一把锁；两个标签页/连点安全）
`idle → allocating → deploying → running → releasing → idle`，另有 `failed`（仅申请阶段，按 idle 对待并显示信息）、`ended`（会话已不存在，按 idle 对待 + 通知 + 花费）。
- **申请**：先 `list_assignments` 拍现有机器快照（失败 → 本次不申请，等下个 3 分钟点重试，计入 2 小时上限；授权错误直接提示重新授权）→ 意图写入 state.json（账号、会话名、GPU、模型快照、上下文、空闲分钟、起始余额、快照、`colab new` 的 pid+cmdline）→ `colab new` 独立进程组运行（控制台退出不影响）。503 每 3 分钟重试（最多 2 小时，停止可立即取消）；412「该账号已有运行中的会话」；400/余额为 0 → failed 并说明。其他结果及恢复时：若记录的进程还活着且身份校验通过则等它结束 → 比对快照：恰好一个新机器 → 用 `ListedAssignment`（token/url/endpoint/过期/variant/accelerator/shape）写入该账号 StateStore 接管；单个不可用 → 释放后重试；≥2 个 → 一个不动，申请失败「无法确定哪个是本次申请的会话」，它们显示为未受管理。
- **R1**：申请未结束期间，该账号快照之外的新机器一律视为「申请中」：不进未受管理列表、不通知、释放请求返回 409。
- **部署**：`colab exec --timeout 0 -f serve.py --env`（QWEN_MODEL 条目 JSON、QWEN_CONTEXT、QWEN_IDLE_MINUTES、TZ）。部署中即打开 SSH 主连接（不带 -L）读日志/心跳。
- **serve.py 是一个常驻内核任务**：
  - 主线程循环：显存检查 → 安装 `vllm==0.33.0` → 下载 → 校验 config.json 架构与条目一致 → 启动 vLLM（自己的 Popen，独立进程组）→ 等健康（截止 = 部署开始 +30 分钟）→ 服务：每 60 秒测量（/health + 指标；任何错误 = 未在服务，记日志，循环继续）→ 失败进入 failed-wait：每 5 秒查 `/content/qwen-restart` → 消费、重置空闲计时、杀掉整个 vLLM 进程组、重新部署。只有真正进入 failed-wait 才标 failed；截止时间到了但安装/下载仍在阻塞 → 显示「部署中（超时）」。
  - 看门狗线程每 15 秒：写心跳 + `/content/qwen-status.json`（phase、idle_kind、idle_seconds、idle_minutes、error、release_error），读 `/content/qwen-idle-minutes`；`decide()`：服务中空闲 ≥ N 或「未在服务」≥ N（只从失败或截止时刻起算，安装/下载/加载期间不算），N>0 → 释放：记日志、停 vLLM、`runtime.unassign()`；出错记日志并每 60 秒重试，永不退出。空闲 = running+waiting=0 且 prompt/generation token 计数不变（计数缺失 = 未在服务，不静默）。N=0（关闭）同时关闭失败后的自我释放（界面和 README 要写明）。
  - 日志写 `/content/serve.log`；控制台只经主连接读 serve.log 与 vllm.log（本机 exec 输出只作为失败原因 `exec.out`）。
  - 对外模型名常量 `SERVED_NAME="qwen3.8-27b"`、端口、VM 路径、环境变量名都只在 serve.py 定义，控制台 import。`/v1/models` 的 root 与 max_model_len 和请求不一致 → 明确报错（不静默接管别的模型）。
- **运行**：本机 8000 端口占用检查（自己的旧主连接 → 关闭重开；别的进程 → 告警带 PID，不转发）→ `ssh -S sock -O forward -L 127.0.0.1:8000:127.0.0.1:8000`。守护循环：主连接断了且「会话名在本地记录 + endpoint 仍在服务器列表」才重连（页面显示「转发重连中」），否则绝不重连（防自动建机）。
- **重启**：仅当告警为 service_stopped（心跳新鲜 + VM 状态 failed）时允许，写 `/content/qwen-restart`；心跳过期超过 90 秒 = task_lost，只允许释放并通知。
- **停止（统一、幂等）**：取消进行中的操作（不杀进行中的 `colab new`，等它结束后比对）→ 杀自己的 exec 子进程（Popen 句柄；记录的 pid 先校验 cmdline）→ 若在列表中则 unassign → 关主连接 → 只有 unassign 成功或**成功的**列表显示已不存在才回 idle；否则停在 releasing，告警 release_failed（原因 + 重试 = 再次停止 + 通知）。
- **状态分类**：会话不在（基于成功的列表）→ ended；列表/ccu 失败 → api_error 或 reauth_required，绝不判 ended；心跳新鲜 + failed → service_stopped；心跳过期 → task_lost；其他账号的机器 → 未受管理（每个有效账号都扫描，带账号字段，新出现的只通知一次，注明浏览器里开的笔记本也会出现）。
- **空闲分钟数**：运行中显示 VM 报告的值；运行中修改经主连接写入，失败 503 vm_unreachable；修改成功也更新下次启动默认值；申请阶段修改只更新下次默认值。
- **花费**：「本次花费（估算）」= 起始余额 − 当前余额；剩余时长仅在速率 > 0 时显示。
- **通知**（notify-send）：部署意外结束、空闲释放、释放失败、新的未受管理机器。
- **锁定**：非 idle 时禁止切换账号和改 GPU/模型/上下文；空闲分钟可改。
- **安全**：Host 必须 127.0.0.1/localhost:<端口>（403）；修改类请求必须 `application/json`（415），有 Origin 时必须匹配（403）。

## 5. 代码映射
### 5.1 运行环境与复用
- 用 colab CLI 的 uv 工具解释器运行（已含 colab_cli 0.8.0、google-auth、google_auth_oauthlib、keyring、pydantic），**不新增依赖**；标准库 `ThreadingHTTPServer`。
- colab 子命令 `new/exec/ssh --proxy-mode` 用子进程（同一 venv 的 colab）；`console/colab_lib.py` 是**唯一** import colab_cli 的模块（ccu-info 全字段、list_assignments、unassign(endpoint)、StateStore 读写、OAuth 常量与自带客户端配置、钥匙串令牌），启动自检，版本/属性不符直接报错。
- 从 qwen.sh 搬走（不保留两份）：SSH 选项/主连接 → ssh_link；会话判断/申请 → deploy + colab_cmd + colab_lib；remote_state → vm.probe；start_task → colab_cmd.start_exec（`--env` 代替拼接文件）；wait_ready → monitor；chat_once/check → apitest；logs/env/down → 页面 + deploy.stop；server_info 仅留给 claude。

### 5.2 文件与分工（路径相对项目根）
| # | 层 | 文件 | 负责人 |
|---|---|---|---|
| S0 | 闸门 | `scripts/gate.py`、`scripts/gate/{__init__,runner,report,real,ui_fixtures}.py`、`tests/fixtures/business.py` | coder |
| S1 | 契约/配置 | `console/__init__.py`、`console/contract.py`（pydantic + 枚举 + ErrorCode，前后端唯一权威）、`console/config.py`（冻结 Config：config_dir、cache_dir、keyring_get、api_port 8000、console_port 8765、colab/ssh/ss/notify 可执行文件；唯一读取 HOME 处） | coder |
| S2 | 逻辑(VM) | `serve.py` | coder |
| S3 | 逻辑 | `models.json`、`console/catalog.py` | coder |
| S4 | 逻辑 | `console/colab_lib.py` | coder |
| S5 | 逻辑 | `console/colab_cmd.py`（账号命令构造器、new/exec/proxy、结果分类） | coder |
| S6 | 逻辑 | `console/ssh_link.py`（主连接、forward、复用执行、端口占用） | coder |
| S7 | 逻辑 | `console/vm.py`（探测、按偏移读日志、写空闲分钟、写重启请求） | coder |
| S8 | 逻辑 | `console/oauth.py` | coder |
| S9 | 逻辑 | `console/store.py`（state.json 读改写一把锁、原子写 0600） | coder |
| S10 | 逻辑 | `console/logbook.py`（5MB 轮转、按 endpoint 偏移、首屏 500 行）、`notify.py`、`apitest.py`（100–200 token 测试、TTFT、tok/s）、`procs.py`（cmdline 校验后才发信号） | coder |
| S11 | 业务 | `console/accounts.py` | coder |
| S12 | 业务 | `console/deploy.py`（部署状态唯一写入者，不 import monitor） | coder |
| S13 | 业务 | `console/monitor.py`（节奏：所属账号探测 5s、ccu 30s、全部账号 ccu+列表 60s） | coder |
| S14 | 业务门面 | `console/app.py`（实现 contract.AppPort，便于用假数据驱动页面） | coder |
| S15 | 入口 | `console/server.py`、`console/__main__.py` | coder |
| F1 | UI | `console/web/index.html`（草稿 A 去掉演示条 + 补充：删除按钮、weights_gib、目录错误横幅、各告警状态、512K 提示、未受管理列表、「关闭后部署失败也不会自动释放」提示、「本次花费（估算）」） | frontend |
| F2 | 前端业务 | `console/web/app.js`（每 2 秒轮询、渲染、动作） | frontend |
| F3 | UI 核对 | `tests/fixtures/states/*.json`（每种状态一份）+ 用本机缓存的 chromium 无头截图到 `.pp/tmp/ui/` | frontend |
| S16 | 真机测试 | `tests/real/test_real_{adopt,cpu,gpu}.py` | coder |
| S17 | 入口(bash) | `qwen.sh`（启动/打开控制台、claude、quit；rm 目标用 `"${VAR:?}"`） | coder |
| S18 | 文档 | `README.md` | coder |

### 5.3 接口契约（`console/contract.py` 为准）
- 实时更新：页面轮询 `GET /api/state?log_after=<seq>`（2 秒）。
- 端点：`GET /api/ping`；`GET /api/state`；`PUT /api/selection {gpu?,model?,context?,idle_minutes∈{0,15,30,60}}`；`POST /api/oauth {reauth_email?}`→`{flow_id,url}`；`POST /api/accounts {flow_id,code}`→`{email}`；`POST /api/accounts/active {email}`；`DELETE /api/accounts/{email}`；`POST /api/deployment/start`（202）；`POST /api/deployment/stop`（202，幂等，也是 release_failed 的重试）；`POST /api/deployment/restart`；`POST /api/unmanaged/release {account,endpoint}`；`POST /api/test`→`{reply,ttft_s,tok_per_s}`；静态 `/`、`/app.js`。
- 错误体 `{"error":{"code","message"}}`；ErrorCode→状态：invalid_request/invalid_code 400；forbidden_origin 403；not_found 404；not_idle/start_blocked/owns_deployment/not_running/not_stopped/reauth_email_mismatch/reauth_required/busy 409；auth_flow_expired 410；unsupported_media_type 415；internal 500；upstream 502；vm_unreachable 503。
- 枚举：AuthStatus `unknown|ok|reauth_required`；Phase `idle|allocating|deploying|running|releasing|failed|ended`；DeployStep `install|download|load`；VmPhase `install|download|load|ready|failed|releasing`；IdleKind `serving_idle|not_serving`；AlertKind `forward_reconnecting|service_stopped|task_lost|release_failed|api_error|reauth_required|port_busy|vm_unreachable`；LogSource `local|deploy|vllm`。
- StateView：`accounts[{email,active,auth,balance,rate_hourly,hours_left,deletable,switchable}]`、`gpus[{id,vram_gib|null,eligible}]`、`models[{id,name,repo,weights_gib,contexts[{id,tokens,need_gib,warning,fit{gpu:bool}}]}]`、`catalog_error`、`selection`、`start{allowed,reason}`、`deployment{phase,alert{kind,message,pid?},account,gpu,model{id,name,root},context,max_model_len,started_at,allocating{attempt,next_retry_at,deadline_at},deploying{step,since,overdue},running{requests_running,requests_waiting,kv_usage,prefix_hit},idle{minutes,kind,idle_seconds,release_at,supported},spent_estimate,message}`、`unmanaged[{account,endpoint,accelerator}]`、`api{base_url,model}`、`log{lines[{seq,time,src,text}],next,truncated}`。

### 5.4 测试
- 单元测试（stdlib unittest，每个行为只在所属层测一次）：serve（环境解析、deep_merge、架构校验、纯函数 decide、重启重置、unassign 重试）；catalog；colab_cmd（构造器绝对路径/环境变量/缺凭据拒绝、结果分类）；ssh_link；vm；oauth；store；logbook；apitest；procs；deploy（503 重试+取消、412、400、余额 0、申请中停止、双击启动、恢复、B3 接管/释放/≥2 不动/等进程、B4 矩阵、守护拒绝重连、端口占用、目录损坏用快照）；monitor（节奏、task_lost vs service_stopped、跨账号未受管理、只通知一次、**R1：申请未结束 + 快照外新机器 → 不列入、不通知、释放 409**）；accounts（只导入一次、邮箱不符、凭据 type）；server（全部路由、错误码映射、安全检查）；fixtures 校验；qwen.sh（旧子命令退出 1、quit 不误杀）。
- **隔离**：闸门在子进程里跑单元测试，HOME/XDG 指向临时目录，并装 `sys.addaudithook`：碰真实 `~/.config/qwen38`、`~/.cache/qwen38`、`~/.config/colab-cli`、`~/.ssh`，连接/监听 8000 或 8765，启动真实 colab/ssh/notify-send → 闸门失败。执行者要先故意写一个碰真实 state.json 的临时测试证明闸门会红，再删掉。
- 闸门报告 `.pp/gate/report.json` 记录 `git rev-parse HEAD` + 文件内容哈希。
- 真机测试（不 mock，按需执行）：`adopt`（只读：可用 GPU 与原始 ccu 对比、余额/速率）；`cpu`（独立 config、会话 qwen-cputest、本机端口 18000：exec/--env/日志/主连接/forward/守护拒绝重连/未受管理检测与按 endpoint 释放/停止后列表消失速率归零/文件重启/控制台停止时 VM 用看门狗线程自我释放/B3 接管，**这一项也用来证明后台线程里 unassign 可用**）；`gpu`（启动→8000 提供所选模型→测试→重启控制台不重复部署→N=1 且控制台停止时自我释放→ended + 花费）；两个账号添加与切换需用户在场手动完成。

## 6. 执行顺序
S0 → S1（契约+配置）→ 逻辑层 S2–S10（F1 同步进行）→ S11 → S12 → S13 → S14 → S15 与 UI 夹具 → F2、F3 → 真机 adopt、cpu → **控制台自身启停在真机上验证通过** → S17 替换 qwen.sh → 真机 gpu → S18 README（加 quit、端口 8765、「空闲关闭也关闭失败后自我释放」说明）。每一层完成后由 reviewer 审一次；最后一层是最终验收（闸门跑一次 + 真实路径检查）。

## 7. 验收
页面与草稿 A（含补充）一致；可添加 ≥2 个账号并切换，重启后仍在；GPU 列表与账号权限一致；启动后所选模型在 127.0.0.1:8000/v1 服务，MYAI 不改；停止后确认释放；控制台关闭时 VM 空闲 N 分钟自我释放；一键测试显示回复/首字延迟/速度；日志在控制台重启后不丢；余额/速率/剩余时长/花费显示；控制台重启接管自己的运行中部署；未受管理机器被发现；旧子命令删除；README 更新。
**场景**：选账号 B、G4、无审查版、1M 点「启动」→ 申请 G4（没货每 3 分钟重试）→ 部署 → 「运行中」→ MYAI 照常用 → 30 分钟没人用，Colab 机器自己释放 → 页面显示「会话已结束」和本次花费。

## 8. 收益、成本、执行方式
- 收益（预计）：避免忘关机空转，每少空转 1 小时省约 10 计算单元。
- 开发量（预计）：约 1.5–2 千行 Python + 一个页面；无新依赖。测试花费（预计）：CPU 套件 <0.5 单元，GPU 套件 3–5 单元。
- 执行：自己的子代理——frontend（Opus xhigh）、coder（**升为 Opus xhigh**，默认 Sonnet max；理由：状态机、并发、失败语义）、reviewer（Opus xhigh）。

## 9. 待用户决定（恢复时先问）
1. 批准方案？
2. 是否同意 G4 全流程真机测试（约 3–5 单元）。不做则无法证明替换 qwen.sh 安全，旧命令需保留。

## 10. 残留风险
- 内核进程本身崩溃（task_lost）且控制台没开时，Colab 上没有东西能释放机器，直到 Colab 最长运行时间。控制台开着时会通知。
- 后台线程里调用 `runtime.unassign()` 尚未实测（同步调用已实测），cpu 套件验证。
- colab_cli 内部接口可能随版本变化：限于 colab_lib.py，启动自检会报错。
- A100 80GB 规格未验证，暂按 40GB 处理（models.json 可改）。
- 申请期间同账号在浏览器开的机器，要等申请结束才显示为未受管理。
