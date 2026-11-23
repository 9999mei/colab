# 澄清记录：Colab 生图（未入库 · 未锁定）

> ppwiki 没接到本项目，先记在这里；接上后补录成一条澄清（active）。目的与验收由方案环节写入，方案报告获批时锁定。
> 日期：2026-11-19

## 用户原话
1. 「这个项目有 QWEN3.8 快速启动，现在我需要再加个无审查生图，主要图生图，比如多参考图取长补短绘制出高清最终图的效果。」
2. 「我主要想可视化对接到我们的谷歌 Colab，用它加载高级模型，最好本地可以操作生图！就是支持使用本地的 ComfyUI，也支持谷歌 Colab（需要自动配置模块）。」

## 问答（2026-11-19，AskUserQuestion）
| # | 问题 | 用户选择 |
|---|---|---|
| 1 | 本地用哪个界面操作生图 | **复用 image-api 页面**（加「本机 / Colab」后端切换；Colab 上 ComfyUI 原生界面顺带可开） |
| 2 | Colab 上生图和 Qwen3.8 对话怎么分配一台 G4 | **二选一切换**（沿用控制台方案「同一时间只跑一个部署」，生图时独占 96GB） |
| 3 | Colab 生图机器从哪里启停 | 用户原话：「最好独立管理，因为我们需要他可以配置语言模型或者生图模型，最好独立管理模块」 |
| 4 | Colab 第一批生图能力（多选） | **Qwen-Image 2.1 无审查完整版** + **放大到 4K** |

### 界面模板选择（2026-11-19，AskUserQuestion）
| 界面 | 用户选择 | 验收标准文件 |
|---|---|---|
| Colab 控制台 | **A 模型分组（最简单）** | `design/console-img-a.html`（在已选 `design/console-a.html` 基础上：模型清单分「语言模型 / 生图模型」两组，选生图模型时「上下文」换成「放大到 4K」；「API」卡改为「接入」卡） |
| image-api 生图页面 | **A 顶栏「本机 ｜ Colab」开关（最简单）** | `~/桌面/image-api/design/ui-backend-a.html`（在 `ui-a-studio.html` 基础上：顶栏后端开关、状态胶囊与浮层按后端显示、参考图计数按后端上限、步骤「更多」里「放大到 4K」、Colab 不可用时 dock 写原因并链接控制台） |
- 未选的 B 模板保留作对照：`design/console-img-b.html`、`~/桌面/image-api/design/ui-backend-b.html`。
- 模板未画出真实页面已有的「FLUX 3 Image Klein」（`packages/imagegen/src/imagegen/logic/types.py`）；正式实现时它作为本机后端的一个模型保留。

### 方案阶段补问（2026-11-19，AskUserQuestion；起因：分身攻击第 4、7 条）
| # | 问题 | 用户选择 |
|---|---|---|
| 5 | 对话模型 ↔ 生图模型怎么切 | **同一台机器上切换**（运行中直接换另一类模型，Colab 机器不释放；两套模型留在机器磁盘上，切回只需重新加载） |
| 6 | 4K 放大模型是否作为部署选项 | **总是带上**（控制台去掉「放大到 4K」一栏，覆盖模板 `console-img-a.html` 中该字段；image-api 的 4K 开关在 Colab 下总是可用） |
- 第 5 题推翻了推断「切换约 3–6 分钟 = 重新部署」：原设计下切换 = 释放 + 重新申请 + 重新下载。

### 第 3 题的理解（模板 A 已体现，用户按此选择）
独立的 Colab 管理模块（即 `docs/console-plan.md` 的本地控制台）负责账号、显卡、启停、空闲释放；它的模型目录同时有「语言模型」（vLLM，API 固定 127.0.0.1:8000）和「生图模型」（ComfyUI，转发到本机端口）两类，一次只部署一个。image-api 不管机器启停，只在后端里选「本机 ComfyUI / Colab ComfyUI」。

## 需求（同一目的的几个方面）
- R1 本地 image-api 页面操作生图，后端可选本机 ComfyUI 或 Colab 上的 ComfyUI。
- R2 独立的 Colab 管理模块：自动申请机器、装 ComfyUI、下载模型、启动、转发、空闲在 Colab 上自我释放；可选部署语言模型或生图模型（二选一）。
- R3 Colab 生图：Qwen-Image 2.1 无审查权重（有不量化版就用不量化版），多参考图（官方上限 10 张），原生 2K，可选放大到 4K。

## 事实（有证据）
- image-api（`~/桌面/image-api`）：页面 + HTTP 接口 + 命令行，127.0.0.1:8190；路由 文生图 / 参考图编辑 / 蒙版改写；后端可插拔（image-api 决策 #4）。
- image-api 的 ComfyUI 后端直接删本机 `<root>/input|output` 的临时文件，注明不支持远程 ComfyUI：`packages/imagegen/src/imagegen/logic/comfy/config.py:16-20`。
- image-api 上限：参考图 4 张、边长 1920：`packages/imagegen/src/imagegen/biz/routing.py:18-19`。
- 本机 ComfyUI 0.42.0（`~/ComfyUI`），已有 `qwen-image-2.1-UC-int8_convrot.safetensors`（无审查，7.3 GB）、`qwen3vl_8b_int8_convrot`、PE t2i/i2i（qwen3.5 9B int8）、VAE、Fun ControlNet；`qwen_image_2.1_int8_convrot.safetensors` 是指向 UC 的软链接。
- 本机显卡 RTX 5070 Ti 16 GB，查看时被本机另一个 vLLM 占 7 GB。
- qwen38-colab：`qwen.sh` 申请 G4 → `colab exec` 常驻任务 → SSH 主连接 `-L` 转发（`qwen.sh:31-35`），目前只部署 vLLM；控制台方案已过审、待批准（`docs/console-plan.md`），其中定了「同一时间只跑一个部署」（`docs/console-plan.md:14`）。
- Qwen-Image-2.1（2026-09-20 发布）：最多 10 张参考图，原生 2K，diffusers `QwenImage21Pipeline`，ComfyUI 首日支持；许可 Qwen Research License。来源：HF 模型卡 Qwen/Qwen-Image-2.1。
- MiniMax-H3-Image：许可排除美国 / 欧盟 / 英国 / 韩国，AUP 禁止绕过安全措施，整套约 135 GB → 不采用。来源：HF MiniMaxAI/MiniMax-H3-Image 的 LICENSE。

- 本机 UC int8 权重来源：HF `Balkhaev/Qwen-Image-2.1-UC-RunPod` 的 `diffusion_models/qwen-image-2.1-UC-int8_convrot.safetensors`，sha256 前缀 `5bc5a6c007ef` 与本机缓存一致（该仓库还有 `qwen3vl_8b_int8_convrot` 与 VAE）。
- UC 不量化版：`qwen-image-2.1-UC-BF16.gguf`（14.23 GB，sha256 前缀 `f151c683a8ae`），最早见于 HF `0xSojalSec/Qwen-Image-2.1-Uncensored-HF`（2026-09-23，同仓库有 `text_encoders/qwen3vl_8b_bf16.safetensors` 17.53 GB），`klvnyong/Qwen-Image-2.1-UC` 等仓库是同一文件。
- 本机 ComfyUI 0.42.0 没有原生 GGUF 加载（`comfy/` 内无 gguf）；有原生 SeedVR2 节点（`comfy_extras/nodes_seedvr.py`）。

## 推断（未确认）
- BF16 GGUF 与本机 int8 是同一个 UC 模型的不同精度（同名「UC」、同一套编码器与 VAE），未逐层比对。
- Colab 机器一般在美国（影响 H3 许可判断）。
- ~~切换重新加载约 3–6 分钟~~（已由第 5 题改为同机切换，重新加载估计 1–3 分钟，待实测）；4K 放大每张多几十秒。

## 已排除
- FLUX.2 [dev]：训练数据过滤过色情内容、非商用、约 60 GB 以上 —— 本期不放（用户未选）。
- 同机共存、各开一台 —— 用户选二选一。

## 待办
- ~~界面模板~~：已选，见上「界面模板选择」。
- 之后交方案环节：写目的、与现状的差异、流程图差异，过一次审查，报告获批后锁定。
