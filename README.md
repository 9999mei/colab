# Qwen3.8-27B 无审查版 · Colab G4 · 本机 API 启动笔记

```
本机 ./qwen.sh ──（Google 官方 colab CLI：SSH over WebSocket）──▶ Colab G4 上的 vLLM（127.0.0.1:8000）
本机 http://127.0.0.1:8000/v1  ◀────────────── SSH 端口转发
```

| 项 | 值 |
|---|---|
| 模型 | `dancinlab/Qwen3.8-27B-Uncensored-FP8`（改权重去拒绝，量化方案同官方 FP8，含 MTP 加速头），固定版本 `728b2ac` |
| 显卡 | Colab G4（RTX PRO 6000，96 GB），约 8.71 计算单元/小时 |
| 上下文 | 1M；`qwen.sh` 里 `CONTEXT` 改成 `"512K"` 则短文本质量更好（改后 `down` 再 `up`） |
| API | `http://127.0.0.1:8000/v1`，只有本机能访问，不需要 key（客户端要求必填时随便填，例如 `local`） |

## 一次性准备

1. 安装 Colab 官方命令行：`uv tool install google-colab-cli`
2. 登录：`colab usage` → 打开打印出的网址 → 选开通了 Colab 付费套餐的账号 → 把授权码粘贴回终端
3. 需要 SSH 密钥 `~/.ssh/id_ed25519`（没有就运行 `ssh-keygen -t ed25519`）

## 日常使用

```bash
cd ~/桌面/qwen38-colab
./qwen.sh up      # 申请 G4 → 部署启动 → 打通 SSH 转发（新机器实测约 6 分钟，已在运行时几秒）
./qwen.sh check   # 真实调用一次 API
./qwen.sh down    # 用完释放 G4，停止计费
```

- 断网、电脑睡眠后：再运行 `./qwen.sh up`，服务还在就只重连转发，不会重新部署。
- G4 没货时 `up` 每 3 分钟自动重试，最多 2 小时。
- `./qwen.sh logs` 看 vLLM 日志；`colab usage` 看余额和消耗速率。

## 调用 API

| 格式 | 地址 |
|---|---|
| OpenAI | `POST /v1/chat/completions`、`POST /v1/completions`、`GET /v1/models` |
| Anthropic | `POST /v1/messages`、`POST /v1/messages/count_tokens`（SDK 的 base_url 写 `http://127.0.0.1:8000`，不带 `/v1`） |

模型名 `qwen3.8-27b`。生成很长时用流式，避免客户端自身的请求超时。

**curl**

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen3.8-27b", "stream": true, "messages": [{"role": "user", "content": "写一个快速排序"}]}'
```

**Python（`pip install openai`）**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
stream = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "写一个线程安全的 LRU 缓存"}],
    stream=True,
    temperature=1.0, top_p=0.95, extra_body={"top_k": 20},  # 模型卡推荐的思考模式参数
)
for chunk in stream:
    delta = chunk.choices[0].delta
    thinking = getattr(delta, "reasoning", None)  # 思考过程在 reasoning 字段，回答在 content 字段
    print(thinking or delta.content or "", end="", flush=True)
```

- **不要思考、直接回答**：`temperature=0.7, top_p=0.8, presence_penalty=1.5, extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}`（模型卡推荐值）。
- **Anthropic SDK**：`Anthropic(base_url="http://127.0.0.1:8000", api_key="local")`。
- **其他 OpenAI 兼容工具**（Cline、Cherry Studio、LangChain 等）：选「OpenAI 兼容」，Base URL 填 `http://127.0.0.1:8000/v1`，key 随便填，模型名 `qwen3.8-27b`；或在终端里 `eval "$(./qwen.sh env)"`。
- **Claude Code**：`./qwen.sh claude`（WebSearch 是 Anthropic 服务端工具，这个后端用不了）。

## 注意

- 申请到 G4 就开始计费，不用时一定 `./qwen.sh down`。
- Colab 每台机器只允许一条 SSH 连接，`qwen.sh` 的转发和远程命令共用这一条；不要另外运行 `colab ssh` 连这台机器，否则会被拒绝（HTTP 429）。
- Colab 有单次最长运行时间，机器被收回后再 `./qwen.sh up` 即可，新机器要重新安装和下载（实测约 6 分钟）。
- 改权重版是社区制作，没有独立质量评测。想换官方版：`serve.py` 里 `MODEL_ID` 改成 `Qwen/Qwen3.8-27B-FP8`，`MODEL_REVISION` 改成该仓库的提交号。
