# 在 Colab 内核里运行，由 `qwen.sh up` 通过 `colab exec` 发送，PORT 和 CONTEXT 由 qwen.sh 注入在本文件前面。
# 流程：安装 vLLM → 下载模型 → 启动 vLLM → 一直监控。
# 这个内核任务一直在执行，Colab 就不会因空闲回收机器；任务结束（出错或被中断）后心跳停止，qwen.sh 据此判断需要重启。
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

MODEL_ID = "dancinlab/Qwen3.8-27B-Uncensored-FP8"  # 改权重去拒绝 + 官方同款 block-FP8，含 MTP 头
MODEL_REVISION = "728b2ac520a3e61ca715dab8d219be89b558ba4f"  # 固定版本
SERVED_NAME = "qwen3.8-27b"
MODEL_DIR = "/content/models/qwen3.8-27b-uncensored-fp8"
VLLM_LOG = "/content/vllm.log"
HEARTBEAT = Path("/content/qwen-heartbeat")

# 模型卡：原生 262144，YaRN factor 4 → 1M，factor 2 → 512K
CONTEXT_PRESETS = {"1M": (1_000_000, 4.0), "512K": (524_288, 2.0)}
MAX_MODEL_LEN, YARN_FACTOR = CONTEXT_PRESETS[CONTEXT]  # noqa: F821  CONTEXT 由 qwen.sh 注入


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tail(path, n=40):
    with open(path, errors="replace") as f:
        return "".join(f.readlines()[-n:])


def healthy():
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3).status == 200  # noqa: F821
    except OSError:
        return False


def run(cmd, env_extra=None):
    """运行命令，把输出逐行转发到内核输出（子进程默认输出不会出现在 colab exec 里）。"""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env=dict(os.environ, **(env_extra or {})))
    for line in proc.stdout:
        print("    " + line.rstrip(), flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"命令失败（code {proc.returncode}）：{' '.join(cmd)}")


def start_vllm():
    rope = {"text_config": {"rope_parameters": {
        "mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_type": "yarn",
        "rope_theta": 10000000, "partial_rotary_factor": 0.25,
        "factor": YARN_FACTOR, "original_max_position_embeddings": 262144}}}
    cmd = ["vllm", "serve", MODEL_DIR,
           "--served-model-name", SERVED_NAME,
           "--host", "127.0.0.1", "--port", str(PORT),  # noqa: F821  只监听本机，经 SSH 转发访问
           "--max-model-len", str(MAX_MODEL_LEN),
           "--hf-overrides", json.dumps(rope),
           "--kv-cache-dtype", "fp8",
           "--enable-prefix-caching",
           "--gpu-memory-utilization", "0.92",
           "--max-num-seqs", "4",
           "--language-model-only",
           "--reasoning-parser", "qwen3",
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
           "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3})]
    return subprocess.Popen(cmd, env=dict(os.environ, VLLM_ALLOW_LONG_MAX_MODEL_LEN="1"),
                            stdout=open(VLLM_LOG, "w"), stderr=subprocess.STDOUT, start_new_session=True)


def metric(text, name):
    return sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
               if line.startswith(name) and line[len(name)] in " {")


def status_line():
    m = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=5).read().decode()  # noqa: F821
    queries = metric(m, "vllm:prefix_cache_queries_total")
    hit = metric(m, "vllm:prefix_cache_hits_total") / queries if queries else 0.0
    return (f"运行中 {metric(m, 'vllm:num_requests_running'):.0f} | 排队 {metric(m, 'vllm:num_requests_waiting'):.0f}"
            f" | KV 占用 {metric(m, 'vllm:kv_cache_usage_perc'):.0%} | 前缀缓存命中 {hit:.0%}")


def main():
    if healthy():
        say("vLLM 已在运行，接管监控")
    else:
        say("[1/3] 安装 vLLM")
        run(["pip", "install", "-q", "-U", "uv"])
        run(["uv", "pip", "install", "--system", "-q", "-U", "vllm", "huggingface_hub[hf_xet]"])
        say("[2/3] 下载模型（约 31 GB）")
        run(["hf", "download", MODEL_ID, "--revision", MODEL_REVISION, "--local-dir", MODEL_DIR],
            env_extra={"HF_HUB_DISABLE_PROGRESS_BARS": "1"})
        say(f"[3/3] 启动 vLLM（上下文 {MAX_MODEL_LEN:,}，加载和编译需要几分钟）")
        proc = start_vllm()
        deadline = time.time() + 1800
        while not healthy():
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM 已退出（code {proc.returncode}），日志末尾：\n{tail(VLLM_LOG)}")
            if time.time() > deadline:
                raise TimeoutError(f"vLLM 30 分钟内没有就绪，日志末尾：\n{tail(VLLM_LOG)}")
            time.sleep(5)
    say("READY")
    while True:
        if not healthy():
            raise RuntimeError(f"vLLM 不再响应，日志末尾：\n{tail(VLLM_LOG)}")
        say(status_line())
        time.sleep(60)


stop = threading.Event()


def beat():
    while not stop.is_set():
        HEARTBEAT.write_text(str(time.time()))
        stop.wait(15)


beater = threading.Thread(target=beat, daemon=True)
beater.start()
try:
    main()
finally:
    stop.set()
    beater.join()
    HEARTBEAT.unlink(missing_ok=True)
