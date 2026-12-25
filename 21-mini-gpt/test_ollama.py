"""通过 Ollama HTTP API 测试装进 Ollama 的模型。

为什么不直接在命令行里 ollama run "...中文..."？
    Windows 控制台默认编码不是 UTF-8，中文经管道/参数传递容易乱码。
    走 HTTP API（JSON 天然 UTF-8）最稳。

前提：ollama serve 已运行，且已执行
    ollama create mini-gpt -f ollama\\Modelfile

用法：python test_ollama.py [提示词]
"""

import json
import sys
import urllib.request

PROMPT = sys.argv[1] if len(sys.argv) > 1 else "问：你好。\n答："

payload = {
    "model": "mini-gpt",
    "prompt": PROMPT,
    "stream": False,
    "options": {
        "num_predict": 40,
        "temperature": 0.8,
        "top_k": 20,
        "stop": ["\n"],
    },
}

req = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)

with urllib.request.urlopen(req, timeout=120) as resp:
    result = json.loads(resp.read().decode("utf-8"))

print("=== 提示 ===")
print(PROMPT)
print("=== 模型回答 ===")
print(result["response"])
print(f"(eval {result.get('eval_count')} tokens, "
      f"{result.get('eval_count', 0) / max(result.get('eval_duration', 1) / 1e9, 1e-9):.1f} tokens/s)")
