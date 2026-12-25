# 命令说明

所有命令都在**项目根目录** `20-full-gpt/` 下执行。
已使用父目录共享虚拟环境 `../.venv`（Python 3.12 + torch CPU），项目内不再单独建 `.venv`。
统一用 `../.venv/Scripts/python` 调用（PowerShell / Git Bash 通用；macOS/Linux 换成 `../.venv/bin/python`）。

## 0. 环境（仅首次或换机器）

```bash
# 检查依赖是否齐全
../.venv/Scripts/python -c "import torch, numpy, gguf, huggingface_hub; print('ok')"

# 缺依赖时安装
../.venv/Scripts/python -m pip install -r requirements.txt
```

外部工具：`ollama`（加载 GGUF 运行）；`git` 可选。

## 1. 训练

```bash
../.venv/Scripts/python train.py
```

默认读 `data/conversations.txt`，随机初始化模型，训练 600 步，保存到 `checkpoint/`。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data` | `data/conversations.txt` | 训练语料，一行一篇文档 |
| `--out` | `checkpoint` | 输出目录 |
| `--batch-size` | `16` | 批大小 |
| `--steps` | `600` | 训练步数 |
| `--lr` | `0.003` | 学习率 |
| `--weight-decay` | `0.01` | 权重衰减 |
| `--eval-interval` | `50` | 每隔多少步打印 loss |
| `--seed` | `42` | 随机种子 |

产物：`checkpoint/tiny-gpt.pt`（权重 + 配置）、`loss.csv`、`samples.txt`、词表文件。
示例：`../.venv/Scripts/python train.py --steps 1000 --lr 0.001`

## 2. 本地生成（验证保存/加载）

```bash
../.venv/Scripts/python generate.py --prompt "今天天气"
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | `checkpoint/tiny-gpt.pt` | checkpoint 路径 |
| `--prompt` | `今天天气` | 提示词，**用行前缀**（完整句后会直接输出 EOS） |
| `--max-new-tokens` | `64` | 最多生成 token 数（字节） |
| `--temperature` | `0.8` | 采样温度 |
| `--top-k` | `40` | 只从概率最高的 k 个 token 采样 |
| `--seed` | `0` | 随机种子 |

示例：`../.venv/Scripts/python generate.py --prompt "人工" --temperature 0.5 --top-k 20`

## 3. 导出 GGUF

```bash
../.venv/Scripts/python export_gguf.py
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | `checkpoint/tiny-gpt.pt` | 输入 checkpoint |
| `--out` | `export/tiny-gpt.gguf` | GGUF 输出路径 |
| `--out-dir` | `export` | 同目录打包词表、config、README（供上传 HF） |

产物：`export/tiny-gpt.gguf`、`config.json`、`vocab.json`、`merges.txt`、`tokenizer_config.json`、`special_tokens_map.json`、`README.md`。

## 4. Ollama 加载与运行

```bash
ollama create tiny-gpt -f Modelfile     # 首次或重新导出 GGUF 后执行
ollama list                             # 查看模型
ollama run tiny-gpt "今天天气"           # 命令行生成
```

Modelfile 参数：`temperature 0.8`、`top_k 40`、`num_ctx 64`、模板为原样 prompt。

交互式运行（输入 /exit 退出）：

```bash
ollama run tiny-gpt
```

走 API 查看干净输出（非交互模式不回显 prompt）：

```bash
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"tiny-gpt","prompt":"今天天气","stream":false}'
```

其他管理命令：

```bash
ollama show tiny-gpt                    # 查看模型信息
ollama rm tiny-gpt                      # 删除模型（不删导出的 GGUF）
ollama serve                            # 服务未启动时手动启动
```

## 5. 上传 Hugging Face Hub

```bash
# 准备有 write 权限的 token
set HF_TOKEN=hf_xxx                     # Windows CMD；PowerShell 用 $env:HF_TOKEN="hf_xxx"
../.venv/Scripts/python upload_hf.py --repo-id <你的用户名>/tiny-gpt
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--repo-id` | 环境变量 `HF_REPO_ID` | 目标仓库，如 `yourname/tiny-gpt` |
| `--export-dir` | `export` | 上传的本地目录（GGUF + 词表 + 模型卡） |
| `--private` | 关 | 创建私有仓库 |

上传后可访问 `https://huggingface.co/<用户名>/tiny-gpt`。

## 6. 一键串起来

```bash
../.venv/Scripts/python train.py && \
../.venv/Scripts/python export_gguf.py && \
ollama create tiny-gpt -f Modelfile && \
ollama run tiny-gpt "今天天气"
```

## 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `unsupported types: dst: f32, src0: f32, src1: f16` | GGUF 里 1D 张量被写成了 F16；保持 `export_gguf.py` 中 1D 张量 F32 |
| `cannot find tokenizer merges in model file` | `tokenizer.ggml.merges` 不能为空；脚本已写入占位 merge，不要删 |
| Ollama 输出为空 / 只有 prompt | prompt 用了完整句；改用行前缀（如 `今天天气`、`人工`、`我叫`） |
| `ollama` 连不上服务 | 先运行 `ollama serve`，或打开 Ollama 桌面端 |
| `upload_hf.py` 报需要 token | 设置 `HF_TOKEN`（write 权限），并传 `--repo-id` |
