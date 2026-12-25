# 命令说明

所有命令都在**项目根目录** `20-full-gpt/` 下执行。
已使用父目录共享虚拟环境 `../.venv`（Python 3.12 + torch CPU），项目内不再单独建 `.venv`。
统一用 `../.venv/Scripts/python` 调用（PowerShell / Git Bash 通用；macOS/Linux 换成 `../.venv/bin/python`）。

## 0. 环境（仅首次或换机器）

```bash
# 检查依赖是否齐全
../.venv/Scripts/python -c "import torch, numpy, gguf, huggingface_hub, transformers, safetensors; print('ok')"

# 缺依赖时安装
../.venv/Scripts/python -m pip install -r requirements.txt
```

外部工具：`ollama`（加载 GGUF 运行；`build_release.py` 还用它把 F16 量化成 Q4_K_M，需要 0.32+ 且服务已启动）；`git` 可选。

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

## 3. 构建发布目录 release/（上传用）

```bash
../.venv/Scripts/python build_release.py
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | `checkpoint/tiny-gpt.pt` | 输入 checkpoint |
| `--out-dir` | `release` | 发布目录（内容 = HF 仓库根目录） |
| `--name` | `moneynote-gpt` | 对外模型名（GGUF 文件名与元数据） |

产物（`release/`，git 忽略，只保留 `.gitkeep`）：

```
README.md                      MODEL_CARD.md 的副本
config.json                    HF GPT2LMHeadModel 配置
tokenizer.json                 字节级 GPT-2 分词器（transformers 5 生成）
tokenizer_config.json
model.safetensors              fp32 原始权重（Linear 转置为 HF Conv1D、lm_head 去重、加 transformer. 前缀）
gguf/moneynote-gpt-f16.gguf    F16 GGUF（250,752 字节）
gguf/moneynote-gpt-q4_k_m.gguf Q4_K_M 预设 GGUF（111,136 字节，经 Ollama 量化）
```

流程：写 safetensors/config/tokenizer → 写 F16 GGUF → 用临时 Ollama 模型执行
`ollama create --quantize q4_K_M` 并从 Ollama blob 复制出量化 GGUF（随后删除临时模型）→ 复制模型卡 →
自动用 `transformers` 的 `GPT2LMHeadModel` 与 `AutoTokenizer` 加载校验 logits/分词结果。

单独导出 F16 GGUF（一般不用，`build_release.py` 会调用它）：

```bash
../.venv/Scripts/python export_gguf.py
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | `checkpoint/tiny-gpt.pt` | 输入 checkpoint |
| `--out` | `release/gguf/moneynote-gpt-f16.gguf` | GGUF 输出路径 |
| `--name` | `moneynote-gpt` | 写入 GGUF `general.name` 的名字 |

## 4. Ollama 加载与运行

```bash
ollama create moneynote-gpt -f Modelfile   # 首次或重新 build_release.py 后执行
ollama list                                # 查看模型
ollama run moneynote-gpt "今天天气"         # 命令行生成（非交互模式只输出续写）
```

Modelfile：`FROM ./release/gguf/moneynote-gpt-f16.gguf`、`TEMPLATE "{{ .Prompt }}"`、
`temperature 0.8`、`top_k 40`、`num_ctx 64`。
用 Q4_K_M：把 Modelfile 第一行改成 `FROM ./release/gguf/moneynote-gpt-q4_k_m.gguf` 后重新 `ollama create`。

交互式运行（输入 `/exit` 退出）：

```bash
ollama run moneynote-gpt
```

走 API 查看干净输出：

```bash
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"moneynote-gpt","prompt":"今天天气","stream":false}'
```

其他管理命令：

```bash
ollama show moneynote-gpt               # 查看模型信息（架构 gpt2 / 121K / 64 context / quantization）
ollama rm moneynote-gpt                 # 删除模型（不删 release/ 里的 GGUF）
ollama serve                            # 服务未启动时手动启动
```

## 5. 上传 Hugging Face Hub

```bash
# 准备有 write 权限的 token（二选一）
set HF_TOKEN=hf_xxx                     # Windows CMD；PowerShell 用 $env:HF_TOKEN="hf_xxx"
../.venv/Scripts/hf.exe auth login      # 或交互式登录，凭据会被缓存

../.venv/Scripts/python upload_hf.py
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--repo-id` | 环境变量 `HF_REPO_ID`，否则 `markliu2013/moneynote-gpt` | 目标仓库 |
| `--export-dir` | `release` | 上传的本地目录 |
| `--private` | 关 | 创建/更新为私有仓库 |
| `--log-file` | `upload_hf.log` | 日志文件（追加写入，含时间戳/每步/每文件进度） |
| `--dry-run` | 关 | 只检查本地 release 文件并打印清单，不登录不上传 |

上传过程按 `[1/6]`…`[6/6]` 输出步骤日志并逐文件上传（`[i/7] 上传 xxx` → `完成 xxx（耗时/速度/commit）`）；
网络请求超过 5 秒会有 `仍在进行中（已耗时 Ns）` 心跳提示。全部完成后会回读远端文件列表核对大小。
上传前会校验 `release/` 必须包含：
`README.md`、`config.json`、`tokenizer.json`、`tokenizer_config.json`、`model.safetensors`、
`gguf/moneynote-gpt-f16.gguf`、`gguf/moneynote-gpt-q4_k_m.gguf`，缺任何一个都会报错并提示先跑 `build_release.py`。
上传时忽略 `.gitkeep`。完成后访问 `https://huggingface.co/markliu2013/moneynote-gpt`。
仓库已存在且有占位 README 时，`README.md` 会被覆盖为完整模型卡。

## 6. 一键串起来

```bash
../.venv/Scripts/python train.py && \
../.venv/Scripts/python build_release.py && \
ollama create moneynote-gpt -f Modelfile && \
ollama run moneynote-gpt "今天天气"
```

## 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `unsupported types: dst: f32, src0: f32, src1: f16` | GGUF 里 1D 张量被写成了 F16；保持 `export_gguf.py` 中 1D 张量 F32 |
| `cannot find tokenizer merges in model file` | `tokenizer.ggml.merges` 不能为空；脚本已写入占位 merge，不要删 |
| Ollama 输出为空 / 只有 prompt | prompt 用了完整句；改用行前缀（如 `今天天气`、`人工`、`我叫`） |
| `ollama` 连不上服务 | 先运行 `ollama serve`，或打开 Ollama 桌面端 |
| `build_release.py` 报 `ollama quantize failed` | 需要 `ollama` 已启动且支持 `ollama create --quantize`（0.32+）；临时模型名 `moneynote-gpt-q4build-<pid>` 会自动清理 |
| `build_release.py` 报 `GPT2LMHeadModel logits match` 断言失败 | safetensors 转换有误（检查 Linear 转置/键名前缀/`lm_head` 去重） |
| `upload_hf.py` 报 `release/ is incomplete` | 先运行 `../.venv/Scripts/python build_release.py` |
| `upload_hf.py` 报需要 token / 401 | 设置 `HF_TOKEN`（write 权限）或 `hf auth login`；token 必须能写 `markliu2013/moneynote-gpt` |
