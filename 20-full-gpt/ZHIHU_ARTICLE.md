# 不加载任何预训练权重，我在 CPU 上花 5 秒训练了一个 GPT，还把它发到了 Hugging Face

> 一个 12 万参数、只会复述 60 行语料的"废柴"小模型，却让我把大模型从语料到发布的每一环都亲手摸了一遍。

---

## 0. 先说结论：这东西到底能干什么

- **规模**：120,640 个参数，2 层 Transformer Decoder，上下文 64 token
- **训练**：60 行中文短对话语料，600 步，CPU 上不到 5 秒，loss 从 5.577 降到 0.102
- **产物**：一份 `transformers` 能直接加载的 `model.safetensors`，两个 GGUF（F16 和 Q4_K_M），都能用 Ollama 跑起来
- **发布**：已上传 Hugging Face Hub —— `markliu2013/moneynote-gpt`（只传推理文件，不传源码和语料）
- **完整代码**：开源在 GitHub —— <https://github.com/markliu2013/my-gpt>

它能做什么？举个例子：

```
今天天气 → 今天天气很好。
人工     → 人工智能是什么？
我叫     → 我叫小明。
```

就这。它不是一个能用的对话助手，只是把训练语料里的句子背了下来。**但整条链路——语料、分词器、模型、训练、格式转换、GGUF 导出、量化、Ollama 加载、上传发布——每一环都是自己写的，每一环都能说清楚为什么这么做。**

这篇文章就是这条路线的完整记录，包括所有把我卡住的坑。如果你也想亲手跑一遍"从零到发布"，照着走应该能少踩一半的雷。

---

## 1. 为什么要从零造一个"废柴"模型

平时我们用 `transformers` 加载模型、用 llama.cpp 跑 GGUF、用 Ollama 一行命令对话，一切都太顺了。顺到我们会忘记问几个基本问题：

- 权重是怎么从 PyTorch 的 `state_dict` 变成 Hugging Face 能认的 `model.safetensors` 的？
- GGUF 里的 `blk.0.attn_qkv.weight` 到底对应模型里的哪个张量？为什么有些张量必须保持 F32？
- 量化"Q4_K_M"到底量化了什么？小模型量化会发生什么？
- 分词器只是个 JSON，为什么换个格式模型就"哑巴"了？

要回答这些问题，最直接的办法不是读文档，而是**自己造一个小到能一眼看穿、但结构完全正确的模型，然后把它走完整个生命周期**。

所以我给自己定的目标很明确：

1. 模型结构自己写（GPT-2 decoder，不依赖 `transformers` 的模型代码）；
2. 不加载任何预训练权重，随机初始化；
3. 训练、导出、量化、运行、上传，每一步的产物都要能被独立验证。

---

## 2. 全链路长什么样

```
data/conversations.txt
        │  train.py（随机初始化 + 600 步训练）
        ▼
checkpoint/tiny-gpt.pt ──► generate.py（本地生成验证）
        │  build_release.py（一键构建 + 自动校验）
        ▼
release/
├── README.md                  模型卡
├── config.json                HF GPT2Config
├── tokenizer.json             字节级 GPT-2 分词器
├── tokenizer_config.json
├── model.safetensors          fp32 权重，GPT2LMHeadModel 可直接加载
└── gguf/
    ├── moneynote-gpt-f16.gguf      250,752 字节
    └── moneynote-gpt-q4_k_m.gguf   111,136 字节
        │
        ├──► ollama create / run（本地运行）
        └──► upload_hf.py ──► huggingface.co/markliu2013/moneynote-gpt
```

整套东西跑在父目录的一个 Python 3.12 虚拟环境里，依赖只有 `torch`、`numpy`、`gguf`、`huggingface_hub`、`transformers>=5.0`、`safetensors`，外加一个 Ollama。

---

## 3. 语料和分词器：字节级是最省事的选择

### 语料

`data/conversations.txt` 只有 60 行，一行一句短对话/短句，UTF-8 编码，总共 1,441 字节。训练时每行末尾自动追加 EOS，当作一篇独立文档。

### 分词器

我没有训 BPE，而是选了**字节级分词**：每个 token 就是一个 UTF-8 字节，词表 = 256 个字节 + 1 个 EOS，共 257 个 token。字节到 token 字符串的映射直接复用 GPT-2 的 `bytes_to_unicode()` 那套编码，所以生成的词表格式天然和 GPT-2 兼容，llama.cpp 也能正确分词。

代价很直观：**中文 1 个汉字 = 3 个 UTF-8 字节 = 3 个 token**。上下文长度 64 token，实际只能装下约 21 个汉字。

好处也很明显：零训练、零 merge 规则、词表文件永远只有 257 项，而且后面导 GGUF 时能直接按 `tokenizer.ggml.model = "gpt2"` 的格式写。

> 后来踩的不少坑都和"字节级"有关，比如采样时每个汉字要连续采对 3 个字节，中途错一个字节就是乱码 `�`。

---

## 4. 模型：手写 GPT-2，参数逐个算给你看

结构就是标准的 GPT-2 decoder-only：

| 项目 | 取值 |
|---|---|
| 层数 `n_layer` | 2 |
| 注意力头数 `n_head` | 2 |
| 隐藏维度 `n_embd` | 64 |
| FFN 中间维度 | 256（`4 * n_embd`） |
| 上下文 `block_size` | 64 |
| 词表 | 257 |
| 归一化 | LayerNorm（eps=1e-5） |
| 激活 | GELU（tanh 近似） |
| 位置编码 | 可学习绝对位置编码（64 × 64） |
| 输出层 | 与 `wte` 权重共享 |

120,640 个参数可以手算出来：

```
wte（257×64）            = 16,448
wpe（64×64）             =  4,096
ln_f（64×2）             =    128
每个 Block：
  ln_1（128）+ c_attn（64×192+192=12,480）+ c_proj（64×64+64=4,160）
  + ln_2（128）+ c_fc（64×256+256=16,640）+ mlp.c_proj（256×64+64=16,448）
  = 49,984
两层                     = 99,968
总计                     = 16,448 + 4,096 + 128 + 99,968 = 120,640
```

为什么敢自己写？因为 GPT-2 的结构足够简单，而且它和 llama.cpp 的 `gpt2` 架构、Hugging Face 的 `GPT2LMHeadModel` 是同一个东西——后面无论是导 GGUF 还是转 safetensors，都不需要"翻译"，只是**改名字和换布局**。

---

## 5. 训练：CPU 上 4.8 秒，loss 从 5.58 到 0.10

训练就是最朴素的 next-token prediction：从 1,441 个 token 的流里随机截 64 长度的窗口，batch size 16，AdamW（lr 3e-3，weight decay 0.01，梯度裁剪 1.0），跑 600 步，`seed=42`。

loss 下降过程：

| step | loss |
|---|---|
| 1 | 5.577 |
| 50 | 1.980 |
| 150 | 0.676 |
| 300 | 0.188 |
| 450 | 0.128 |
| 600 | **0.102** |

初始 loss 5.577 基本就是 `ln(257) ≈ 5.55`，说明随机初始化是正常的；600 步后降到 0.10，意味着模型已经把 60 行语料记得七七八八了。

产物保存在 `checkpoint/`：`tiny-gpt.pt`（权重+配置+loss）、`loss.csv`、`samples.txt`、词表文件。整个 checkpoint 492 KB。

---

## 6. 第一道坎：转成 Hugging Face 能加载的格式

这一步看着简单——不就是存个 safetensors 吗——但自实现模型和 HF 的 `GPT2LMHeadModel` 有三处对不上，少改一个，权重就静默错位：

1. **Linear 和 Conv1D 的布局相反**。我的 `nn.Linear` 权重是 `[out, in]`，而 HF GPT-2 用 `Conv1D`，权重是 `[in, out]`。所以 `c_attn`、`c_proj`、`mlp.c_fc`、`mlp.c_proj` 这四个权重必须转置。
2. **键名前缀**。HF 的权重全部在 `transformer.` 下（如 `transformer.h.0.attn.c_attn.weight`）。
3. **权重共享的 `lm_head.weight` 要去掉**。`lm_head` 和 `wte` 共享同一块存储，transformers 加载时会自动重新绑定；而 safetensors 不允许两个名字指向同一存储，不删会直接报错。

`config.json` 也有一处容易忽略：`n_inner` 要写 `4 * n_embd = 256`，激活写 `gelu_new`（对应 tanh 近似），并声明 `tie_word_embeddings: true`。

### 分词器的坑（transformers 5.x）

生成 `tokenizer.json` 时我用了 `GPT2Tokenizer(vocab=dict, merges=[])`。在 transformers 5.x 里如果照旧传 `vocab_file=`，得到的会是一个空词表。保存后再手动把 `tokenizer_config.json` 里的 `tokenizer_class` 改成 `GPT2TokenizerFast`、`model_max_length` 设为 64。

### 怎么确认没转错？

不靠肉眼，靠对答案：用 `GPT2LMHeadModel.from_pretrained("release")` 加载，拿同一段输入 `今天天气`，和自实现模型比 logits：

```
verify: tokenizer encode/decode matches ByteTokenizer
verify: GPT2LMHeadModel logits match (max abs diff 2.4e-06), params 120,640
```

最大绝对误差 2.4e-6，参数量 120,640 对得上，`model.safetensors` 485,192 字节、28 个张量。这一步给了后面所有环节一个可信的锚点。

---

## 7. 第二道坎：手写 GGUF 给 Ollama 用

正常路线是 `llama.cpp/convert_hf_to_gguf.py` 把 HF 模型转成 GGUF。但既然模型结构就是 GPT-2，我干脆用 `gguf-py` 的 `GGUFWriter` **直接写文件**：`arch="gpt2"`，metadata 按 llama.cpp 的字段填，张量按 llama.cpp 的命名写。

几个关键映射：

| 我的 state_dict | GGUF 张量名 |
|---|---|
| `wte.weight` | `token_embd.weight` |
| `wpe.weight` | `position_embd.weight` |
| `ln_f.*` | `output_norm.*` |
| `h.N.ln_1.*` | `blk.N.attn_norm.*` |
| `h.N.attn.c_attn.*` | `blk.N.attn_qkv.*` |
| `h.N.attn.c_proj.*` | `blk.N.attn_output.*` |
| `h.N.mlp.c_fc.*` | `blk.N.ffn_up.*` |
| `h.N.mlp.c_proj.*` | `blk.N.ffn_down.*` |

这里踩了两个非常典型的坑：

**坑 1：1D 张量必须保持 F32。** 我一开始把所有权重都写成 F16，llama.cpp 直接报：

```
unsupported types: dst: f32, src0: f32, src1: f16
```

原因是 LayerNorm 权重、bias 这类 1D 张量在 llama.cpp 里是用 f32 参与运算的。所以规则是：**2D 矩阵权重用 F16，1D 张量全部 F32**。最终 F16 GGUF 的张量构成是 `F16: 10 + F32: 18`，文件 250,752 字节。

**坑 2：`tokenizer.ggml.merges` 不能为空。** 字节级分词没有 BPE merge，但 `gguf-py` 会跳过空数组，导致 llama.cpp 加载时报 `cannot find tokenizer merges in model file`。解决办法是写一个占位 merge `"\u0100 \u0100"`——这两个字符不在词表里，永远不会被匹配到，纯粹为了满足字段存在性检查。

---

## 8. 量化：借 Ollama 当量化器

本机没有编 llama.cpp，但既然装了 Ollama，就可以让它顺手把 F16 量化成 Q4_K_M：

```bash
ollama create <临时模型名> -f <临时Modelfile> --quantize q4_K_M
```

思路是：把 F16 GGUF 拷到临时目录，用这个命令建一个临时模型，然后去 `~/.ollama/models/manifests/...` 找到 manifest 里 `application/vnd.ollama.image.model` 那一层的 blob，拷出来就是量化后的 GGUF，最后 `ollama rm` 删掉临时模型。

**一个必须说清楚的真相**：文件名虽然叫 `q4_k_m`，但模型 `n_embd=64`，很多矩阵行宽只有 64 或 192，不满足 K-quant 需要的 256 元素分块，llama.cpp 会自动回退到更小的粒度。实际张量构成是：

| 类型 | 张量数 |
|---|---|
| Q4_K | 1 |
| Q6_K | 1 |
| Q5_0 | 5 |
| Q8_0 | 2 |
| F16 | 1 |
| F32 | 18 |

所以它其实是"以 Q4_K_M 预设跑出来的混合量化"，体积从 250,752 字节降到 111,136 字节。Ollama 的 `ollama show` 仍然会把它标成 Q4_K_M——名字是预设名，不是精确描述。

---

## 9. 用 Ollama 跑起来，以及一个反直觉的坑

`Modelfile` 很简单：

```
FROM ./release/gguf/moneynote-gpt-f16.gguf
TEMPLATE """{{ .Prompt }}"""
PARAMETER temperature 0.8
PARAMETER top_k 40
PARAMETER num_ctx 64
```

```bash
ollama create moneynote-gpt -f Modelfile
ollama run moneynote-gpt "今天天气"    # 输出：很好。
```

**反直觉的坑**：如果你拿一句完整的话当 prompt，比如 `今天天气很好。`，模型大概率直接输出 EOS，看起来就是"什么都没输出"。因为训练语料一行一篇、行尾是 EOS，模型学到的是"看到完整句子就该结束了"。**必须用半句/行前缀**（`今天天气`、`人工`、`我叫`）才能看到续写。

另外注意：`ollama create` 会把 GGUF 复制进 Ollama 自己的存储，所以每次重新生成 `release/` 之后，都要重新 `ollama create` 才会生效。

---

## 10. 番外：LM Studio 里的乱码是怎么来的

同样的 `q4_k_m.gguf` 拖进 LM Studio 却是一堆 `�`。排查下来不是分词器错、也不是量化坏，而是三个问题叠加：

1. **对话模板不匹配**。LM Studio 默认用 chat 模板（`### Instruction: ... ### Response:`）去套一个只训练过裸前缀补全的模型，输入分布完全不对。把 prompt template 清空、走纯补全模式就好。
2. **字节级模型的采样脆弱**。一个汉字 3 个字节，任何一个字节采错就是非法 UTF-8，显示为 `�`。温度 0.8 时 40 个种子里有 8 个出现乱码；温度降到 0~0.1 时 40/40 干净。建议 LM Studio 里 Temperature 0~0.1、Repeat Penalty 1.0（默认 1.1 对字节级模型反而有害）。
3. **后台请求超上下文**。`num_ctx` 只有 64，LM Studio 的 "AI-generated Chat Names" 每次回复后会发一个约 291 token 的后台请求，直接 400 `exceed_context_size_error`。在设置里把它关掉即可。

这一节值得单独写，是因为它说明了一件事：**模型权重对了，只代表它能算；输入格式、模板、上下文、采样参数任何一处不匹配，用户体验都是"坏了"**。

---

## 11. 发布到 Hugging Face Hub

发布目录 `release/` 就是 HF 仓库的根目录，只有 7 个文件、总计约 840 KB。我写了个 `upload_hf.py` 专门做这件事：

- 上传前校验 7 个必需文件（`README.md`、`config.json`、`tokenizer.json`、`tokenizer_config.json`、`model.safetensors`、两个 GGUF），缺一个就报错并提示先跑 `build_release.py`；
- `--dry-run` 只检查本地清单，不登录、不联网；
- 正式上传时打印 `[1/6]`…`[6/6]` 步骤日志、逐文件进度和耗时，网络请求超过 5 秒打印心跳；
- 全部传完后回读远端文件列表，逐个核对字节数——防止"以为传上去了"。

实测 7 个文件全部 `OK`，仓库地址：<https://huggingface.co/markliu2013/moneynote-gpt>。

只传推理文件，不传源码、语料和 checkpoint（源码单独开源在 GitHub：<https://github.com/markliu2013/my-gpt>）。对教学项目来说，这是让仓库保持干净、也避免把内部命名（`tiny-gpt.pt`）暴露出去的好习惯。

两个小教训：

- token 一定要用 write 权限的，并且**别在终端里明文敲出来**——命令历史、日志、截图里都可能留下；如果不小心暴露了，去 HF 设置页撤销重建，然后改用 `hf auth login` 或系统环境变量。也别把 token 写进任何脚本或仓库文件。
- 在 Windows CMD 里 `env=HF_TOKEN=...` 这种写法是无效的（会把值赋给名为 `env` 的变量），要么 `set HF_TOKEN=...`，要么直接在 Git Bash 里 `export`。

---

## 12. 踩坑清单（建议收藏）

| 现象 | 原因 / 处理 |
|---|---|
| llama.cpp 报 `unsupported types: dst: f32, src0: f32, src1: f16` | GGUF 里 1D 张量被写成 F16，LayerNorm/bias 必须 F32 |
| llama.cpp 报 `cannot find tokenizer merges in model file` | `tokenizer.ggml.merges` 不能为空，写占位 merge `"\u0100 \u0100"` |
| Ollama 输出为空 / 只有 prompt | prompt 用了完整句，改用行前缀 |
| `GPT2LMHeadModel` logits 对不上 | 检查 Linear 转置、`transformer.` 前缀、`lm_head` 是否去掉 |
| transformers 5.x 生成的分词器词表为空 | 用 `GPT2Tokenizer(vocab=dict, merges=[])`，别用 `vocab_file=` |
| `ollama quantize failed` | Ollama 未启动或版本低于 0.32（不支持 `create --quantize`） |
| LM Studio 输出 `�` 或报 context 超限 | 清空对话模板 + 降温度 + 关掉 AI 自动命名 |
| 上传报缺文件 | 先跑 `build_release.py` 生成完整 `release/` |

---

## 13. 所以，这件事的收获是什么

从数字上看，这个项目小得有点可笑：12 万参数、5 秒训练、800 多 KB 的发布文件。但走完之后我对这几件事有了实感：

- **"模型"就是一堆有名字、有形状、有精度的张量**。从 `tiny-gpt.pt` 到 `model.safetensors` 到 GGUF，变的是命名和布局，不变的是同一组数。
- **格式转换必须可验证**。我不是靠"看起来对"来相信转换成功，而是靠 logits 最大差 2.4e-6 和 tokenizer roundtrip 断言。这一步让我后面每一步都敢继续往下走。
- **用户体验的瓶颈往往不在模型**。同一个 GGUF，在 Ollama 里裸 prompt 一切正常，在 LM Studio 里因为模板和上下文限制就是满屏乱码。工程链路的每一环都会影响最终观感。
- **小模型放大了大模型里不明显的规律**。比如字节级分词下"一个汉字三次采样"的脆弱性，在大模型上几乎感知不到，在这里却成了主要问题。

如果你也想上手，建议就按这个顺序：**先让 loss 降下来 → 再让本地生成跑通 → 再让 transformers 能加载 → 再让 Ollama 能跑 → 最后发布**。每一步都设一个可量化的验收标准，错了就停在那一步，别往后带。

下一步我打算按阶段推进：扩语料（从 60 行到几千行）、调大模型规模和层数、做指令微调——到时候真正需要认真对待 `tokenizer.chat_template` 和上下文长度了。

---

## 14. 想复现的话

- 代码仓库：<https://github.com/markliu2013/my-gpt>
- 发布仓库：<https://huggingface.co/markliu2013/moneynote-gpt>
- 本地项目目录（核心文件）：
  - `config.py` / `tokenizer.py` / `model.py` / `dataset.py`
  - `train.py` / `generate.py` / `export_gguf.py` / `build_release.py` / `upload_hf.py`
  - `Modelfile` / `MODEL_CARD.md` / `data/conversations.txt`
- 环境：Python 3.12 + CPU 版 PyTorch + Ollama 0.32+，依赖见 `requirements.txt`
- 全流程命令、每一步的验收标准和完整参数表，项目里有 `OPERATIONS.md` 和 `COMMANDS.md` 可对照

> 如果这篇文章帮你少踩了一个坑，或者你也想从零造一个自己的"废柴"模型，欢迎在评论区交流。下一篇可能会写扩语料和指令微调之后，这个小模型会变成什么样。
