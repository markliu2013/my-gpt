---
title: "I Trained a GPT From Scratch on CPU in 5 Seconds — and Shipped It to Hugging Face"
published: false
description: "A 120,640-parameter GPT-2 built from zero: byte-level tokenizer, hand-written GGUF, Q4_K_M quantization via Ollama, and every trap I hit along the way."
tags: gpt, llm, python, tutorial
---

> A 120k-parameter toy that can only parrot 60 lines of Chinese dialogue — yet building it end to end made every step from corpus to release click into place.

---

## 0. TL;DR

- **Size**: 120,640 parameters, a 2-layer Transformer decoder, 64-token context
- **Training**: 60 lines of Chinese short-dialogue corpus, 600 steps, under 5 seconds on CPU, loss 5.577 → 0.102
- **Artifacts**: a `model.safetensors` that `transformers` can load directly, plus two GGUF files (F16 and Q4_K_M) that both run in Ollama
- **Published**: live on Hugging Face Hub — [`markliu2013/moneynote-gpt`](https://huggingface.co/markliu2013/moneynote-gpt) (inference files only, no source or training data)
- **Source code**: open-sourced on GitHub — <https://github.com/markliu2013/my-gpt>

What can it do? Things like this:

```
今天天气 (today's weather) -> 今天天气很好。 (Today's weather is nice.)
人工 (artificial)          -> 人工智能是什么？ (What is artificial intelligence?)
我叫 (my name is)          -> 我叫小明。 (My name is Xiaoming.)
```

That's it. It is not a usable chatbot; it just memorized the training corpus. **But every link in the chain — corpus, tokenizer, model, training, format conversion, GGUF export, quantization, Ollama loading, publishing — is written by hand, and I can explain why each one is done the way it is.**

This post is the full record of that route, including every trap that stopped me. If you also want to run "from zero to published" yourself, following along should save you about half the landmines.

---

## 1. Why build a "useless" model from scratch

Normally we load models with `transformers`, run GGUF with llama.cpp, and chat through Ollama — everything is so smooth that we forget to ask basic questions:

- How does a PyTorch `state_dict` become a `model.safetensors` that Hugging Face recognizes?
- Which model tensor does `blk.0.attn_qkv.weight` in a GGUF file correspond to? Why must some tensors stay F32?
- What does "Q4_K_M" actually quantize? What happens when you quantize a tiny model?
- A tokenizer is just a JSON file — why does the model go mute when the format changes?

The most direct way to answer these is not reading docs, but **building a model small enough to see through completely, yet structurally correct, and walking it through its whole lifecycle**.

So my goals were:

1. Write the model myself (GPT-2 decoder, no `transformers` model code);
2. No pretrained weights — random initialization only;
3. Every artifact — training, export, quantization, runtime, upload — must be independently verifiable.

---

## 2. The pipeline at a glance

```
data/conversations.txt
        │  train.py (random init + 600 steps)
        ▼
checkpoint/tiny-gpt.pt ──► generate.py (local generation check)
        │  build_release.py (one-shot build + automatic verification)
        ▼
release/
├── README.md                  model card
├── config.json                HF GPT2Config
├── tokenizer.json             byte-level GPT-2 tokenizer
├── tokenizer_config.json
├── model.safetensors          fp32 weights, loadable by GPT2LMHeadModel
└── gguf/
    ├── moneynote-gpt-f16.gguf      250,752 bytes
    └── moneynote-gpt-q4_k_m.gguf   111,136 bytes
        │
        ├──► ollama create / run (local inference)
        └──► upload_hf.py ──► huggingface.co/markliu2013/moneynote-gpt
```

Everything runs inside one Python 3.12 virtualenv; dependencies are just `torch`, `numpy`, `gguf`, `huggingface_hub`, `transformers>=5.0`, `safetensors`, plus an Ollama install.

---

## 3. Corpus and tokenizer: byte-level is the laziest sensible choice

### Corpus

`data/conversations.txt` is 60 lines, one short dialogue/sentence per line, UTF-8, 1,441 bytes total. During training each line gets an appended EOS and counts as one independent document.

### Tokenizer

I didn't train BPE. I chose **byte-level tokenization**: each token is one UTF-8 byte, vocabulary = 256 bytes + 1 EOS = 257 tokens. The byte-to-token-string mapping reuses GPT-2's `bytes_to_unicode()`, so the generated vocab is natively GPT-2-compatible and llama.cpp can tokenize with it correctly.

The cost is obvious: **one Chinese character = 3 UTF-8 bytes = 3 tokens**. A 64-token context holds only about 21 Chinese characters.

The benefits are equally obvious: zero training, zero merge rules, a vocab file that always has 257 entries — and later, when exporting GGUF, I can write it straight into the `tokenizer.ggml.model = "gpt2"` format.

> Quite a few traps later were related to "byte-level" — e.g. during sampling, each Chinese character needs 3 consecutive correct byte samples; one wrong byte in the middle produces garbled `�`.

---

## 4. The model: hand-written GPT-2, with the parameter count worked out by hand

It's a standard GPT-2 decoder-only structure:

| Item | Value |
|---|---|
| Layers `n_layer` | 2 |
| Heads `n_head` | 2 |
| Embedding dim `n_embd` | 64 |
| FFN inner dim | 256 (`4 * n_embd`) |
| Context `block_size` | 64 |
| Vocab | 257 |
| Normalization | LayerNorm (eps=1e-5) |
| Activation | GELU (tanh approximation) |
| Positional encoding | Learned absolute (64 × 64) |
| Output layer | Tied with `wte` |

The 120,640 parameters can be counted by hand:

```
wte (257×64)             = 16,448
wpe (64×64)              =  4,096
ln_f (64×2)              =    128
per Block:
  ln_1 (128) + c_attn (64×192+192=12,480) + c_proj (64×64+64=4,160)
  + ln_2 (128) + c_fc (64×256+256=16,640) + mlp.c_proj (256×64+64=16,448)
  = 49,984
two layers               = 99,968
total                    = 16,448 + 4,096 + 128 + 99,968 = 120,640
```

Why am I confident writing it myself? Because GPT-2 is simple enough, and it *is* the same architecture as llama.cpp's `gpt2` and Hugging Face's `GPT2LMHeadModel` — so exporting to GGUF or safetensors later requires no "translation", just **renaming and re-layouting**.

---

## 5. Training: 4.8 seconds on CPU, loss 5.58 → 0.10

Plain next-token prediction: slice random windows of length 64 from the 1,441-token stream, batch size 16, AdamW (lr 3e-3, weight decay 0.01, grad clip 1.0), 600 steps, `seed=42`.

Loss trajectory:

| step | loss |
|---|---|
| 1 | 5.577 |
| 50 | 1.980 |
| 150 | 0.676 |
| 300 | 0.188 |
| 450 | 0.128 |
| 600 | **0.102** |

The initial loss of 5.577 is essentially `ln(257) ≈ 5.55`, confirming a sane random init; after 600 steps it's 0.10, meaning the model has memorized the 60-line corpus fairly well.

Outputs land in `checkpoint/`: `tiny-gpt.pt` (weights + config + loss), `loss.csv`, `samples.txt`, tokenizer files. The whole checkpoint is 492 KB.

---

## 6. First hurdle: export a format Hugging Face can load

Looks trivial — just save a safetensors file — but a self-written model and HF's `GPT2LMHeadModel` disagree in three places. Miss one and the weights are silently off:

1. **Linear vs Conv1D layout is reversed.** My `nn.Linear` weights are `[out, in]`, while HF GPT-2 uses `Conv1D` with `[in, out]` weights. So four weights — `c_attn`, `c_proj`, `mlp.c_fc`, `mlp.c_proj` — must be transposed.
2. **Key prefix.** All HF weights live under `transformer.` (e.g. `transformer.h.0.attn.c_attn.weight`).
3. **Drop the tied `lm_head.weight`.** `lm_head` and `wte` share one storage; transformers re-ties them on load, and safetensors refuses two names sharing one storage — keeping it hard-errors.

`config.json` has one easy-to-miss detail: `n_inner` must be `4 * n_embd = 256`, activation `gelu_new` (tanh approximation), and `tie_word_embeddings: true`.

### The tokenizer trap (transformers 5.x)

To generate `tokenizer.json` I used `GPT2Tokenizer(vocab=dict, merges=[])`. In transformers 5.x, the old `vocab_file=` argument yields an empty vocabulary. After saving, I also set `tokenizer_class` to `GPT2TokenizerFast` and `model_max_length` to 64 in `tokenizer_config.json`.

### How do I know the conversion is correct?

Not by eyeballing — by checking against the reference: load with `GPT2LMHeadModel.from_pretrained("release")`, feed `今天天气`, and compare logits with the self-written model:

```
verify: tokenizer encode/decode matches ByteTokenizer
verify: GPT2LMHeadModel logits match (max abs diff 2.4e-06), params 120,640
```

Max absolute error 2.4e-6, parameter count 120,640 matches, `model.safetensors` is 485,192 bytes with 28 tensors. This step gives every later step a trustworthy anchor.

---

## 7. Second hurdle: hand-writing GGUF for Ollama

The normal route is `llama.cpp/convert_hf_to_gguf.py`. But since the architecture is literally GPT-2, I used `gguf-py`'s `GGUFWriter` to **write the file directly**: `arch="gpt2"`, metadata using llama.cpp's field names, tensors under llama.cpp's naming.

Key mappings:

| My state_dict | GGUF tensor name |
|---|---|
| `wte.weight` | `token_embd.weight` |
| `wpe.weight` | `position_embd.weight` |
| `ln_f.*` | `output_norm.*` |
| `h.N.ln_1.*` | `blk.N.attn_norm.*` |
| `h.N.attn.c_attn.*` | `blk.N.attn_qkv.*` |
| `h.N.attn.c_proj.*` | `blk.N.attn_output.*` |
| `h.N.mlp.c_fc.*` | `blk.N.ffn_up.*` |
| `h.N.mlp.c_proj.*` | `blk.N.ffn_down.*` |

Two very typical traps here:

**Trap 1: 1-D tensors must stay F32.** I first wrote everything as F16 and llama.cpp immediately complained:

```
unsupported types: dst: f32, src0: f32, src1: f16
```

LayerNorm weights and biases (1-D) participate in f32 ops inside llama.cpp. So the rule is: **2-D matrix weights in F16, all 1-D tensors in F32**. The final F16 GGUF tensor mix is `F16: 10 + F32: 18`, file size 250,752 bytes.

**Trap 2: `tokenizer.ggml.merges` cannot be empty.** A byte-level tokenizer has no BPE merges, but `gguf-py` skips empty arrays, and llama.cpp fails with `cannot find tokenizer merges in model file`. Fix: write a dummy merge `"\u0100 \u0100"` — neither token is in the vocab, so it can never match; it just satisfies the field-existence check.

---

## 8. Quantization: borrowing Ollama as the quantizer

There's no llama.cpp build on my machine, but Ollama is installed, so I let it quantize the F16 GGUF to Q4_K_M:

```bash
ollama create <temp-model-name> -f <temp-Modelfile> --quantize q4_K_M
```

The trick: copy the F16 GGUF into a temp dir, create a temporary model with that command, then locate the blob for the `application/vnd.ollama.image.model` layer in the manifest under `~/.ollama/models/manifests/...`, copy it out as the quantized GGUF, and `ollama rm` the temp model.

**One truth worth spelling out**: the file is named `q4_k_m`, but with `n_embd=64` many matrix rows are only 64 or 192 wide, which doesn't satisfy the 256-element blocks K-quant needs, so llama.cpp silently falls back to finer-grained types. The actual tensor mix:

| Type | Tensors |
|---|---|
| Q4_K | 1 |
| Q6_K | 1 |
| Q5_0 | 5 |
| Q8_0 | 2 |
| F16 | 1 |
| F32 | 18 |

So it's really a "mixed quantization produced by the Q4_K_M preset", shrinking 250,752 → 111,136 bytes. Ollama's `ollama show` still labels it Q4_K_M — the name is the preset, not a precise description.

---

## 9. Running in Ollama, and one counter-intuitive trap

The `Modelfile` is trivial:

```
FROM ./release/gguf/moneynote-gpt-f16.gguf
TEMPLATE """{{ .Prompt }}"""
PARAMETER temperature 0.8
PARAMETER top_k 40
PARAMETER num_ctx 64
```

```bash
ollama create moneynote-gpt -f Modelfile
ollama run moneynote-gpt "今天天气"    # prints: 很好。
```

**The counter-intuitive trap**: feed a complete sentence like `今天天气很好。` and the model will most likely emit EOS immediately — which looks like "it printed nothing". The corpus is one document per line ending in EOS, so the model learned "when you see a complete sentence, stop". **You must use a half-sentence / line prefix** (`今天天气`, `人工`, `我叫`) to see a continuation.

Also note: `ollama create` copies the GGUF into Ollama's own store, so whenever you regenerate `release/` you must re-run `ollama create` for the change to take effect.

---

## 10. Bonus: where LM Studio's garbled output came from

The same `q4_k_m.gguf` produced piles of `�` when dragged into LM Studio. It wasn't a broken tokenizer or a bad quantization — it was three problems stacked:

1. **Chat template mismatch.** LM Studio's default chat template (`### Instruction: ... ### Response:`) was applied to a model trained only on raw prefix completion — completely out of distribution. Clearing the prompt template and using plain completion mode fixes it.
2. **Byte-level sampling is fragile.** One Chinese character is 3 bytes; any single wrong byte sample is invalid UTF-8 and renders as `�`. At temperature 0.8, 8 of 40 seeds produced garbage; at temperature 0–0.1, 40/40 were clean. In LM Studio, set Temperature 0–0.1 and Repeat Penalty 1.0 (the default 1.1 actually hurts byte-level models).
3. **Background requests exceed the context.** `num_ctx` is only 64, and LM Studio's "AI-generated Chat Names" sends a ~291-token background request after every reply, hitting 400 `exceed_context_size_error`. Turn that feature off in settings.

This deserves its own section because it shows one thing clearly: **having correct weights only means the model can compute; if input format, templates, context length, or sampling params mismatch anywhere, the user experience is simply "broken".**

---

## 11. Publishing to Hugging Face Hub

The release folder `release/` *is* the root of the HF repo: 7 files, ~840 KB total. I wrote `upload_hf.py` for this:

- Validates the 7 required files before uploading (`README.md`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors`, both GGUFs); any missing file errors out and tells you to run `build_release.py`;
- `--dry-run` only lists local files, no login, no network;
- Real upload prints `[1/6]`…`[6/6]` step logs, per-file progress and timing, and a heartbeat every 5 seconds while a network call is in flight;
- At the end it re-reads the remote file listing and checks byte sizes one by one — so you never "think it uploaded".

All 7 files reported `OK` in testing. Repo: <https://huggingface.co/markliu2013/moneynote-gpt>.

Only inference files are uploaded — no source, corpus, or checkpoint (source lives separately on GitHub: <https://github.com/markliu2013/my-gpt>). For a teaching project, that keeps the repo clean and avoids leaking internal names like `tiny-gpt.pt`.

Two small lessons:

- Use a token with write scope and **never type it in plain text in a terminal** — it can linger in shell history, logs, or screenshots. If it leaks, revoke and recreate it on the HF settings page, then switch to `hf auth login` or a system environment variable. And never write tokens into scripts or repo files.
- On Windows CMD, `env=HF_TOKEN=...` does nothing useful (it assigns to a variable named `env`). Use `set HF_TOKEN=...`, or `export` in Git Bash.

---

## 12. Trap cheat sheet (worth bookmarking)

| Symptom | Cause / Fix |
|---|---|
| llama.cpp: `unsupported types: dst: f32, src0: f32, src1: f16` | A 1-D tensor (LayerNorm/bias) was written as F16 in GGUF; keep 1-D F32 |
| llama.cpp: `cannot find tokenizer merges in model file` | `tokenizer.ggml.merges` cannot be empty; write dummy merge `"\u0100 \u0100"` |
| Ollama outputs nothing / only the prompt | Prompt was a complete sentence; use a line prefix |
| `GPT2LMHeadModel` logits mismatch | Check Linear transposes, `transformer.` prefix, and that `lm_head` was dropped |
| transformers 5.x tokenizer has an empty vocab | Use `GPT2Tokenizer(vocab=dict, merges=[])`, not `vocab_file=` |
| `ollama quantize failed` | Ollama not running or older than 0.32 (no `create --quantize`) |
| LM Studio prints `�` or context-length errors | Clear chat template + lower temperature + disable AI auto-naming |
| Upload says files are missing | Run `build_release.py` first to produce a complete `release/` |

---

## 13. So what did I actually get out of this?

The numbers are almost comically small: 120k parameters, 5 seconds of training, ~800 KB of release files. But walking the whole route gave me real intuition about a few things:

- **A model is just a pile of named, shaped, typed tensors.** From `tiny-gpt.pt` to `model.safetensors` to GGUF, what changes is naming and layout — the numbers stay the same.
- **Format conversion must be verifiable.** I didn't trust the conversion because it "looked right"; I trusted it because logits matched to 2.4e-6 and the tokenizer roundtrip assertion passed. That's what made it safe to keep going.
- **The user-experience bottleneck is often not the model.** The same GGUF works fine in Ollama with a raw prompt, and produces a screen of garbage in LM Studio because of templates and context limits. Every link affects the final impression.
- **Tiny models magnify effects that are invisible at scale.** The fragility of byte-level sampling ("three samples per Chinese character") is imperceptible on a large model, yet becomes the main problem here.

If you want to try it yourself, go in this order: **get the loss down → get local generation working → get `transformers` loading → get Ollama running → publish last.** Give each step a quantitative acceptance check; when it fails, stop there — don't carry the bug forward.

Next up: expanding the corpus (60 lines → a few thousand), scaling the model, and instruction fine-tuning — at which point `tokenizer.chat_template` and context length will finally deserve serious attention.

---

## 14. Reproduce it

- Source code: <https://github.com/markliu2013/my-gpt>
- Published model: <https://huggingface.co/markliu2013/moneynote-gpt>
- Core files in the project:
  - `config.py` / `tokenizer.py` / `model.py` / `dataset.py`
  - `train.py` / `generate.py` / `export_gguf.py` / `build_release.py` / `upload_hf.py`
  - `Modelfile` / `MODEL_CARD.md` / `data/conversations.txt`
- Environment: Python 3.12 + CPU PyTorch + Ollama 0.32+, deps in `requirements.txt`
- The full set of commands, acceptance criteria per step, and parameter tables live in `OPERATIONS.md` and `COMMANDS.md` in the repo.

> If this saved you one trap, or inspired you to build your own "useless" model from scratch, say hi in the comments. Next post might be about what happens to this little model after more data and instruction tuning.
