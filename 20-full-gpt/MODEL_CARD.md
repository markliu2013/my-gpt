---
license: mit
language:
  - zh
library_name: gguf
pipeline_tag: text-generation
tags:
  - gpt2
  - gguf
  - from-scratch
  - tiny
---

# tiny-gpt

A tiny GPT-2 style language model trained **from scratch** (random initialization) on a
small Chinese dialogue corpus, as a teaching experiment to walk through the full LLM
lifecycle: train → save → GGUF → Ollama → Hugging Face Hub.

## Details

- Architecture: GPT-2 decoder (2 layers, 2 heads, 64-dim, 64-token context), ~100K params
- Tokenizer: byte-level (256 byte tokens + EOS), no BPE
- Training: PyTorch, next-token prediction, CPU
- File: `tiny-gpt.gguf` (F16), plus tokenizer files and config

## Usage

With Ollama:

```bash
ollama create tiny-gpt -f Modelfile   # FROM ./tiny-gpt.gguf, TEMPLATE "{{ .Prompt }}"
ollama run tiny-gpt "今天天气"
```

The model only learns statistical patterns of the tiny training corpus; it is not a
capable assistant. Expect memorized fragments, not real conversation.
