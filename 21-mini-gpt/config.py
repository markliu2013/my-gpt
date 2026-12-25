"""mini-gpt 全部超参数，集中在这里，方便对照实验时改一处。

模型规模刻意极小（十几万参数）：
    目标是「跑通 数据→训练→保存→GGUF→Ollama→HF 的完整流程」，
    不是训练出聪明的模型。流程通了之后，再回来放大这些数字。
"""

# ---------------- 路径 ----------------
DATA_PATH = "data/conversations.txt"       # 训练语料
VOCAB_PATH = "data/vocab.json"             # 字符词表（train.py 自动生成）
CHECKPOINT_PATH = "checkpoint/mini-gpt.pt" # 训练产出的权重
HF_DIR = "output/hf"                       # 导出成 Hugging Face 格式的目录
GGUF_PATH = "output/mini-gpt.gguf"         # 最终 GGUF 文件

# ---------------- 模型 ----------------
# 这是「LLaMA 简化版」架构（原因见 README）：
#   RMSNorm + RoPE + SwiGLU + 因果多头自注意力，无 bias，词嵌入与输出层共享权重。
BLOCK_SIZE = 64        # 上下文长度（最长的问答对也就 30 字左右）
N_LAYER = 2            # Transformer 层数
N_HEAD = 2             # 注意力头数
N_EMBD = 64            # 向量维度（head_dim = 32）
FFN_HIDDEN = 256       # SwiGLU 中间层宽度
ROPE_THETA = 10000.0   # RoPE 频率基数（LLaMA 标准值）
RMS_EPS = 1e-6         # RMSNorm 的 eps（与 HF/llama.cpp 默认值一致）

# ---------------- 训练 ----------------
BATCH_SIZE = 32
STEPS = 2000           # 语料只有一千多字，两千步足够「背下来」
LEARNING_RATE = 3e-3   # 小模型小数据，学习率可以大一些
LOG_EVERY = 100
SEED = 42
