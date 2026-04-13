import torch
import torch.nn as nn
import json
import math

# ============================================
# 定义最小 Transformer 模块
# ============================================

class SingleHeadAttention(nn.Module):
    """单头自注意力机制"""
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.scale = math.sqrt(embed_dim)

    def forward(self, x):
        # x: [batch, seq_len, embed_dim]
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # 注意力分数
        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale
        attn = torch.softmax(scores, dim=-1)

        # 加权求和
        out = torch.bmm(attn, V)
        return self.out_proj(out)


class TinyTransformerBlock(nn.Module):
    """最小 Transformer Block：Attention + FFN"""
    def __init__(self, embed_dim, ffn_dim):
        super().__init__()
        self.attention = SingleHeadAttention(embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # Self-attention + residual
        x = self.norm1(x + self.attention(x))
        # FFN + residual
        x = self.norm2(x + self.ffn(x))
        return x


class TinyTransformer(nn.Module):
    """完整的小型 Transformer"""
    def __init__(self, embed_dim=8, ffn_dim=16, seq_len=4, num_classes=2):
        super().__init__()
        self.block = TinyTransformerBlock(embed_dim, ffn_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)  # 全局平均池化
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # x: [batch, seq_len, embed_dim]
        x = self.block(x)
        # 池化: [batch, embed_dim, seq_len] -> [batch, embed_dim, 1]
        x = self.pool(x.transpose(1, 2)).squeeze(-1)
        return self.classifier(x)


# ============================================
# 导出模型
# ============================================

# 超参数（尽量小，方便 EZKL 处理）
EMBED_DIM = 8
FFN_DIM = 16
SEQ_LEN = 4
NUM_CLASSES = 2
BATCH_SIZE = 1

model = TinyTransformer(
    embed_dim=EMBED_DIM,
    ffn_dim=FFN_DIM,
    seq_len=SEQ_LEN,
    num_classes=NUM_CLASSES
)
model.eval()

# 创建示例输入
dummy_input = torch.randn(BATCH_SIZE, SEQ_LEN, EMBED_DIM)

print(f"模型参数量: {sum(p.numel() for p in model.parameters())}")
print(f"输入形状: {dummy_input.shape}")

with torch.no_grad():
    output = model(dummy_input)
    print(f"输出形状: {output.shape}")
    print(f"输出: {output.numpy().tolist()}")

# 导出 ONNX
torch.onnx.export(
    model,
    dummy_input,
    "transformer.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=11,
    dynamic_axes=None
)
print("\n✅ transformer.onnx 已生成")

# 生成 input.json
input_data = dummy_input.detach().numpy().flatten().tolist()
data = {"input_data": [input_data]}
with open("transformer_input.json", "w") as f:
    json.dump(data, f)
print("✅ transformer_input.json 已生成")
