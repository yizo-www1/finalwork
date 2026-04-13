import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import math

class SingleHeadAttention(nn.Module):
    """去掉 Softmax，改用 EZKL 友好的近似"""
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.scale = math.sqrt(embed_dim)

    def forward(self, x):
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale
        # 用 relu 代替 softmax（EZKL 更友好）
        attn = torch.relu(scores)
        out = torch.bmm(attn, V)
        return self.out_proj(out)


class TinyTransformerV2(nn.Module):
    """去掉 LayerNorm，改用简单结构"""
    def __init__(self, embed_dim=8, ffn_dim=16, seq_len=4, num_classes=2):
        super().__init__()
        self.embed_dim = embed_dim
        self.seq_len = seq_len

        self.attention = SingleHeadAttention(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, embed_dim),
            nn.ReLU()
        )
        # 展平后分类
        self.classifier = nn.Linear(embed_dim * seq_len, num_classes)

    def forward(self, x):
        # x: [batch, seq_len, embed_dim]
        x = self.attention(x)
        x = self.ffn(x)
        # 展平: [batch, seq_len * embed_dim]
        x = x.reshape(x.shape[0], -1)
        return self.classifier(x)


# 超参数
EMBED_DIM = 8
FFN_DIM = 16
SEQ_LEN = 4
NUM_CLASSES = 2

model = TinyTransformerV2(
    embed_dim=EMBED_DIM,
    ffn_dim=FFN_DIM,
    seq_len=SEQ_LEN,
    num_classes=NUM_CLASSES
)
model.eval()

dummy_input = torch.randn(1, SEQ_LEN, EMBED_DIM)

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
    "transformer_v2.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=11,
    dynamic_axes=None
)

# 验证导出的 ONNX 算子
import onnx
onnx_model = onnx.load("transformer_v2.onnx")
ops = set(node.op_type for node in onnx_model.graph.node)
print(f"\n使用的算子: {sorted(ops)}")
print(f"opset version: {onnx_model.opset_import[0].version}")

# 生成 input.json
input_data = dummy_input.detach().numpy().flatten().tolist()
with open("transformer_v2_input.json", "w") as f:
    json.dump({"input_data": [input_data]}, f)

print("\n✅ transformer_v2.onnx 已生成")
print("✅ transformer_v2_input.json 已生成")
