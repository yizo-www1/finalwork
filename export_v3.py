import torch
import torch.nn as nn
import json
import math
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 关键：所有操作必须对旧版 ONNX 友好
# 不用 bmm，改用 matmul
# 不用 reshape，改用 view 或 flatten
# ============================================

class TinyTransformerV3(nn.Module):
    def __init__(self, embed_dim=8, ffn_dim=16, seq_len=4, num_classes=2):
        super().__init__()
        self.embed_dim = embed_dim
        self.seq_len = seq_len

        # Attention 权重矩阵（合并 Q/K/V）
        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_o = nn.Linear(embed_dim, embed_dim, bias=False)

        # FFN
        self.ffn1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.ffn2 = nn.Linear(ffn_dim, embed_dim, bias=True)

        # 分类头（输入是展平后的序列）
        self.classifier = nn.Linear(embed_dim * seq_len, num_classes, bias=True)

    def forward(self, x):
        # x: [1, seq_len, embed_dim]
        B, S, D = x.shape[0], x.shape[1], x.shape[2]

        # Attention
        Q = self.W_q(x)  # [1, S, D]
        K = self.W_k(x)  # [1, S, D]
        V = self.W_v(x)  # [1, S, D]

        # scores: [1, S, S]
        scale = float(D) ** 0.5
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale

        # 用 relu 代替 softmax（EZKL 更友好）
        attn = torch.relu(scores)

        # context: [1, S, D]
        context = torch.matmul(attn, V)
        context = self.W_o(context)

        # FFN（逐位置）
        out = torch.relu(self.ffn1(context))
        out = torch.relu(self.ffn2(out))

        # 展平 + 分类
        out = out.flatten(1)  # [1, S*D]
        return self.classifier(out)


# 超参数
EMBED_DIM = 8
FFN_DIM = 16
SEQ_LEN = 4
NUM_CLASSES = 2

model = TinyTransformerV3(
    embed_dim=EMBED_DIM,
    ffn_dim=FFN_DIM,
    seq_len=SEQ_LEN,
    num_classes=NUM_CLASSES
)
model.eval()

dummy_input = torch.randn(1, SEQ_LEN, EMBED_DIM)

print(f"模型参数量: {sum(p.numel() for p in model.parameters())}")
with torch.no_grad():
    output = model(dummy_input)
    print(f"输出形状: {output.shape}")
    print(f"输出: {output.numpy().tolist()}")

# ============================================
# 关键：强制使用旧版导出引擎
# ============================================
print("\n正在导出 ONNX（旧版引擎）...")

# 临时降级导出器
import torch.onnx
torch.onnx.export(
    model,
    dummy_input,
    "transformer_v3.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=12,
    do_constant_folding=True,
    export_params=True,
    dynamo=False,          # 强制旧引擎
    dynamic_axes=None
)

# 验证算子和 opset
import onnx
onnx_model = onnx.load("transformer_v3.onnx")
ops = set(node.op_type for node in onnx_model.graph.node)
opset = onnx_model.opset_import[0].version
print(f"使用的算子: {sorted(ops)}")
print(f"opset version: {opset}")

# 生成 input.json
input_data = dummy_input.detach().numpy().flatten().tolist()
with open("transformer_v3_input.json", "w") as f:
    json.dump({"input_data": [input_data]}, f)

print("\n✅ transformer_v3.onnx 已生成")
print("✅ transformer_v3_input.json 已生成")

if opset <= 17:
    print(f"✅ opset {opset} 在 EZKL 兼容范围内")
else:
    print(f"⚠️  opset {opset} 可能过高，需要进一步处理")

