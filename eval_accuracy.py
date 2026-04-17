import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 重新定义四个方案的模型
# ============================================

def relu_attn(scores):
    return torch.relu(scores)

def square_attn(scores):
    return scores ** 2

def poly_softmax(scores):
    scores = scores - scores.max(dim=-1, keepdim=True)[0]
    exp_approx = 1 + scores + (scores**2)/2 + (scores**3)/6
    exp_approx = torch.relu(exp_approx)
    denom = exp_approx.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return exp_approx / denom

def entmax_attn(scores):
    scores_shifted = scores - scores.max(dim=-1, keepdim=True)[0]
    threshold = scores_shifted.mean(dim=-1, keepdim=True)
    sparse = torch.relu(scores_shifted - threshold)
    denom = sparse.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return sparse / denom

class FlexTransformer(nn.Module):
    def __init__(self, embed_dim=16, ffn_dim=32, seq_len=8,
                 num_classes=2, attn_act='relu', ffn_act='relu'):
        super().__init__()
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.attn_act_name = attn_act
        self.ffn_act_name = ffn_act
        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_o = nn.Linear(embed_dim, embed_dim, bias=False)
        self.ffn1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.ffn2 = nn.Linear(ffn_dim, embed_dim, bias=True)
        self.classifier = nn.Linear(embed_dim * seq_len, num_classes, bias=True)

    def forward(self, x):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        scale = float(self.embed_dim) ** 0.5
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale

        if self.attn_act_name == 'relu':
            attn = relu_attn(scores)
        elif self.attn_act_name == 'square':
            attn = square_attn(scores)
        elif self.attn_act_name == 'poly_softmax':
            attn = poly_softmax(scores)
        elif self.attn_act_name == 'entmax':
            attn = entmax_attn(scores)

        context = torch.matmul(attn, V)
        context = self.W_o(context)
        out = self.ffn1(context)
        if self.ffn_act_name == 'relu':
            out = torch.relu(out)
        elif self.ffn_act_name == 'square':
            out = out ** 2
        out = self.ffn2(out)
        if self.ffn_act_name == 'relu':
            out = torch.relu(out)
        elif self.ffn_act_name == 'square':
            out = out ** 2
        out = out.flatten(1)
        return self.classifier(out)


# ============================================
# 对比真实 Softmax 和各方案的输出差异
# ============================================

class SoftmaxTransformer(nn.Module):
    """标准 Softmax Transformer（作为精度基准）"""
    def __init__(self, embed_dim=16, ffn_dim=32, seq_len=8, num_classes=2):
        super().__init__()
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_o = nn.Linear(embed_dim, embed_dim, bias=False)
        self.ffn1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.ffn2 = nn.Linear(ffn_dim, embed_dim, bias=True)
        self.classifier = nn.Linear(embed_dim * seq_len, num_classes, bias=True)

    def forward(self, x):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        scale = float(self.embed_dim) ** 0.5
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        context = self.W_o(context)
        out = torch.relu(self.ffn1(context))
        out = torch.relu(self.ffn2(out))
        out = out.flatten(1)
        return self.classifier(out)


EMBED_DIM = 16
FFN_DIM = 32
SEQ_LEN = 8
NUM_CLASSES = 2
N_SAMPLES = 1000  # 测试1000个随机样本

print("="*65)
print("📊 各激活方案与标准 Softmax 的输出差异分析")
print(f"   测试样本数: {N_SAMPLES}")
print("="*65)

configs = [
    ("A", "relu",        "relu",   "ReLU+ReLU（基线）"),
    ("B", "relu",        "square", "ReLU+Square"),
    ("C", "poly_softmax","relu",   "PolySoftmax+ReLU"),
    ("D", "entmax",      "relu",   "Entmax+ReLU"),
]

# 标准 Softmax 模型（作为参考基准）
ref_model = SoftmaxTransformer(EMBED_DIM, FFN_DIM, SEQ_LEN, NUM_CLASSES)
ref_model.eval()

print(f"\n{'方案':4} {'MAE vs Softmax':16} {'分类一致率':12} {'描述'}")
print("-"*65)

all_results = []

for scheme_id, attn_act, ffn_act, desc in configs:
    model = FlexTransformer(
        embed_dim=EMBED_DIM, ffn_dim=FFN_DIM,
        seq_len=SEQ_LEN, num_classes=NUM_CLASSES,
        attn_act=attn_act, ffn_act=ffn_act
    )
    # 共享权重，确保只有激活函数不同
    model.W_q.weight = ref_model.W_q.weight
    model.W_k.weight = ref_model.W_k.weight
    model.W_v.weight = ref_model.W_v.weight
    model.W_o.weight = ref_model.W_o.weight
    model.ffn1.weight = ref_model.ffn1.weight
    model.ffn1.bias   = ref_model.ffn1.bias
    model.ffn2.weight = ref_model.ffn2.weight
    model.ffn2.bias   = ref_model.ffn2.bias
    model.classifier.weight = ref_model.classifier.weight
    model.classifier.bias   = ref_model.classifier.bias
    model.eval()

    maes = []
    agreements = []

    with torch.no_grad():
        for _ in range(N_SAMPLES):
            x = torch.randn(1, SEQ_LEN, EMBED_DIM)
            ref_out = ref_model(x).numpy()
            our_out = model(x).numpy()
            mae = float(np.abs(ref_out - our_out).mean())
            maes.append(mae)
            # 分类一致率：argmax 是否相同
            agreements.append(
                int(np.argmax(ref_out) == np.argmax(our_out))
            )

    avg_mae = np.mean(maes)
    agreement_rate = np.mean(agreements) * 100

    print(f"  {scheme_id}   {avg_mae:.6f}           {agreement_rate:6.1f}%      {desc}")

    all_results.append({
        "scheme": scheme_id,
        "desc": desc,
        "mae_vs_softmax": round(float(avg_mae), 8),
        "classification_agreement": round(float(agreement_rate), 2),
    })

print("="*65)
print("\n说明：分类一致率 = 与标准 Softmax 预测结果相同的比例")
print("      MAE = 输出向量与 Softmax 输出的平均绝对误差")

with open("accuracy_results.json", "w") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
print("\n结果已保存到 accuracy_results.json")
