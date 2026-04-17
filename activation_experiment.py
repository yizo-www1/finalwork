import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import time
import ezkl
import asyncio
import nest_asyncio
import warnings
warnings.filterwarnings('ignore')

nest_asyncio.apply()
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)

# ============================================
# 各种 ZK 友好激活函数定义
# ============================================

def relu_attn(scores):
    """方案A：ReLU 注意力（基线）"""
    return torch.relu(scores)

def square_attn(scores):
    """方案B：平方激活注意力，ZK 电路里只需要乘法约束"""
    return scores ** 2

def poly_softmax(scores, degree=3):
    """方案C：多项式近似 Softmax
    用泰勒展开近似 exp(x)：1 + x + x²/2 + x³/6
    然后归一化
    """
    # 数值稳定性处理
    scores = scores - scores.max(dim=-1, keepdim=True)[0]
    # 截断泰勒展开近似 exp
    exp_approx = 1 + scores + (scores ** 2) / 2 + (scores ** 3) / 6
    exp_approx = torch.relu(exp_approx)  # 确保非负
    # 归一化
    denom = exp_approx.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return exp_approx / denom

def entmax_attn(scores, alpha=1.5):
    """方案D：简化 Entmax（稀疏注意力）
    alpha=1 → softmax, alpha=2 → sparsemax
    用迭代投影近似实现
    """
    # 简化版：用阈值稀疏化代替
    scores_shifted = scores - scores.max(dim=-1, keepdim=True)[0]
    # 只保留大于阈值的值
    threshold = scores_shifted.mean(dim=-1, keepdim=True)
    sparse = torch.relu(scores_shifted - threshold)
    denom = sparse.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return sparse / denom


# ============================================
# 通用 Transformer 模型（激活函数可替换）
# ============================================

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

        # 注意力激活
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

        # FFN 激活
        if self.ffn_act_name == 'relu':
            out = torch.relu(self.ffn1(context))
        elif self.ffn_act_name == 'square':
            out = self.ffn1(context) ** 2
        elif self.ffn_act_name == 'relu6':
            out = F.relu6(self.ffn1(context))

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
# 测量每个方案的推理精度（对比 PyTorch 原始输出）
# ============================================

def measure_accuracy(model, dummy_input):
    """用 ONNX Runtime 跑一遍，和 PyTorch 对比精度"""
    import onnxruntime as ort
    import numpy as np

    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    sess = ort.InferenceSession("flex_model.onnx")
    ort_out = sess.run(None, {"input": dummy_input.numpy()})[0]

    max_diff = float(np.abs(torch_out - ort_out).max())
    return torch_out, ort_out, max_diff


# ============================================
# 主实验流程
# ============================================

EMBED_DIM = 16
FFN_DIM = 32
SEQ_LEN = 8
NUM_CLASSES = 2

# 实验配置
configs = [
    ("A", "relu",        "relu",   "ReLU Attention + ReLU FFN（基线）"),
    ("B", "relu",        "square", "ReLU Attention + Square FFN"),
    ("C", "poly_softmax","relu",   "PolyApprox Softmax + ReLU FFN"),
    ("D", "entmax",      "relu",   "Sparse Entmax + ReLU FFN"),
]

results = []

for scheme_id, attn_act, ffn_act, desc in configs:
    print(f"\n{'='*60}")
    print(f"方案 {scheme_id}: {desc}")
    print(f"{'='*60}")

    model = FlexTransformer(
        embed_dim=EMBED_DIM, ffn_dim=FFN_DIM,
        seq_len=SEQ_LEN, num_classes=NUM_CLASSES,
        attn_act=attn_act, ffn_act=ffn_act
    )
    model.eval()

    dummy_input = torch.randn(1, SEQ_LEN, EMBED_DIM)

    # PyTorch 推理
    with torch.no_grad():
        torch_out = model(dummy_input)
    print(f"PyTorch 输出: {torch_out.numpy().tolist()}")

    # 导出 ONNX
    onnx_path    = "flex_model.onnx"
    input_path   = f"flex_{scheme_id}_input.json"
    settings_path = f"flex_{scheme_id}_settings.json"
    compiled_path = f"flex_{scheme_id}.ezkl"
    pk_path       = f"flex_{scheme_id}_pk.key"
    vk_path       = f"flex_{scheme_id}_vk.key"
    witness_path  = f"flex_{scheme_id}_witness.json"
    proof_path    = f"flex_{scheme_id}_proof.json"
    srs_path      = "kzg.srs"

    torch.onnx.export(
        model, dummy_input, onnx_path,
        input_names=["input"], output_names=["output"],
        opset_version=12, do_constant_folding=True,
        dynamo=False, dynamic_axes=None
    )

    # 检查算子
    import onnx
    onnx_model = onnx.load(onnx_path)
    ops = set(node.op_type for node in onnx_model.graph.node)
    print(f"ONNX 算子: {sorted(ops)}")

    input_data = dummy_input.flatten().tolist()
    with open(input_path, "w") as f:
        json.dump({"input_data": [input_data]}, f)

    try:
        # gen_settings
        py_run_args = ezkl.PyRunArgs()
        py_run_args.input_visibility = "public"
        py_run_args.output_visibility = "public"
        py_run_args.param_visibility = "fixed"
        ezkl.gen_settings(onnx_path, settings_path, py_run_args=py_run_args)

        # calibrate
        ezkl.calibrate_settings(input_path, onnx_path, settings_path, "resources")

        with open(settings_path) as f:
            s = json.load(f)
        logrows = s['run_args']['logrows']
        print(f"logrows: {logrows}  约束数: {2**logrows:,}")

        # compile
        ezkl.compile_circuit(onnx_path, compiled_path, settings_path)

        # SRS
        for attempt in range(3):
            try:
                loop.run_until_complete(
                    asyncio.coroutine(
                        lambda: ezkl.get_srs(settings_path, srs_path=srs_path)
                    )()
                )
                break
            except Exception as e:
                print(f"  SRS 重试 {attempt+1}: {e}")

        # setup
        t0 = time.time()
        ezkl.setup(compiled_path, vk_path, pk_path, srs_path)
        setup_time = time.time() - t0
        print(f"Setup: {setup_time:.2f}s")

        # witness
        ezkl.gen_witness(input_path, compiled_path, witness_path)

        # 读取 witness 里的 EZKL 输出（量化后的推理结果）
        with open(witness_path) as f:
            witness = json.load(f)

        # prove
        t0 = time.time()
        ezkl.prove(witness_path, compiled_path, pk_path, proof_path, srs_path)
        prove_time = time.time() - t0
        print(f"证明生成: {prove_time:.2f}s")

        # verify
        verified = ezkl.verify(proof_path, settings_path, vk_path, srs_path)
        print(f"验证: {verified}")

        # 读取校准报告中的误差
        with open(settings_path) as f:
            s = json.load(f)

        results.append({
            "scheme": scheme_id,
            "desc": desc,
            "attn_act": attn_act,
            "ffn_act": ffn_act,
            "ops": sorted(ops),
            "logrows": logrows,
            "constraints": 2**logrows,
            "setup_time": round(setup_time, 2),
            "prove_time": round(prove_time, 2),
            "verified": verified,
        })

    except Exception as e:
        print(f"❌ 方案 {scheme_id} 失败: {e}")
        results.append({
            "scheme": scheme_id,
            "desc": desc,
            "error": str(e)
        })

    # 保存中间结果
    with open("activation_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

# ============================================
# 打印汇总
# ============================================
print("\n\n" + "="*75)
print("📊 激活函数对比实验汇总")
print("="*75)
print(f"{'方案':4} {'logrows':8} {'约束数':12} {'prove时间':10} {'验证':6} {'描述'}")
print("-"*75)
for r in results:
    if "error" in r:
        print(f"  {r['scheme']}   ❌ 失败: {r['error'][:40]}")
    else:
        print(f"  {r['scheme']}   {r['logrows']:6}   {r['constraints']:10,}   "
              f"{r['prove_time']:7.2f}s   {'✅' if r['verified'] else '❌'}   {r['desc']}")
print("="*75)
print("\n结果已保存到 activation_results.json")
