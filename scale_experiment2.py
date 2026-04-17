import torch
import torch.nn as nn
import json
import math
import time
import ezkl
import asyncio
import nest_asyncio
import warnings
warnings.filterwarnings('ignore')

nest_asyncio.apply()
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)

class TinyTransformerV3(nn.Module):
    def __init__(self, embed_dim=8, ffn_dim=16, seq_len=4, num_classes=2):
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
        attn = torch.relu(scores)
        context = torch.matmul(attn, V)
        context = self.W_o(context)
        out = torch.relu(self.ffn1(context))
        out = torch.relu(self.ffn2(out))
        out = out.flatten(1)
        return self.classifier(out)


def run_experiment(embed_dim, ffn_dim, seq_len, exp_id):
    print(f"\n{'='*60}")
    print(f"实验 {exp_id}: embed_dim={embed_dim}, ffn_dim={ffn_dim}, seq_len={seq_len}")
    print(f"{'='*60}")

    model = TinyTransformerV3(embed_dim=embed_dim, ffn_dim=ffn_dim,
                               seq_len=seq_len, num_classes=2)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())
    print(f"参数量: {param_count}")

    dummy_input = torch.randn(1, seq_len, embed_dim)

    onnx_path      = f"exp_{exp_id}.onnx"
    input_path     = f"exp_{exp_id}_input.json"
    settings_path  = f"exp_{exp_id}_settings.json"
    compiled_path  = f"exp_{exp_id}.ezkl"
    pk_path        = f"exp_{exp_id}_pk.key"
    vk_path        = f"exp_{exp_id}_vk.key"
    witness_path   = f"exp_{exp_id}_witness.json"
    proof_path     = f"exp_{exp_id}_proof.json"
    srs_path       = "kzg.srs"

    torch.onnx.export(model, dummy_input, onnx_path,
                      opset_version=12, do_constant_folding=True,
                      dynamo=False, dynamic_axes=None)

    input_data = dummy_input.detach().numpy().flatten().tolist()
    with open(input_path, "w") as f:
        json.dump({"input_data": [input_data]}, f)

    try:
        py_run_args = ezkl.PyRunArgs()
        py_run_args.input_visibility = "public"
        py_run_args.output_visibility = "public"
        py_run_args.param_visibility = "fixed"
        ezkl.gen_settings(onnx_path, settings_path, py_run_args=py_run_args)
        ezkl.calibrate_settings(input_path, onnx_path, settings_path, "resources")

        with open(settings_path) as f:
            s = json.load(f)
        logrows = s['run_args']['logrows']
        print(f"logrows: {logrows}  (约束数: 2^{logrows} = {2**logrows:,})")

        ezkl.compile_circuit(onnx_path, compiled_path, settings_path)

        # 重试机制：SRS 下载最多重试3次
        for attempt in range(3):
            try:
                print(f"  下载 SRS (尝试 {attempt+1}/3)...")
                res = loop.run_until_complete(
                    asyncio.coroutine(
                        lambda: ezkl.get_srs(settings_path, srs_path=srs_path)
                    )()
                )
                print(f"  SRS 获取: {res}")
                break
            except Exception as e:
                print(f"  SRS 下载失败: {e}")
                if attempt == 2:
                    raise

        t0 = time.time()
        ezkl.setup(compiled_path, vk_path, pk_path, srs_path)
        setup_time = time.time() - t0
        print(f"Setup 耗时: {setup_time:.2f}s")

        ezkl.gen_witness(input_path, compiled_path, witness_path)

        t0 = time.time()
        ezkl.prove(witness_path, compiled_path, pk_path, proof_path, srs_path)
        prove_time = time.time() - t0
        print(f"证明生成耗时: {prove_time:.2f}s")

        verified = ezkl.verify(proof_path, settings_path, vk_path, srs_path)
        print(f"验证结果: {verified}")

        return {
            "exp_id": exp_id,
            "embed_dim": embed_dim,
            "ffn_dim": ffn_dim,
            "seq_len": seq_len,
            "params": param_count,
            "logrows": logrows,
            "constraints": 2**logrows,
            "setup_time": round(setup_time, 2),
            "prove_time": round(prove_time, 2),
            "verified": verified
        }

    except Exception as e:
        print(f"❌ 实验失败: {e}")
        return None


# 只跑实验5和6（更大规模）
experiments = [
    (5, 32,  64,  8),   # 实验5: 较大规模
    (6, 64, 128, 16),   # 实验6: 更大规模（可能触发 logrows=16+）
]

# 加载已有结果
try:
    with open("scale_results.json") as f:
        results = json.load(f)
    print(f"已加载 {len(results)} 条历史结果")
except:
    results = []

for exp_id, ed, fd, sl in experiments:
    result = run_experiment(ed, fd, sl, exp_id)
    if result:
        results.append(result)
    with open("scale_results.json", "w") as f:
        json.dump(results, f, indent=2)

# 打印完整汇总
print("\n\n" + "=" * 85)
print("📊 完整规模扩展实验汇总")
print("=" * 85)
print(f"{'实验':4} {'embed':6} {'ffn':5} {'seq':4} {'参数量':8} "
      f"{'logrows':8} {'约束数':12} {'prove耗时':10} {'验证':6}")
print("-" * 85)
for r in sorted(results, key=lambda x: x['exp_id']):
    print(f"{r['exp_id']:4} {r['embed_dim']:6} {r['ffn_dim']:5} {r['seq_len']:4} "
          f"{r['params']:8,} {r['logrows']:8} {r['constraints']:12,} "
          f"{r['prove_time']:8.2f}s  {'✅' if r['verified'] else '❌'}")
print("=" * 85)
