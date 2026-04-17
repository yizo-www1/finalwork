import torch
import torch.nn as nn
import json
import math
import time
import ezkl
import asyncio
import nest_asyncio
import os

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

    # 导出 ONNX
    onnx_path = f"exp_{exp_id}.onnx"
    input_path = f"exp_{exp_id}_input.json"
    settings_path = f"exp_{exp_id}_settings.json"
    compiled_path = f"exp_{exp_id}.ezkl"
    pk_path = f"exp_{exp_id}_pk.key"
    vk_path = f"exp_{exp_id}_vk.key"
    witness_path = f"exp_{exp_id}_witness.json"
    proof_path = f"exp_{exp_id}_proof.json"
    srs_path = "kzg.srs"

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, dummy_input, onnx_path,
                         opset_version=12, do_constant_folding=True,
                         dynamo=False, dynamic_axes=None)

    input_data = dummy_input.detach().numpy().flatten().tolist()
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
        print(f"logrows: {logrows}  (约束数: 2^{logrows} = {2**logrows:,})")

        # compile
        ezkl.compile_circuit(onnx_path, compiled_path, settings_path)

        # get srs
        loop.run_until_complete(
            asyncio.coroutine(
                lambda: ezkl.get_srs(settings_path, srs_path=srs_path)
            )()
        )

        # setup
        t0 = time.time()
        ezkl.setup(compiled_path, vk_path, pk_path, srs_path)
        setup_time = time.time() - t0
        print(f"Setup 耗时: {setup_time:.2f}s")

        # witness
        ezkl.gen_witness(input_path, compiled_path, witness_path)

        # prove
        t0 = time.time()
        ezkl.prove(witness_path, compiled_path, pk_path, proof_path, srs_path)
        prove_time = time.time() - t0
        print(f"证明生成耗时: {prove_time:.2f}s")

        # verify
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


# ============================================
# 实验配置：逐步扩大规模
# ============================================
experiments = [
    # (embed_dim, ffn_dim, seq_len)
    (8,  16,  4),   # 实验1: 基础（已验证）
    (16, 32,  4),   # 实验2: 加大 embed_dim
    (8,  16,  8),   # 实验3: 加长 seq_len
    (16, 32,  8),   # 实验4: 两者都加大
    (32, 64,  8),   # 实验5: 进一步扩大
]

results = []
for i, (ed, fd, sl) in enumerate(experiments, 1):
    result = run_experiment(ed, fd, sl, i)
    if result:
        results.append(result)
    # 保存中间结果，防止后续失败丢失数据
    with open("scale_results.json", "w") as f:
        json.dump(results, f, indent=2)

# ============================================
# 打印汇总表格
# ============================================
print("\n\n" + "=" * 80)
print("📊 规模扩展实验汇总")
print("=" * 80)
print(f"{'实验':4} {'embed':6} {'ffn':5} {'seq':4} {'参数量':8} {'logrows':8} {'约束数':12} {'证明时间':10} {'验证':6}")
print("-" * 80)
for r in results:
    print(f"{r['exp_id']:4} {r['embed_dim']:6} {r['ffn_dim']:5} {r['seq_len']:4} "
          f"{r['params']:8} {r['logrows']:8} {r['constraints']:12,} "
          f"{r['prove_time']:8.2f}s  {'✅' if r['verified'] else '❌'}")

print("=" * 80)
print("\n结果已保存到 scale_results.json")
