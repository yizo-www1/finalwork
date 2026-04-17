import torch
import torch.nn as nn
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


# 测试更大规模：实验7
embed_dim = 128
ffn_dim   = 256
seq_len   = 32
exp_id    = 7

print(f"实验 {exp_id}: embed={embed_dim}, ffn={ffn_dim}, seq={seq_len}")

model = TinyTransformerV3(embed_dim=embed_dim, ffn_dim=ffn_dim,
                           seq_len=seq_len, num_classes=2)
model.eval()
params = sum(p.numel() for p in model.parameters())
print(f"参数量: {params:,}")

dummy_input = torch.randn(1, seq_len, embed_dim)

onnx_path     = f"exp_{exp_id}.onnx"
input_path    = f"exp_{exp_id}_input.json"
settings_path = f"exp_{exp_id}_settings.json"
compiled_path = f"exp_{exp_id}.ezkl"
pk_path       = f"exp_{exp_id}_pk.key"
vk_path       = f"exp_{exp_id}_vk.key"
witness_path  = f"exp_{exp_id}_witness.json"
proof_path    = f"exp_{exp_id}_proof.json"
srs_path      = "kzg.srs"

torch.onnx.export(model, dummy_input, onnx_path,
                  opset_version=12, do_constant_folding=True,
                  dynamo=False, dynamic_axes=None)

with open(input_path, "w") as f:
    json.dump({"input_data": [dummy_input.flatten().tolist()]}, f)

py_run_args = ezkl.PyRunArgs()
py_run_args.input_visibility = "public"
py_run_args.output_visibility = "public"
py_run_args.param_visibility = "fixed"

print("gen_settings...")
ezkl.gen_settings(onnx_path, settings_path, py_run_args=py_run_args)

print("calibrate_settings...")
ezkl.calibrate_settings(input_path, onnx_path, settings_path, "resources")

with open(settings_path) as f:
    s = json.load(f)
logrows = s['run_args']['logrows']
print(f"\n⚠️  logrows = {logrows}  (约束数 = 2^{logrows} = {2**logrows:,})")

if logrows > 22:
    print("❌ logrows 过大，当前机器可能无法承受，停止实验")
else:
    print("编译电路...")
    ezkl.compile_circuit(onnx_path, compiled_path, settings_path)

    print("获取 SRS...")
    for attempt in range(3):
        try:
            loop.run_until_complete(
                asyncio.coroutine(
                    lambda: ezkl.get_srs(settings_path, srs_path=srs_path)
                )()
            )
            break
        except Exception as e:
            print(f"  重试 {attempt+1}: {e}")

    print("setup...")
    t0 = time.time()
    ezkl.setup(compiled_path, vk_path, pk_path, srs_path)
    print(f"setup 耗时: {time.time()-t0:.2f}s")

    print("gen_witness...")
    ezkl.gen_witness(input_path, compiled_path, witness_path)

    print("prove...")
    t0 = time.time()
    ezkl.prove(witness_path, compiled_path, pk_path, proof_path, srs_path)
    prove_time = time.time() - t0
    print(f"证明耗时: {prove_time:.2f}s")

    verified = ezkl.verify(proof_path, settings_path, vk_path, srs_path)
    print(f"验证结果: {verified}")

    print(f"\n📊 实验7汇总: params={params:,} logrows={logrows} prove={prove_time:.2f}s")
