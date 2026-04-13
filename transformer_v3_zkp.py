import ezkl
import asyncio
import nest_asyncio
import json
import time

nest_asyncio.apply()
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)

# 文件路径
model_path = "transformer_v3.onnx"
input_path = "transformer_v3_input.json"
settings_path = "transformer_v3_settings.json"
compiled_model_path = "transformer_v3.ezkl"
srs_path = "kzg.srs"
pk_path = "transformer_v3_pk.key"
vk_path = "transformer_v3_vk.key"
witness_path = "transformer_v3_witness.json"
proof_path = "transformer_v3_proof.json"

print("=" * 55)
print("🚀 Tiny Transformer V3 ZKP 完整流程")
print("   算子: Add/Div/Flatten/Gemm/MatMul/Relu/Transpose")
print("   opset: 12")
print("=" * 55)

# Step 1
print("\n📋 Step 1: 生成电路设置...")
py_run_args = ezkl.PyRunArgs()
py_run_args.input_visibility = "public"
py_run_args.output_visibility = "public"
py_run_args.param_visibility = "fixed"
res = ezkl.gen_settings(model_path, settings_path, py_run_args=py_run_args)
print(f"  结果: {res}")

with open(settings_path) as f:
    s = json.load(f)
print(f"  初始 logrows: {s['run_args']['logrows']}")

# Step 2
print("\n🔧 Step 2: 校准设置...")
res = ezkl.calibrate_settings(input_path, model_path, settings_path, "resources")
print(f"  结果: {res}")

with open(settings_path) as f:
    s = json.load(f)
logrows = s['run_args']['logrows']
print(f"  校准后 logrows: {logrows}")

# Step 3
print("\n⚙️  Step 3: 编译电路...")
res = ezkl.compile_circuit(model_path, compiled_model_path, settings_path)
print(f"  结果: {res}")

# Step 4
print("\n📥 Step 4: 获取 SRS...")
res = loop.run_until_complete(
    asyncio.coroutine(lambda: ezkl.get_srs(settings_path, srs_path=srs_path))()
)
print(f"  结果: {res}")

# Step 5
print("\n🔑 Step 5: 生成证明/验证密钥...")
t0 = time.time()
res = ezkl.setup(compiled_model_path, vk_path, pk_path, srs_path)
t1 = time.time()
print(f"  结果: {res}  耗时: {t1-t0:.2f}s")

# Step 6
print("\n👁️  Step 6: 生成见证...")
res = ezkl.gen_witness(input_path, compiled_model_path, witness_path)
print(f"  结果: witness 已生成")

# Step 7
print("\n🔒 Step 7: 生成零知识证明...")
t0 = time.time()
res = ezkl.prove(witness_path, compiled_model_path, pk_path, proof_path, srs_path)
t1 = time.time()
prove_time = t1 - t0
print(f"  结果: proof 已生成  耗时: {prove_time:.2f}s")

# Step 8
print("\n✅ Step 8: 验证证明...")
res = ezkl.verify(proof_path, settings_path, vk_path, srs_path)
print(f"  验证结果: {res}")

if res:
    print("\n" + "=" * 55)
    print("🎉 Transformer ZKP 验证通过！")
    print(f"   电路规模 logrows: {logrows}  (电路约束数: 2^{logrows})")
    print(f"   证明生成耗时: {prove_time:.2f} 秒")
    print("=" * 55)
else:
    print("\n❌ 验证失败")
