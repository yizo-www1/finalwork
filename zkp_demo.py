import ezkl
import asyncio
import nest_asyncio
import json

# 允许嵌套事件循环
nest_asyncio.apply()

# 创建并设置事件循环
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)

# 文件路径定义
model_path = "network.onnx"
input_path = "input.json"
settings_path = "settings.json"
compiled_model_path = "network.ezkl"
srs_path = "kzg.srs"
pk_path = "pk.key"
vk_path = "vk.key"
witness_path = "witness.json"
proof_path = "proof.json"

print("=" * 50)
print("🚀 开始 EZKL 零知识证明流程")
print("=" * 50)

# Step 1: 生成 settings
print("\n📋 Step 1: 生成电路设置...")
py_run_args = ezkl.PyRunArgs()
py_run_args.input_visibility = "public"
py_run_args.output_visibility = "public"
py_run_args.param_visibility = "fixed"
res = ezkl.gen_settings(model_path, settings_path, py_run_args=py_run_args)
print(f"  结果: {res}")

# Step 2: 校准 settings
print("\n🔧 Step 2: 校准设置（量化参数）...")
res = ezkl.calibrate_settings(input_path, model_path, settings_path, "resources")
print(f"  结果: {res}")

# Step 3: 编译电路
print("\n⚙️  Step 3: 编译电路...")
res = ezkl.compile_circuit(model_path, compiled_model_path, settings_path)
print(f"  结果: {res}")

# Step 4: 获取 SRS
print("\n📥 Step 4: 获取 SRS（需要联网下载，请稍候）...")
res = loop.run_until_complete(asyncio.coroutine(lambda: ezkl.get_srs(settings_path, srs_path=srs_path))())
print(f"  结果: {res}")

# Step 5: Setup
print("\n🔑 Step 5: 生成证明密钥和验证密钥...")
res = ezkl.setup(compiled_model_path, vk_path, pk_path, srs_path)
print(f"  结果: {res}")

# Step 6: 生成 witness
print("\n👁️  Step 6: 生成见证（witness）...")
res = ezkl.gen_witness(input_path, compiled_model_path, witness_path)
print(f"  结果: witness 已生成")

# Step 7: 生成证明
print("\n🔒 Step 7: 生成零知识证明...")
res = ezkl.prove(
    witness_path,
    compiled_model_path,
    pk_path,
    proof_path,
    srs_path
)
print(f"  结果: proof 已生成")

# Step 8: 验证证明
print("\n✅ Step 8: 验证证明...")
res = ezkl.verify(proof_path, settings_path, vk_path, srs_path)
print(f"  验证结果: {res}")

if res:
    print("\n" + "=" * 50)
    print("🎉 零知识证明验证通过！")
    print("=" * 50)
else:
    print("\n❌ 验证失败")
