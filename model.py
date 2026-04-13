import torch
import torch.nn as nn
import json

# 定义一个简单的模型
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(3, 1)
    
    def forward(self, x):
        return torch.relu(self.linear(x))

model = SimpleModel()
model.eval()

# 创建示例输入
dummy_input = torch.randn(1, 3)

# 导出为 ONNX
torch.onnx.export(
    model,
    dummy_input,
    "network.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=11
)

# 生成 input.json
input_data = dummy_input.detach().numpy().flatten().tolist()
data = {"input_data": [input_data]}

with open("input.json", "w") as f:
    json.dump(data, f)

print("✅ network.onnx 已生成")
print("✅ input.json 已生成")
print(f"输入数据: {input_data}")

with torch.no_grad():
    output = model(dummy_input)
    print(f"预期输出: {output.numpy().flatten().tolist()}")

