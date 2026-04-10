"""临时脚本：测试 SiliconFlow API 是否可用。运行后可删除。"""
import os
from openai import OpenAI

api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
if not api_key:
    print("请设置环境变量 SILICONFLOW_API_KEY")
    exit(1)

client = OpenAI(
    api_key=api_key,
    base_url="https://api.siliconflow.cn/v1",
)

# 使用你提供的模型名；若报错可改为 SiliconFlow 文档中的其他模型
model = os.environ.get("SILICONFLOW_MODEL", "Pro/zai-org/GLM-4.7")

print(f"Testing model: {model}")
print("-" * 40)
try:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个有用的助手"},
            {"role": "user", "content": "你好，请用一句话介绍一下你自己"},
        ],
    )
    print(response.choices[0].message.content)
    print("-" * 40)
    print("API 测试成功。")
except Exception as e:
    print(f"API 测试失败: {e}")
