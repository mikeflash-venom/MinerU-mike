"""
单独测试：对 input_md 目录下的 .md 文件中的每个 HTML 表格，
用 SiliconFlow API（Qwen3-VL）并行请求描述，并将描述追加到表格下方，输出到 output_md。

使用前请设置环境变量：
  SILICONFLOW_API_KEY=你的key
  （可选）SILICONFLOW_MODEL=Qwen/Qwen3-VL-32B-Instruct
  （可选）SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1

在项目根目录运行：python test_input_md_tables.py
"""
import os
import re
import sys

# 保证可导入 mineru（在项目根目录运行）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from mineru.utils.config_reader import (
    get_siliconflow_api_key,
    get_siliconflow_base_url,
    get_siliconflow_model,
)
from mineru.utils.siliconflow_utils import get_table_descriptions_batch


INPUT_MD_DIR = os.path.join(SCRIPT_DIR, "input_md")
OUTPUT_MD_DIR = os.path.join(SCRIPT_DIR, "output_md")
# 匹配 <table>...</table>，支持 table 带属性；多行用 DOTALL
TABLE_PATTERN = re.compile(r"<table[^>]*>.*?</table>", re.DOTALL)


def extract_table_htmls(content: str):
    """按出现顺序提取所有表格 HTML。"""
    return TABLE_PATTERN.findall(content)


def inject_descriptions(content: str, table_htmls: list, descriptions: list) -> str:
    """将每个表格后追加对应描述（与 table_htmls 顺序一致）。"""
    result = content
    for html, desc in zip(table_htmls, descriptions):
        suffix = f"\n\n{desc}\n\n" if desc else "\n\n(描述未获取)\n\n"
        # 只替换第一次出现，避免重复表格被误替换
        result = result.replace(html, html + suffix, 1)
    return result


def process_one_md(md_path: str, out_dir: str, api_key: str, model: str, base_url: str) -> bool:
    """处理单个 .md：提取表格、并行请求描述、写回带描述的版本。"""
    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()
    table_htmls = extract_table_htmls(content)
    if not table_htmls:
        print(f"  跳过（无表格）: {os.path.basename(md_path)}")
        return True
    print(f"  表格数: {len(table_htmls)}，并行请求描述中 (模型: {model})...")
    descriptions = get_table_descriptions_batch(
        table_htmls,
        api_key,
        model=model,
        base_url=base_url,
        max_workers=5,
    )
    new_content = inject_descriptions(content, table_htmls, descriptions)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.basename(md_path))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(new_content)
    print(f"  已写出: {out_path}")
    return True


def main():
    if not os.path.isdir(INPUT_MD_DIR):
        print(f"输入目录不存在: {INPUT_MD_DIR}")
        return
    api_key = get_siliconflow_api_key()
    if not api_key:
        print("请设置环境变量 SILICONFLOW_API_KEY 后再运行。")
        return
    model = get_siliconflow_model() or "Qwen/Qwen3-VL-32B-Instruct"
    base_url = get_siliconflow_base_url()
    print(f"使用模型: {model}")
    print(f"输入目录: {INPUT_MD_DIR}")
    print(f"输出目录: {OUTPUT_MD_DIR}\n")
    md_files = [f for f in os.listdir(INPUT_MD_DIR) if f.lower().endswith(".md")]
    if not md_files:
        print("未找到 .md 文件。")
        return
    for name in sorted(md_files):
        path = os.path.join(INPUT_MD_DIR, name)
        print(f"处理: {name}")
        process_one_md(path, OUTPUT_MD_DIR, api_key, model, base_url)
    print("\n全部完成。")


if __name__ == "__main__":
    main()
