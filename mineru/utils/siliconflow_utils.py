import base64
import os
import re
import requests
from loguru import logger
import concurrent.futures
from tqdm import tqdm

DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "Qwen/Qwen3-VL-32B-Instruct"

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def _chat_completions(api_key, model, messages, base_url=None, timeout=60, max_retries=2):
    """Call SiliconFlow chat API. base_url should not include /chat/completions.
    On timeout or request error, returns None so the pipeline can skip this table and continue.
    """
    if not api_key:
        return None
    base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 1024
    }
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            # 5xx 服务端错误时重试一次
            if 500 <= response.status_code < 600 and attempt + 1 < max_retries:
                logger.warning(
                    f"SiliconFlow API {response.status_code} (attempt {attempt + 1}/{max_retries}), retrying. {response.text[:200]}"
                )
                continue
            logger.error(f"SiliconFlow API Error: {response.status_code} - {response.text}")
            return None
        except requests.exceptions.Timeout as e:
            logger.warning(
                f"SiliconFlow request timed out (attempt {attempt + 1}/{max_retries}), skipping this table. {e}"
            )
            if attempt + 1 >= max_retries:
                return None
        except requests.exceptions.RequestException as e:
            logger.warning(f"SiliconFlow request failed (skipping this table): {e}")
            return None
        except Exception as e:
            logger.exception(f"SiliconFlow request failed: {e}")
            return None
    return None


def get_image_description(image_path, api_key, model="Qwen/Qwen3-VL-32B-Instruct", base_url=None, prompt="请用一段话详细描述这个图片的内容。"):
    if not api_key:
        logger.warning("SiliconFlow API key is not provided. Skipping description generation.")
        return None

    try:
        base64_image = encode_image(image_path)
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        return _chat_completions(api_key, model, messages, base_url=base_url, timeout=30)
    except Exception as e:
        logger.exception(f"Failed to generate description: {e}")
        return None


def get_table_description_from_html(html, api_key, model=None, base_url=None):
    """
    根据表格 HTML 调用大模型生成一段文字描述，便于 GraphRAG 等下游提取。
    使用环境变量时由 config_reader 提供 api_key/model/base_url。
    """
    if not api_key or not (html or "").strip():
        return None
    model = model or DEFAULT_MODEL
    # 去掉多余空白，保留表格结构便于模型理解
    text = re.sub(r"\s+", " ", (html or "").strip())[:8000]
    prompt = (
        "下面是一段表格的 HTML 内容。请用一段连贯的中文文字描述这个表格在说什么，"
        "包括表头含义和每行/每列的主要信息。不要输出 HTML 或 Markdown 表格，只输出纯文字叙述。"
    )
    messages = [
        {"role": "user", "content": f"{prompt}\n\n{text}"}
    ]
    # 表格描述可能较慢，超时 120 秒；超时或失败时返回 None，不中断整次任务
    return _chat_completions(api_key, model, messages, base_url=base_url, timeout=120, max_retries=2)


def get_table_descriptions_batch(table_htmls, api_key, model=None, base_url=None, max_workers=5):
    """
    并行请求多张表格的描述，顺序与 table_htmls 一致。使用 Qwen3-VL 等模型对 HTML 文本生成描述。
    Returns: list[str|None]，与 table_htmls 等长。
    """
    if not table_htmls or not api_key:
        return []
    model = model or DEFAULT_MODEL
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                get_table_description_from_html,
                html,
                api_key,
                model=model,
                base_url=base_url,
            )
            for html in table_htmls
        ]
        results = []
        for f in tqdm(futures, desc="Table descriptions", unit="table", total=len(futures)):
            results.append(f.result())
        return results


# Backward compatibility alias
def get_table_description(image_path, api_key, model="Qwen/Qwen3-VL-32B-Instruct", base_url=None):
    return get_image_description(
        image_path,
        api_key,
        model,
        base_url=base_url,
        prompt="请用一段话详细描述这个表格的内容，包括主要字段和数据趋势（如果有）。不要输出Markdown格式的表格，只输出文字描述。"
    )

def batch_get_image_descriptions(items, api_key, model="Qwen/Qwen3-VL-32B-Instruct", max_workers=10):
    """
    Parallel process a list of items to get descriptions.
    
    Args:
        items: List of dicts, each containing:
            - 'span': The span object to update
            - 'image_path': Full path to the image
            - 'prompt': (Optional) Custom prompt
        api_key: SiliconFlow API key
        model: Model name
        max_workers: Number of parallel threads
    """
    
    def process_item(item):
        span = item['span']
        image_path = item['image_path']
        prompt = item.get('prompt', "请用一段话详细描述这个图片的内容。")
        
        try:
            if os.path.exists(image_path):
                description = get_image_description(image_path, api_key, model, prompt)
                if description:
                    return span, description
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_item = {executor.submit(process_item, item): item for item in items}
        
        # Process results as they complete
        for future in concurrent.futures.as_completed(future_to_item):
            result = future.result()
            if result:
                span, description = result
                # Update span directly (thread-safe for dict assignment in Python GIL)
                if 'html' in span:  # It's a table
                    if not span.get('html'):
                        span['html'] = ""
                    span['html'] += f"\n\n{description}\n\n"
                else:  # It's an image
                    span['description'] = description
