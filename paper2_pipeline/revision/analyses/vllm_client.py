"""Minimal client for the local vLLM OpenAI-compatible server (no external network)."""
import json, time
from concurrent.futures import ThreadPoolExecutor
import requests

URL = "http://127.0.0.1:8011/v1/chat/completions"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def chat(messages, schema=None, temperature=0.3, max_tokens=450, timeout=300):
    body = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if schema is not None:
        body["guided_json"] = schema
    t0 = time.perf_counter()
    r = requests.post(URL, json=body, timeout=timeout); r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"]["content"], j.get("usage", {}), time.perf_counter() - t0


def chat_many(list_of_messages, schema=None, temperature=0.3, max_tokens=450, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda m: chat(m, schema, temperature, max_tokens), list_of_messages))


def wait_ready(seconds=900):
    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            if requests.get("http://127.0.0.1:8011/v1/models", timeout=3).ok:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    raise RuntimeError("vLLM server not ready")
