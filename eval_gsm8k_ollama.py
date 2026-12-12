import json
import math
import re
import requests
from datasets import load_dataset
from tqdm import tqdm

OLLAMA_URL = "http://localhost:11434/api/chat"
NUM_SAMPLES = 200
SEED = 42

SYSTEM_PROMPT = """Respond in the following format:
<think>
...
</think>
<answer>
...
</answer>"""

MODELS = [
    {"name": "qwen2.5:1.5b-instruct", "label": "Base Qwen2.5-1.5B-Instruct"},
    {"name": "atheris", "label": "Atheris-1.5B-Reasoner (150-step)"},
]


def parse_ground_truth(answer_str: str) -> float:
    match = re.search(r"####\s*([-+]?[\d,]*\.?\d+)", answer_str)
    return float(match.group(1).replace(",", ""))


def extract_predicted_number(text: str):
    # 1. First <answer>...</answer> block (guards against rambling past </answer>)
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if m:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m.group(1))
        if nums:
            return float(nums[-1].replace(",", "")), True

    # 2. Fallback: \boxed{} or ####
    for pattern in [r"\\boxed\{([^}]+)\}", r"####\s*([-+]?[\d,]*\.?\d+)"]:
        m = re.search(pattern, text)
        if m:
            nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m.group(1))
            if nums:
                return float(nums[-1].replace(",", "")), False

    # 3. Fallback: last number in response
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return float(nums[-1].replace(",", "")), False
    return None, False


def has_full_format(text: str) -> bool:
    return all(tag in text for tag in ("<think>", "</think>", "<answer>", "</answer>"))


def query_ollama(model: str, question: str):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 512,
        },
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    return (
        data["message"]["content"],
        data.get("eval_count", 0),
        data.get("eval_duration", 0),
    )


def evaluate_model(cfg, dataset):
    model = cfg["name"]
    print(f"\nWarming up {cfg['label']} ({model})...")
    query_ollama(model, "What is 2 + 2?")

    correct = 0
    formatted = 0
    total_tokens = 0
    total_eval_sec = 0.0
    records = []

    for idx, row in enumerate(tqdm(dataset, desc=cfg["label"])):
        gt = parse_ground_truth(row["answer"])
        output, eval_count, eval_dur_ns = query_ollama(model, row["question"])
        pred, used_tag = extract_predicted_number(output)
        is_correct = pred is not None and math.isclose(pred, gt, rel_tol=1e-4, abs_tol=1e-4)
        is_formatted = has_full_format(output)

        if is_correct:
            correct += 1
        if is_formatted:
            formatted += 1
        total_tokens += eval_count
        total_eval_sec += eval_dur_ns / 1e9

        records.append({
            "idx": idx,
            "gt": gt,
            "pred": pred,
            "correct": is_correct,
            "formatted": is_formatted,
            "eval_tokens": eval_count,
            "tok_per_sec": round(eval_count / (eval_dur_ns / 1e9), 2) if eval_dur_ns else 0.0,
            "output": output,
        })

    n = len(dataset)
    out_file = f"gsm8k_{model.replace(':', '_')}.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    return {
        "label": cfg["label"],
        "correct": correct,
        "total": n,
        "pass_at_1": (correct / n) * 100,
        "format_rate": (formatted / n) * 100,
        "tok_per_sec": total_tokens / total_eval_sec if total_eval_sec > 0 else 0.0,
        "avg_tokens": total_tokens / n,
    }


if __name__ == "__main__":
    ds = load_dataset("openai/gsm8k", "main", split="test")
    sample = ds.shuffle(seed=SEED).select(range(NUM_SAMPLES))

    results = [evaluate_model(cfg, sample) for cfg in MODELS]

    print("\n" + "=" * 88)
    print(f"GSM8K Held-Out Evaluation (n={NUM_SAMPLES}, seed={SEED}, temp=0.0)")
    print("=" * 88)
    for r in results:
        print(
            f"{r['label']:<34} | pass@1: {r['pass_at_1']:5.1f}% ({r['correct']}/{r['total']}) "
            f"| fmt: {r['format_rate']:5.1f}% | {r['tok_per_sec']:6.1f} tok/s | avg {r['avg_tokens']:5.1f} toks"
        )
    print("=" * 88)
