import glob
import json
import math
import re

def extract_fixed(text: str):
    # Prefer <answer> block if present
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    region = m.group(1).strip() if m else text

    # 1. \boxed{...}
    b = re.findall(r"\\boxed\{([^}]+)\}", region)
    if b:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", b[-1])
        if nums:
            return float(nums[-1].replace(",", ""))

    # 2. Look at the last non-empty line; strip timestamps like 5:00 and trailing "in X hours/days/seconds"
    lines = [ln.strip() for ln in region.splitlines() if ln.strip()]
    last_line = lines[-1] if lines else region
    cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", "", last_line)
    cleaned = re.sub(
        r"\b(?:in|for|after|every|over|per|to sell|greater than)\s+(?:a\s+)?\d[\d,]*(?:\.\d+)?(?:-day)?\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|cars?)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    # 3. Prefer number right after "=" or "$" if present on the last line, else last remaining number
    eq = re.findall(r"=\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)", cleaned)
    if eq:
        return float(eq[-1].replace(",", ""))

    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cleaned)
    if nums:
        return float(nums[-1].replace(",", ""))

    # 4. Fallback to last number in full region
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", region)
    return float(nums[-1].replace(",", "")) if nums else None


print("=" * 95)
print(f"{'File':<35} | {'Raw pass@1':<15} | {'Fixed pass@1':<15} | {'Fmt %':<7} | {'Avg tok/s':<9}")
print("=" * 95)

for path in sorted(glob.glob("gsm8k_*.jsonl")):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    n = len(rows)
    raw_ok = sum(1 for r in rows if r["correct"])
    fmt_ok = sum(1 for r in rows if r["formatted"])
    fixed_ok = 0
    for r in rows:
        p = extract_fixed(r["output"])
        if p is not None and math.isclose(p, r["gt"], rel_tol=1e-4, abs_tol=1e-4):
            fixed_ok += 1
    avg_tps = sum(r["tok_per_sec"] for r in rows) / n if n else 0.0
    print(
        f"{path:<35} | {raw_ok/n*100:5.1f}% ({raw_ok:3d}/{n}) | "
        f"{fixed_ok/n*100:5.1f}% ({fixed_ok:3d}/{n}) | {fmt_ok/n*100:5.1f}%  | {avg_tps:6.1f}"
    )
print("=" * 95)
