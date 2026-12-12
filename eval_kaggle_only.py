import eval_gsm8k_ollama as ev
from datasets import load_dataset

ds = load_dataset("openai/gsm8k", "main", split="test")
sample = ds.shuffle(seed=ev.SEED).select(range(ev.NUM_SAMPLES))

cfg = {"name": "atheris-kaggle", "label": "Atheris-1.5B (Kaggle)"}
ev.evaluate_model(cfg, sample)
