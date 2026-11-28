<p align="center">
  <img src="assets/hero.svg" alt="Atheris 1.5B — GRPO trained, GGUF quantized" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/AyushSingh360/Atheris-1.5B-GRPO-GGUF"><img src="https://img.shields.io/huggingface/model/AyushSingh360/Atheris-1.5B-GRPO-GGUF?logo=huggingface" alt="Hugging Face model"></a>
  <img src="https://img.shields.io/badge/base-Qwen2.5--1.5B--Instruct-3f8fbf?style=flat-square" alt="Base model">
  <img src="https://img.shields.io/badge/tuning-LoRA%20r%3D16%20%2B%20GRPO-ff7a18?style=flat-square" alt="Training method">
  <img src="https://img.shields.io/badge/format-GGUF%20Q4__K__M-ffd166?style=flat-square" alt="Quantization">
  <img src="https://img.shields.io/badge/license-AFL--3.0-d7263d?style=flat-square" alt="License">
</p>

# Atheris 1.5B — GRPO GGUF

**A 1.5B parameter reasoning model, fine-tuned from `Qwen/Qwen2.5-1.5B-Instruct` with LoRA + GRPO on GSM8K, merged and quantized to a Q4_K_M GGUF for local inference.**

This repository is a **model artifact + reproduction package**. It ships the trained GGUF, the Colab notebook that produced it, and two thin serving wrappers.

---

## What's in the box

| Path | Role |
| --- | --- |
| `Qwen2.5-1.5B-Instruct.Q4_K_M.gguf` | The merged, quantized Atheris model (~986 MB). **The filename is misleading** — this is *not* stock Qwen, it is the fine-tuned Atheris build with stock metadata. |
| `Atheris-1.5B.ipynb` | The complete training + export pipeline (Colab, ~15 GB T4). |
| `Modelfile` | Ollama model definition: local GGUF + system prompt + `temperature 0.6`. |
| `atheris-space/app.py` | Gradio streaming chat demo on `llama-cpp-python`; pulls the GGUF from the Hub. |
| `atheris-space/requirements.txt` | `gradio>=4.44.0`, `llama-cpp-python`, `huggingface_hub`. |
| `assets/` | SVG diagrams and charts used throughout this README. |

---

## License

The Atheris artifact carries **two licenses**, and they cover different things:

| Component | License | Covers |
| --- | --- | --- |
| Atheris artifact | **[AFL-3.0](LICENSE)** | The GGUF weights file, `Atheris-1.5B.ipynb`, `Modelfile`, `atheris-space/`, and this README |
| Base model | **[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)** | `Qwen/Qwen2.5-1.5B-Instruct`, including its tokenizer and stock ChatML template embedded in the GGUF |

**What this means in practice**

- **AFL-3.0** (§5) treats public network use — e.g. hosting a Gradio Space or an inference endpoint — as a form of distribution. If you serve the model publicly, keep the `LICENSE` file intact, preserve the Qwen attribution notices, and make reasonable efforts to obtain recipients' assent to the AFL-3.0 terms.
- **Apache-2.0** governs the base Qwen model. Derivative work obligations flow from both licenses; comply with the stricter of the two where they overlap.
- See the full [AFL-3.0 text](LICENSE) for patent, attribution, warranty, and termination terms.

---

## Architecture

![Atheris training pipeline and serving paths](assets/architecture.svg)

**Stage by stage**

1. **Base model** — `Qwen/Qwen2.5-1.5B-Instruct` loaded through Unsloth in 4-bit, `max_seq_length=768`, `fast_inference=True`, `gpu_memory_utilization=0.5` (keeps a 15 GB T4 comfortable).
2. **LoRA adapters** — rank 16, alpha 16, attached to `q/k/v/o_proj` and `gate/up/down_proj`; gradient checkpointing via `use_gradient_checkpointing="unsloth"`. The 4-bit base weights stay frozen.
3. **GRPO training** — `trl.GRPOTrainer` on `openai/gsm8k` (`main`, train split), 150 steps, 4 completions per prompt, vLLM-accelerated generation.
4. **Merge + quantize** — `model.save_pretrained_gguf("model_gguf", tokenizer, quantization_method="q4_k_m")` folds the adapters into the base weights and re-quantizes.
5. **Serve** — Ollama (`Modelfile`), `llama.cpp` / Gradio (`atheris-space/app.py`), or the Hugging Face Hub.

---

## Quick start

### Ollama

```bash
ollama create atheris -f Modelfile
ollama run atheris
```

### Gradio chat demo

```bash
pip install -r atheris-space/requirements.txt
python atheris-space/app.py
```

The app streams from the model hosted at `AyushSingh360/Atheris-1.5B-GRPO-GGUF` with `n_ctx=2048` and 2 threads.

### Raw llama.cpp

```bash
llama-cli -m Qwen2.5-1.5B-Instruct.Q4_K_M.gguf -c 2048 --temp 0.6
```

> Always send the `<think>…</think>` / `<answer>…</answer>` system prompt. The tagged output format is **prompt-driven**, not encoded in the tokenizer — see [Output contract](#output-contract).

---

## Training pipeline

![GRPO training loop](assets/grpo-loop.svg)

### Notebook map

| Cell | Action |
| --- | --- |
| 1–2 | Install `unsloth vllm trl datasets` and `vllm-bnb-plugin`. |
| 3 | Load Qwen2.5-1.5B-Instruct in 4-bit and attach LoRA adapters. |
| 4 | Build the GSM8K prompt/answer dataset and define both reward functions. |
| 5 | Configure `GRPOConfig` and run `GRPOTrainer`. |
| 6 | Merge + export the GGUF at `q4_k_m`. |
| 7 | Copy the produced `.gguf` out of `/content` into Google Drive. |

### Hyperparameters

| Setting | Value |
| --- | --- |
| Algorithm | GRPO (`trl`), group-relative advantages |
| Generations per prompt | 4 |
| Optimizer steps | 150 (`logging_steps=10`) |
| Learning rate | `5e-6` |
| Batch | 1 × gradient accumulation 4 |
| Sequence limits | prompt 256, completion 384, `max_seq_length` 768 |
| Precision | bf16 if supported, else fp16 |
| Generation backend | vLLM (`use_vllm=True`) |
| Rewards | `format_reward_func`, `accuracy_reward_func` |

### Reward functions

![Reward landscape](assets/reward-landscape.svg)

- **Format reward** — a soft, presence-only check: `+0.125` for each of `<think>`, `</think>`, `<answer>`, `</answer>` (max `0.5`). Nesting and ordering are not verified.
- **Accuracy reward** — the last number inside `<answer>` is compared to the GSM8K ground truth:
  - `2.0` — exact match,
  - `0.5` — the correct number appears *somewhere* in the completion (hint reward),
  - `0.0` — otherwise.

> **Caveat:** the `0.5` hint branch rewards merely mentioning the right number — including inside the scratchpad — and the format reward is gameable by emitting empty tags. A higher-quality run would validate tag structure and gate the hint reward behind a closed `<answer>` block.

---

## Model specification

| Property | Value |
| --- | --- |
| Architecture | `qwen2` |
| Layers / hidden size | 28 / 1536 |
| Attention heads | 12 Q / 2 KV (GQA) |
| FFN size | 8960 |
| RoPE base | 1,000,000 |
| Tokenizer | 151,936-token Qwen2 BPE, ChatML template, eos `151645` |
| Quantization | Q4_K_M (`Q4_K` × 168, `Q6_K` × 29, F32 × 141) |
| Artifact size | ~986 MB |
| Advertised context | 32,768 tokens |

![GGUF tensor mix](assets/quant-mix.svg)

![Token budgets on a log scale](assets/context-window.svg)

The three context numbers disagree on purpose of different layers: training truncates at **768** tokens, the demo serves with **2,048**, and the GGUF metadata advertises **32,768**. Long conversations will be silently truncated by the demo.

---

## Output contract

![Training prompt versus packaged chat template](assets/output-format.svg)

The GGUF keeps the **stock Qwen ChatML template** — no custom `<think>` / `<answer>` tokens were added to the tokenizer. The behaviour is purely prompt-driven, so every consumer must replicate the system prompt (both `Modelfile` and `atheris-space/app.py` already do).

Neither wrapper defines a stop sequence for `</answer>`, so generation may continue past the answer or into another reasoning block.

---

## Known limitations

- **Misleading filename / metadata.** `Qwen2.5-1.5B-Instruct.Q4_K_M.gguf` is the fine-tuned Atheris model; `general.name` was never renamed.
- **Format is not self-enforcing.** Omit the system prompt and the tagged structure largely disappears.
- **No stop tokens for `</answer>`.**
- **Context mismatch** between training (768), serving (2,048) and metadata (32,768).
- **Gameable rewards** (see above) — expect some format compliance over reasoning depth.
- **Unpinned, platform-sensitive dependencies** — `llama-cpp-python` often needs a prebuilt wheel or local compiler on Windows; the notebook stack is Colab-version-sensitive.
- **The Space folder is not published** — `atheris-space/` has no Space metadata/README and no live endpoint.
- **Repo hygiene** — git history is empty (everything untracked), there is no local `.gitignore`, and the ~986 MB binary should be tracked with Git LFS.
