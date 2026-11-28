import gradio as gr
from llama_cpp import Llama

llm = Llama.from_pretrained(
    repo_id="AyushSingh360/Atheris-1.5B-GRPO-GGUF",
    filename="Qwen2.5-1.5B-Instruct.Q4_K_M.gguf",
    n_ctx=2048,
    n_threads=2,
    verbose=False,
)

SYSTEM_PROMPT = (
    "You are Atheris, a reasoning assistant fine-tuned with GRPO. "
    "Think step-by-step inside <think>...</think> tags, then provide the final answer inside <answer>...</answer> tags."
)

def respond(message, history):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": message})

    response = ""
    stream = llm.create_chat_completion(
        messages=messages,
        max_tokens=512,
        temperature=0.6,
        stream=True,
    )
    for chunk in stream:
        delta = chunk["choices"][0]["delta"].get("content", "")
        if delta:
            response += delta
            yield response

demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="Atheris 1.5B — GRPO Reasoning Model",
    description="Fine-tuned from Qwen2.5-1.5B-Instruct using Unsloth & GRPO. Try a math or logic question below.",
    examples=[
        "A store sells apples for $2 each or 3 for $5. What is the cheapest way to buy 10 apples?",
        "If 5 machines take 5 minutes to make 5 widgets, how long would 100 machines take to make 100 widgets?",
        "Solve for x: 3x + 7 = 22",
    ],
)

if __name__ == "__main__":
    demo.launch()
