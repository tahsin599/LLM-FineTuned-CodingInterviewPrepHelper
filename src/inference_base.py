# src/inference_base.py

from transformers import AutoTokenizer, AutoModelForCausalLM
from config import MODEL_NAME, DEVICE


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)


def generate_base(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    output = model.generate(
        **inputs,
        max_new_tokens=120,
        temperature=0.1,
        do_sample=False,
        repetition_penalty=1.2
    )

    return tokenizer.decode(output[0], skip_special_tokens=True)


if __name__ == "__main__":
    prompt = "### Instruction:\nSolve Two Sum problem\n### Output:\n"
    print("🔵 BASE MODEL OUTPUT:\n")
    print(generate_base(prompt))