# src/inference_finetuned.py

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from config import MODEL_NAME, OUTPUT_DIR, DEVICE


# load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# load base model
base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)

# attach LoRA weights
model = PeftModel.from_pretrained(base_model, OUTPUT_DIR).to(DEVICE)


def generate_finetuned(prompt):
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
    print("🟢 FINE-TUNED MODEL OUTPUT:\n")
    print(generate_finetuned(prompt))