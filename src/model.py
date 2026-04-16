from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from config import MODEL_NAME


def load_model():
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["c_attn", "c_proj"],
        bias="none",
        task_type="CAUSAL_LM"
    )

    return get_peft_model(model, lora_config)