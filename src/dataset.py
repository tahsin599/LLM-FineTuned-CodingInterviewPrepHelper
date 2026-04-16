# src/dataset.py

from datasets import load_dataset
from transformers import AutoTokenizer
from config import MODEL_NAME, MAX_LENGTH


def load_data(path):
    # load dataset
    dataset = load_dataset("json", data_files=path)["train"]

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    def tokenize(example):
        # 🔹 build prompt
        prompt = f"### Instruction:\n{example['instruction']}\n### Output:\n"
        full_text = prompt + example["output"]

        # 🔹 tokenize full text
        tokenized = tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH
        )

        # 🔥 CRITICAL PART: label masking
        labels = tokenized["input_ids"].copy()

        # tokenize prompt separately
        prompt_tokens = tokenizer(
            prompt,
            truncation=True,
            max_length=MAX_LENGTH
        )["input_ids"]

        prompt_len = len(prompt_tokens)

        # mask prompt tokens
        labels[:prompt_len] = [-100] * prompt_len

        tokenized["labels"] = labels

        return tokenized

    # apply tokenization
    dataset = dataset.map(tokenize, remove_columns=dataset.column_names)

    return dataset, tokenizer