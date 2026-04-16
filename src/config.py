# src/config.py

import torch

MODEL_NAME = "distilgpt2"

MAX_LENGTH = 256
OUTPUT_DIR = "outputs/llm_lora"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")