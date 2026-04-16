# src/config.py

import torch

MODEL_NAME = "distilgpt2"

MAX_LENGTH = 256

BATCH_SIZE = 4
EPOCHS = 3
LR = 2e-4

OUTPUT_DIR = "outputs/llm_lora"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")