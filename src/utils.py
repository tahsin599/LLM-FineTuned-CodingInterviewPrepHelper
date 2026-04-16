# src/utils.py

import torch

def save_model(model, path):
    model.save_pretrained(path)


def load_checkpoint(model, path):
    return model.from_pretrained(path)