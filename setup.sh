#!/bin/bash

echo "Creating virtual environment..."

# create venv
python3 -m venv sql_fixer_env

# activate venv
source sql_fixer_env/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing dependencies..."

pip install torch torchvision torchaudio
pip install transformers datasets peft accelerate bitsandbytes
pip install pandas scikit-learn

echo "Setup complete!"
echo "To activate later use:"
echo "source sql_fixer_env/bin/activate"