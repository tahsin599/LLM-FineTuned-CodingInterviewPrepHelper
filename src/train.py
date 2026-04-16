from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
from dataset import load_data
from model import load_model
from config import OUTPUT_DIR, BATCH_SIZE, EPOCHS, LR


def train():
    dataset = load_data("data/train.jsonl")
    model = load_model()

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        logging_steps=10,
        save_steps=200,
        fp16=True,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=None, mlm=False)
    )

    trainer.train()
    model.save_pretrained(OUTPUT_DIR)


if __name__ == "__main__":
    train()