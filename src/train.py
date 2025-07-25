from datasets import Dataset
from transformers import AutoModelForSeq2SeqLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
from data_utils import load_imdb


def main():
    train_dataset, val_dataset, tokenizer = load_imdb()

    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q", "v"],
        lora_dropout=0.1,
        bias="none",
        task_type="SEQ_2_SEQ_LM",
    )
    model = get_peft_model(model, peft_config)

    args = TrainingArguments(
        output_dir="checkpoints",
        num_train_epochs=1,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=1e-4,
        evaluation_strategy="epoch",
        fp16=True if model.device.type == "cuda" else False,
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model("fine_tuned_model")


if __name__ == "__main__":
    main()
