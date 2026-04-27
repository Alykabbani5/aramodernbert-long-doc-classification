from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import numpy as np

dataset = load_dataset("arbml/SANAD", split="train[:2000]")

tokenizer = AutoTokenizer.from_pretrained("NAMAA-Space/AraModernBert-Base-V1.0")

def tokenize(x):
    return tokenizer(x["Article"], truncation=True, padding="max_length", max_length=512)

dataset = dataset.map(tokenize)

dataset.set_format(type="torch", columns=["input_ids","attention_mask","label"])

model = AutoModelForSequenceClassification.from_pretrained(
    "NAMAA-Space/AraModernBert-Base-V1.0",
    num_labels=7
)

args = TrainingArguments(
    output_dir="./model",
    per_device_train_batch_size=1,
    num_train_epochs=1
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset
)

trainer.train()