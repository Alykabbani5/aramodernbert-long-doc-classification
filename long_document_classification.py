

import argparse
from collections import Counter

# Third‑party libraries (install via pip)
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def compute_metrics(eval_pred):
    """Compute accuracy, precision, recall and F1."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def main(args):
    # Load SANAD dataset
    print("Loading SANAD dataset…")
    dataset = load_dataset("arbml/SANAD", split="train")

    # The dataset has fields: "text" and "label". Inspect label distribution
    labels = dataset["label"]
    label_counts = Counter(labels)
    num_labels = len(set(labels))
    print(f"Number of samples: {len(dataset)}")
    print(f"Number of classes: {num_labels}")
    print("Class distribution:")
    for label, count in label_counts.items():
        print(f"  Class {label}: {count}")
        
        split1 = dataset.train_test_split(
            test_size=0.1,
            seed=42,
            stratify_by_column="label"
        )
        
        train_val = split1["train"]
        test_dataset = split1["test"]
        
        split2 = train_val.train_test_split(
            test_size=0.1,
            seed=42,
            stratify_by_column="label"
      )  
        train_dataset = split2["train"]
        val_dataset = split2["test"]

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained("NAMAA-Space/AraModernBert-Base-V1.0")
    model = AutoModelForSequenceClassification.from_pretrained(
        "NAMAA-Space/AraModernBert-Base-V1.0",
        num_labels=num_labels,
    )

    # Tokenisation function
    def tokenize(batch):
        # Truncate long documents (model can handle up to 8192 tokens)
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=8192,
        )

    # Tokenise datasets
    train_enc = train_dataset.map(tokenize, batched=True)
    val_enc = val_dataset.map(tokenize, batched=True)
    test_enc = test_dataset.map(tokenize, batched=True)

    # Set format for PyTorch
    train_enc.set_format(
        type="torch", columns=["input_ids", "attention_mask", "label"]
    )
    val_enc.set_format(
        type="torch", columns=["input_ids", "attention_mask", "label"]
    )
    test_enc.set_format(
        type="torch", columns=["input_ids", "attention_mask", "label"]
    )

    # Compute class weights to handle imbalance
    class_weights = torch.tensor(
        [len(train_enc) / (num_labels * label_counts[i]) for i in range(num_labels)],
        dtype=torch.float
    )
    print("Class weights:", class_weights)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        evaluation_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
    )

    # Custom loss function with class weights
    # Wrap the model to inject class weights into loss
    class WeightedModel(AutoModelForSequenceClassification.__class__):  # type: ignore
        def forward(self, *inputs, **kwargs):
            outputs = super().forward(*inputs, **kwargs)
            loss = None
            if outputs.loss is not None:
                # Standard cross-entropy loss accepts class weights via "weight" parameter
                loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights.to(outputs.logits.device))
                loss = loss_fct(outputs.logits.view(-1, num_labels), kwargs["labels"].view(-1))
            return outputs.__class__(
                loss=loss,
                logits=outputs.logits,
                hidden_states=outputs.hidden_states if hasattr(outputs, "hidden_states") else None,
                attentions=outputs.attentions if hasattr(outputs, "attentions") else None,
            )

    # Use Trainer API
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_enc,
        eval_dataset=val_enc,
        compute_metrics=compute_metrics,
    )

    # Fine‑tune model
    trainer.train()

    # Evaluate on test set
    results = trainer.evaluate(test_enc)
    print("Validation results:", results)

    # Baseline logistic regression with TF‑IDF
    print("\nTraining baseline logistic regression…")
    texts = [x["text"] for x in train_val]
    y = train_val["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.1, stratify=y, random_state=42
    )
    clf = make_pipeline(TfidfVectorizer(max_features=20000), LogisticRegression(max_iter=1000))
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    print(
        f"Baseline logistic regression — Accuracy: {acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}"
    )

    # Save the fine‑tuned model
    trainer.save_model(args.output_dir)
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine‑tune AraModernBERT for long document classification")
    parser.add_argument("--output_dir", type=str, default="./aramodernbert_long_doc_classifier", help="Directory to save the fine‑tuned model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size per device")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate")
    args = parser.parse_args()
    main(args)
