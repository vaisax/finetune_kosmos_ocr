#!/usr/bin/env python3
"""
Main script to fine-tune Kosmos-2.5 on DocLayNet for grounded OCR.
Run with: python train.py
"""

import subprocess
from datasets import load_dataset
from transformers import AutoProcessor, Kosmos2_5ForConditionalGeneration, TrainingArguments, Trainer
import torch
from visualize import visualize_cells
from preprocess import collate_fn
from config import *

def main():
    # Install trackio
    subprocess.run(["pip", "install", "-q", "trackio"])

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset(DATASET_NAME)['test']
    dataset = dataset.train_test_split(test_size=TEST_SPLIT_SIZE)
    train_ds = dataset["train"]
    test_ds = dataset["test"]
    print(f"Train size: {len(train_ds)}, Test size: {len(test_ds)}")

    # Visualize example
    print(f"Visualizing example {EXAMPLE_IDX}...")
    img = train_ds[EXAMPLE_IDX]["image"]
    pdf_cells = train_ds[EXAMPLE_IDX]["pdf_cells"]
    visualize_cells(img, pdf_cells)

    # Load model and processor
    print("Loading Kosmos-2.5 model and processor...")
    model = Kosmos2_5ForConditionalGeneration.from_pretrained(MODEL_NAME, device_map="cuda", dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    # Setup training arguments
    args = TrainingArguments(
        num_train_epochs=TRAIN_EPOCHS,
        remove_unused_columns=False,
        per_device_train_batch_size=BATCH_SIZE_TRAIN,
        per_device_eval_batch_size=BATCH_SIZE_EVAL,
        gradient_accumulation_steps=GRADIENT_ACCUM_STEPS,
        warmup_steps=WARMUP_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        adam_beta2=ADAM_BETA2,
        logging_steps=LOGGING_STEPS,
        optim="adamw_torch",
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        output_dir=OUTPUT_DIR,
        bf16=True,
        report_to=["trackio"],
        dataloader_pin_memory=False,
        push_to_hub=True
    )

    # Setup trainer
    trainer = Trainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=lambda x: collate_fn(x, processor),
        args=args
    )

    # Start training
    print("Starting training...")
    trainer.train()

if __name__ == "__main__":
    main()