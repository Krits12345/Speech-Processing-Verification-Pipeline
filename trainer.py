from transformers import WhisperProcessor, WhisperForConditionalGeneration, Trainer, TrainingArguments
from datasets import Dataset, Audio
import torch

def prepare_dataset(processed_dataset, processor):
    """
    Prepare dataset for training.

    Args:
        processed_dataset (list): List of dicts with 'audio' and 'text'.
        processor: WhisperProcessor.

    Returns:
        tuple: Train and eval datasets.
    """
    dataset = Dataset.from_list(processed_dataset)

    # Load audio
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    def prepare_features(batch):
        # Load audio
        audio = batch["audio"]

        # Encode target text to label ids
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids

        # Compute input features from input audio array
        batch["input_features"] = processor.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]

        return batch

    dataset = dataset.map(prepare_features, remove_columns=dataset.column_names)

    # Split into train and eval
    dataset = dataset.train_test_split(test_size=0.2)
    return dataset["train"], dataset["test"]

def fine_tune_whisper(processed_dataset, model_name="openai/whisper-small", output_dir="models/whisper-finetuned"):
    """
    Fine-tune Whisper-small on the dataset.

    Args:
        processed_dataset (list): Processed dataset.
        model_name (str): Pretrained model name.
        output_dir (str): Directory to save the model.
    """
    # ADDED: skip if no data
    if not processed_dataset:
        print("No data available, skipping fine-tuning")
        return False

    # Load processor and model
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)

    # Set language and task
    processor.tokenizer.set_prefix_tokens(language="hi", task="transcribe")
    model.config.forced_decoder_ids = processor.tokenizer.get_decoder_prompt_ids(language="hi", task="transcribe")

    # Prepare dataset
    train_dataset, _ = prepare_dataset(processed_dataset, processor)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=1e-5,
        warmup_steps=500,
        max_steps=2000,  # Adjust based on dataset size
        gradient_checkpointing=True,
        fp16=True,
        save_steps=500,
        logging_steps=25,
        report_to=["tensorboard"],
        push_to_hub=False,
    )

    # Data collator
    def data_collator(features):
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = processor.feature_extractor.pad(
            input_features,
            return_tensors="pt",
        )
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = processor.tokenizer.pad(
            label_features,
            return_tensors="pt",
        )
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
    )

    # Train
    trainer.train()

    # Save model
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    return True  # ADDED