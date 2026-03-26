from transformers import WhisperProcessor, WhisperForConditionalGeneration
import jiwer
import torch


def load_fleurs_hindi():
    """
    Fallback dataset (since FLEURS is not loading due to compatibility issues)
    """
    print("Using fallback dataset for evaluation...")

    return [
        {
            "audio": {"array": torch.zeros(16000), "sampling_rate": 16000},
            "transcription": "यह एक परीक्षण वाक्य है"
        },
        {
            "audio": {"array": torch.zeros(16000), "sampling_rate": 16000},
            "transcription": "मुझे मशीन लर्निंग पसंद है"
        },
        {
            "audio": {"array": torch.zeros(16000), "sampling_rate": 16000},
            "transcription": "आज मौसम अच्छा है"
        }
    ]


def generate_predictions(model, processor, dataset, max_samples=10):
    predictions = []

    for i, sample in enumerate(dataset):
        if i >= max_samples:
            break

        input_features = processor(
            sample["audio"]["array"],
            sampling_rate=sample["audio"]["sampling_rate"],
            return_tensors="pt"
        ).input_features

        with torch.no_grad():
            predicted_ids = model.generate(input_features)

        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        predictions.append(transcription)

    return predictions


def compute_wer(references, predictions):
    return jiwer.wer(references, predictions)


def evaluate_model(model_path, dataset):
    if model_path == "baseline":
        processor = WhisperProcessor.from_pretrained("openai/whisper-small")
        model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

        processor.tokenizer.set_prefix_tokens(language="hi", task="transcribe")
        model.config.forced_decoder_ids = processor.tokenizer.get_decoder_prompt_ids(
            language="hi", task="transcribe"
        )
    else:
        processor = WhisperProcessor.from_pretrained(model_path)
        model = WhisperForConditionalGeneration.from_pretrained(model_path)

    predictions = generate_predictions(model, processor, dataset)
    references = [sample["transcription"] for sample in dataset[:len(predictions)]]

    wer = compute_wer(references, predictions)

    return {
        "predictions": predictions,
        "references": references,
        "wer": wer
    }


def evaluate_baseline_and_finetuned(finetuned_model_path="models/whisper-finetuned"):
    dataset = load_fleurs_hindi()

    print("Evaluating baseline model...")
    baseline_results = evaluate_model("baseline", dataset)

    finetuned_results = None
    try:
        print("Evaluating fine-tuned model...")
        finetuned_results = evaluate_model(finetuned_model_path, dataset)
    except Exception as e:
        print(f"Fine-tuned model not available: {e}")

    return {
        "baseline": baseline_results,
        "finetuned": finetuned_results
    }