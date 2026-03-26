from data_loader import load_data_from_json
from preprocessor import preprocess_dataset
from trainer import fine_tune_whisper
from evaluator import evaluate_model, load_fleurs_hindi
from error_analyzer import collect_errors, analyze_errors, save_errors_to_csv
from text_cleaner import clean_text
import pandas as pd


from word_classifier import extract_unique_words, classify_word, save_word_analysis_csv


def main(json_file_path):
    """
    Run the full pipeline.
    """

    print("Loading data...")
    dataset, total_samples, successful_downloads = load_data_from_json(json_file_path)
    print(f"Loaded {total_samples} samples from JSON")
    print(f"Successfully downloaded {successful_downloads} samples")

    print("Preprocessing data...")
    processed_dataset = preprocess_dataset(dataset)
    print(f"Samples used for training: {len(processed_dataset)}")

    # ===============================
    # ✅ Q3: WORD SPELLING CLASSIFICATION
    # ===============================
    print("Classifying word spelling...")

    unique_words = extract_unique_words(processed_dataset)

    # classify each word
    words_data = [classify_word(w) for w in unique_words]

    # save CSV
    save_word_analysis_csv(words_data)

    # summary
    correct_count = sum(1 for w in words_data if w["label"] == "correct")
    incorrect_count = sum(1 for w in words_data if w["label"] == "incorrect")

    print(f"Total unique words: {len(unique_words)}")
    print(f"Correct words: {correct_count}")
    print(f"Incorrect words: {incorrect_count}")

    # show low confidence words
    low_conf_words = [w for w in words_data if w['confidence'] == 'low']
    print(f"Low confidence words: {len(low_conf_words)}")

    if low_conf_words:
        print("Sample low-confidence words:")
        for word_info in low_conf_words[:10]:
            print(f"{word_info['word']} -> {word_info['label']} ({word_info['reason']})")

    # ===============================
    # EXISTING PIPELINE (UNCHANGED)
    # ===============================

    print("Fine-tuning Whisper...")
    fine_tuning_done = fine_tune_whisper(processed_dataset)

    print("Evaluating baseline model (always)...")
    fleurs_test = load_fleurs_hindi()
    baseline_results = evaluate_model("baseline", fleurs_test)

    finetuned_results = None
    if fine_tuning_done:
        print("Evaluating fine-tuned model...")
        finetuned_results = evaluate_model("models/whisper-finetuned", fleurs_test)
    else:
        print("Fine-tuning was skipped; skipping fine-tuned evaluation")

    results = {
        "baseline": baseline_results,
        "finetuned": finetuned_results
    }

    print("WER Comparison:")
    print(f"Baseline WER: {results['baseline']['wer']:.4f}")

    if results['finetuned']:
        print(f"Fine-tuned WER: {results['finetuned']['wer']:.4f}")
    else:
        print("Fine-tuned model not available for WER")

    # choose predictions
    if results['finetuned']:
        references = results['finetuned']['references']
        raw_predictions = results['finetuned']['predictions']
    else:
        references = results['baseline']['references']
        raw_predictions = results['baseline']['predictions']

    cleaned_predictions = [clean_text(x) for x in raw_predictions]

    print("Raw vs Cleaned sample:")
    for idx in range(min(5, len(raw_predictions))):
        print(f"Raw: {raw_predictions[idx]}")
        print(f"Cleaned: {cleaned_predictions[idx]}")

    pd.DataFrame({
        "reference": references,
        "raw_asr": raw_predictions,
        "cleaned_asr": cleaned_predictions
    }).to_csv("predictions.csv", index=False)

    print("Analyzing errors...")
    errors = collect_errors(references, cleaned_predictions)
    taxonomy = analyze_errors(errors)
    save_errors_to_csv(errors)

    if not errors:
        pd.DataFrame([], columns=["index", "reference", "predicted", "category"]).to_csv("errors.csv", index=False)

    print("Error Taxonomy:")
    for cat, data in taxonomy.items():
        print(f"Category: {cat}, Count: {data['count']}")
        for ex in data['examples'][:3]:
            print(f"  Ref: {ex['reference']}")
            print(f"  Pred: {ex['predicted']}")
            print(f"  Reasoning: {cat} error observed.")

    print("Pipeline completed.")


if __name__ == "__main__":
    json_file = "data.json"
    main(json_file)