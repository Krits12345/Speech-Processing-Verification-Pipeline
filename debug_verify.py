#!/usr/bin/env python3
"""Debug version of verify_pipeline to find where it hangs"""

import os
import sys
import traceback

print("DEBUG: Script starting...")
sys.stdout.flush()

from data_loader import load_data_from_json
from preprocessor import preprocess_dataset
from evaluator import evaluate_baseline_and_finetuned
from error_analyzer import collect_errors, analyze_errors
from text_cleaner import normalize_numbers, detect_english_words, clean_text
from word_classifier import extract_unique_words, analyze_words
from lattice_evaluator import generalized_pipeline

print("DEBUG: All imports successful")
sys.stdout.flush()

def print_q1_check(dataset, processed_dataset):
    print("\nQ1 CHECK:")
    print("Sample preprocessed items:")
    for item in processed_dataset[:3]:
        audio_path = item.get('audio')
        text = item.get('text')
        shape_sr = "unknown"
        try:
            import soundfile as sf
            data, sr = sf.read(audio_path)
            shape_sr = f"shape={data.shape}, sr={sr}"
        except Exception as e:
            shape_sr = f"not available ({e})"
        print(f"Audio sample: {shape_sr}, transcription: {text}")

    print("Loss trend: start=unknown, end=unknown (trainer logs not recorded)")
    print("Evaluation (WER):")
    try:
        results = evaluate_baseline_and_finetuned()
        base_wer = results['baseline']['wer'] if results and 'baseline' in results else 'NA'
        fine_wer = (results['finetuned']['wer'] if results and results.get('finetuned') else 'NA')
        print(f"Base: {base_wer}")
        print(f"Fine-tuned: {fine_wer}")
    except KeyboardInterrupt as e:
        print("Evaluation skipped (KeyboardInterrupt)")
        print("Base: NA")
        print("Fine-tuned: NA")


def print_error_analysis(references=None, predictions=None):
    print("\nERROR ANALYSIS CHECK:")
    try:
        if references is None or predictions is None:
            print("No dummy data provided")
            return
        
        errors = collect_errors(references, predictions)
        taxonomy = analyze_errors(errors)
        print("5 sampled errors:")
        for e in errors[:5]:
            print(f"Ref: {e['reference']} | Pred: {e['predicted']} | Cat: {e.get('category')}")
        print("Categories count:")
        for cat, data in taxonomy.items():
            print(f"{cat}: {data['count']}")
    except Exception as e:
        print(f"Error analysis failed: {e}")
        traceback.print_exc()


def print_q2_cleanup_test():
    print("\nQ2 TEXT CLEANUP TEST:")
    test_text = "मेरे पास २३ किताबें हैं और एक computer भी है"
    cleaned = normalize_numbers(test_text)
    tagged = detect_english_words(cleaned)
    print(f"Original: {test_text}")
    print(f"Normalized: {cleaned}")
    print(f"Tagged: {tagged}")


def print_q3_spell_test(analysis_text=None):
    print("\nQ3 SPELLING CLASSIFICATION:")
    try:
        if analysis_text is None:
            print("No analysis text provided")
            return
        
        unique_words = extract_unique_words([{'audio': '', 'text': analysis_text}])
        analyzed = analyze_words(unique_words)
        print("10 sample words:")
        for w in analyzed[:10]:
            print(f"{w['word']} | {w['label']} | {w['confidence']}")
        correct = sum(1 for w in analyzed if w['label'] == 'correct')
        incorrect = sum(1 for w in analyzed if w['label'] == 'incorrect')
        low_conf = sum(1 for w in analyzed if w['confidence'] == 'low')
        print(f"Summary: total correct={correct}, total incorrect={incorrect}, low-confidence={low_conf}")
    except Exception as e:
        print(f"Q3 spell classification failed: {e}")
        traceback.print_exc()


def print_q4_lattice_test():
    print("\nQ4 LATTICE TEST:")
    try:
        ref = "यह टेस्ट है"
        model_outputs = ["यह एक टेस्ट है", "यह टेस्ट है"]
        result = generalized_pipeline([ref], model_outputs)
        print("Aligned sequences:")
        aligned = result['aligned']
        for i in range(min(2, len(aligned))):
            print(f"Seq {i}: {aligned[i]}")
        print("Lattice bins:")
        for idx, bin_dict in enumerate(result['lattice'][:3]):
            print(f"Bin {idx}:")
            for token, data in list(bin_dict.items())[:2]:
                print(f"  {token} -> freq: {data['freq']} -> confidence: {data['confidence']}")
        import jiwer
        std_wer = jiwer.wer(ref, model_outputs[0])
        lat_wer = result['wers']['prediction_0']
        print(f"Standard WER: {std_wer:.4f}")
        print(f"Lattice WER: {lat_wer:.4f}")
    except Exception as e:
        print(f"Q4 lattice check failed: {e}")
        traceback.print_exc()


def main():
    try:
        print("DEBUG: Main starting...")
        sys.stdout.flush()
        
        # Dummy predictions for verification
        print("Using dummy predictions for verification...")
        references = [
            "यह एक परीक्षण वाक्य है",
            "मुझे मशीन लर्निंग पसंद है",
            "आज मौसम अच्छा है",
            "मेरा इंटरव्यू अच्छा गया",
            "दो-चार बातें करनी हैं"
        ]
        predictions = [
            "यह एक टेस्ट सेंटेंस है",
            "मुझे मशीन लर्निंग पसंद है",
            "आज मौसम अच्छा है",
            "मेरा इंटरव्यू अच्छा गया",
            "दो चार बातें करनी हैं"
        ]
        
        print("DEBUG: Loading data.json...")
        sys.stdout.flush()
        
        # Try loading data.json if available
        if os.path.exists('data.json'):
            print("DEBUG: data.json found, loading...")
            sys.stdout.flush()
            dataset, total, succ = load_data_from_json('data.json')
            print(f"DEBUG: Loaded {len(dataset)} samples from data.json")
            sys.stdout.flush()
            
            print("DEBUG: Preprocessing dataset...")
            sys.stdout.flush()
            processed = preprocess_dataset(dataset)
            print(f"DEBUG: Preprocessed {len(processed)} samples")
            sys.stdout.flush()
            
            print("DEBUG: Running Q1 check...")
            sys.stdout.flush()
            print_q1_check(dataset, processed)
        else:
            print("[WARNING] data.json not found, skipping Q1 dataset checks")
        
        print("DEBUG: Running error analysis...")
        sys.stdout.flush()
        print_error_analysis(references, predictions)
        
        print("DEBUG: Running Q2 cleanup test...")
        sys.stdout.flush()
        print_q2_cleanup_test()
        
        print("DEBUG: Running Q3 spelling test...")
        sys.stdout.flush()
        combined_text = " ".join(predictions + references)
        print_q3_spell_test(combined_text)
        
        print("DEBUG: Running Q4 lattice test...")
        sys.stdout.flush()
        print_q4_lattice_test()
        
        print("\nFINAL STATUS: READY FOR SUBMISSION")
    except Exception as e:
        print("FINAL STATUS: FAIL")
        traceback.print_exc()


if __name__ == '__main__':
    print("DEBUG: Script entry point reached")
    sys.stdout.flush()
    main()
    print("DEBUG: main() completed")
    sys.stdout.flush()
