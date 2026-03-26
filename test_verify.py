#!/usr/bin/env python3
"""Quick test of verify_pipeline sections with dummy predictions"""

print("Starting test...")

# Test 1: Dummy predictions
print("\n=== TEST 1: Dummy Predictions ===")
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
print(f"Loaded {len(references)} references and {len(predictions)} predictions")

# Test 2: Import modules
print("\n=== TEST 2: Import Modules ===")
try:
    from error_analyzer import collect_errors, analyze_errors
    print("✓ error_analyzer imported")
except Exception as e:
    print(f"✗ error_analyzer failed: {e}")
    exit(1)

try:
    from word_classifier import extract_unique_words, analyze_words
    print("✓ word_classifier imported")
except Exception as e:
    print(f"✗ word_classifier failed: {e}")
    exit(1)

try:
    from text_cleaner import normalize_numbers, detect_english_words
    print("✓ text_cleaner imported")
except Exception as e:
    print(f"✗ text_cleaner failed: {e}")
    exit(1)

# Test 3: Error analysis
print("\n=== TEST 3: Error Analysis ===")
try:
    errors = collect_errors(references, predictions)
    taxonomy = analyze_errors(errors)
    print(f"✓ Found {len(errors)} errors")
    print(f"  Categories: {list(taxonomy.keys())}")
    for cat, data in taxonomy.items():
        print(f"    {cat}: {data['count']}")
except Exception as e:
    print(f"✗ Error analysis failed: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Word classification
print("\n=== TEST 4: Word Classification ===")
try:
    combined_text = " ".join(predictions + references)
    unique_words = extract_unique_words([{'audio': '', 'text': combined_text}])
    analyzed = analyze_words(unique_words)
    print(f"✓ Found {len(analyzed)} unique words")
    correct = sum(1 for w in analyzed if w['label'] == 'correct')
    incorrect = sum(1 for w in analyzed if w['label'] == 'incorrect')
    print(f"  Correct: {correct}, Incorrect: {incorrect}")
    print(f"  Sample: {analyzed[:3] if analyzed else 'None'}")
except Exception as e:
    print(f"✗ Word classification failed: {e}")
    import traceback
    traceback.print_exc()

# Test 5: Text cleaning
print("\n=== TEST 5: Text Cleaning ===")
try:
    test_text = "मेरे पास २३ किताबे हैं"
    cleaned = normalize_numbers(test_text)
    print(f"Input:  {test_text}")
    print(f"Output: {cleaned}")
    
    english_test = "मुझे programming पसंद है"
    en_tagged = detect_english_words(english_test)
    print(f"English tags: {en_tagged}")
except Exception as e:
    print(f"✗ Text cleaning failed: {e}")
    import traceback
    traceback.print_exc()

print("\n=== SUMMARY ===")
print("✓ All tests completed")
print("Ready to run full verify_pipeline.py")
