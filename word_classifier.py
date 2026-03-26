import re
import pandas as pd

# ADDED: Small Hindi vocabulary (common words)
HINDI_VOCAB = {
    'अब', 'काफी', 'अच्छा', 'होता', 'है', 'क्योंकि', 'उनकी', 'जनसंख्या', 'बहुत', 'कम', 'दी', 'जा', 'रही', 'तो', 'हमें', 'उनको', 'देखना', 'था', 'एक', 'मतलब', 'वो', 'हमारा', 'प्रोजेक्ट', 'भी', 'कि', 'जो', 'जन', 'जाती', 'पाई', 'उधर', 'एरिया', 'में', 'उसके', 'बारे', 'अनुभव', 'करके', 'कुछ', 'लिखना', 'वह', 'बिना', 'देखिए', 'नहीं', 'हो', 'सकती', 'थी', 'हम', 'वहां', 'गए', 'कुड़रमा', 'घाटी', 'तरफ', 'पर', 'दिवोग', 'जंगली', 'खांड', 'जनजाति', 'जंगल', 'का', 'सफर', 'जब', 'रहने', 'के', 'लिए', 'नातो', 'चाहते', 'साथ', 'जैसे', 'वहाँ', 'पहले', 'एंटर', 'किये', 'गिर', 'गया', 'लगड़ा', 'उपर', 'से', 'नीचे', 'पहली', 'बारी', 'चलना', 'आता', 'लैंड', 'होता', 'इधर', 'उधर', 'जाओ', 'लुढ़क', 'जाओगे'
}

# ADDED: Common English words in Devanagari transliteration
ENGLISH_TRANSLIT = {
    'इंटरव्यू', 'जॉब', 'कंप्यूटर', 'प्रॉब्लम', 'फोन', 'इंटरनेट', 'सिस्टम', 'मिटिंग', 'प्रेजेंटेशन', 'फाइल', 'डाउनलोड', 'अपलोड', 'माइक्रोफोन', 'कंप्यटू', 'र', 'प्रोजेक्ट'
}

def extract_unique_words(dataset):
    """Extract unique words from dataset texts."""
    all_words = set()
    for item in dataset:
        text = item.get('audio', '') or item.get('text', '')
        words = re.findall(r'\b[\u0900-\u097F]+\b', text)
        all_words.update(words)
    return list(all_words)

def classify_word(word):
    """Classify word as correct or incorrect."""
    if not word:
        return 'incorrect'

    # Check if English translit
    if word in ENGLISH_TRANSLIT:
        return 'correct'

    # Check dictionary
    if word in HINDI_VOCAB:
        return 'correct'

    # Heuristics for incorrect
    if re.search(r'(.)\1{2,}', word):  # repeated chars
        return 'incorrect'
    if len(word) < 2:  # too short
        return 'incorrect'

    # Otherwise, assume correct (could be proper noun or rare word)
    return 'correct'

def assign_confidence(word, label):
    """Assign confidence and reason."""
    if label == 'correct':
        if word in HINDI_VOCAB:
            return 'high', 'dictionary_match'
        elif word in ENGLISH_TRANSLIT:
            return 'high', 'english_transliteration'
        else:
            return 'medium', 'possible_proper_noun_or_rare_word'
    else:
        if re.search(r'(.)\1{2,}', word):
            return 'high', 'repeated_character_error'
        elif len(word) < 2:
            return 'high', 'too_short'
        else:
            return 'low', 'unknown_pattern'

def save_word_analysis_csv(words_data, filename="word_analysis.csv"):
    """Save word analysis to CSV."""
    df = pd.DataFrame(words_data)
    df.to_csv(filename, index=False)

def analyze_words(unique_words):
    """Analyze all words and return data."""
    data = []
    correct_count = 0
    for word in unique_words:
        label = classify_word(word)
        confidence, reason = assign_confidence(word, label)
        data.append({
            'word': word,
            'label': label,
            'confidence': confidence,
            'reason': reason
        })
        if label == 'correct':
            correct_count += 1

    total = len(unique_words)
    incorrect_count = total - correct_count
    
    print(f"Total unique words: {total}")
    print(f"Correct words: {correct_count}")
    print(f"Incorrect words: {incorrect_count}")

    return data
