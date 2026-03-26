import pandas as pd
import re

def collect_errors(references, predictions, sample_every=10):
    """
    Collect incorrect predictions with sampling.

    Args:
        references (list): Reference texts.
        predictions (list): Predicted texts.
        sample_every (int): Sample every Nth error.

    Returns:
        list: List of error dicts with index, reference, predicted.
    """
    all_errors = []
    for i, (ref, pred) in enumerate(zip(references, predictions)):
        if ref.lower().strip() != pred.lower().strip():
            all_errors.append({
                "index": i,
                "reference": ref,
                "predicted": pred
            })

    # ADDED: ensure up to 25 errors (if available)
    if not all_errors:
        return []

    if len(all_errors) <= 25:
        sampled_errors = all_errors
    else:
        step = max(1, len(all_errors) // 25)
        sampled_errors = [all_errors[idx] for idx in range(0, len(all_errors), step)][:25]

    # ADDED: preserve error sampling discipline if requested
    if sample_every > 1 and len(all_errors) > 25:
        sampled_errors = [err for j, err in enumerate(all_errors) if (j + 1) % sample_every == 0][:25]

    return sampled_errors

def categorize_error(reference, predicted):
    """
    Categorize the error type.

    Args:
        reference (str): Reference text.
        predicted (str): Predicted text.

    Returns:
        str: Error category.
    """
    ref_words = set(reference.lower().split())
    pred_words = set(predicted.lower().split())

    missing_words = ref_words - pred_words
    extra_words = pred_words - ref_words

    # Check for numbers
    ref_nums = re.findall(r'\d+', reference)
    pred_nums = re.findall(r'\d+', predicted)
    if ref_nums != pred_nums:
        return "number errors"

    # Check for English words (assuming Hindi is Devanagari)
    english_pattern = re.compile(r'[a-zA-Z]+')
    if english_pattern.search(predicted) and not english_pattern.search(reference):
        return "English word errors"

    if missing_words or extra_words:
        return "missing words"

    # Otherwise, spelling or other
    return "spelling"

def analyze_errors(errors):
    """
    Analyze and categorize errors, build taxonomy.

    Args:
        errors (list): List of error dicts.

    Returns:
        dict: Taxonomy.
    """
    for error in errors:
        error["category"] = categorize_error(error["reference"], error["predicted"])
    taxonomy = build_taxonomy(errors)
    return taxonomy

def build_taxonomy(errors):
    """
    Build error taxonomy from errors.

    Args:
        errors (list): List of error dicts.

    Returns:
        dict: Category counts and examples.
    """
    from collections import defaultdict
    categories = defaultdict(list)
    for error in errors:
        cat = error['category']
        categories[cat].append(error)

    # Sort by frequency
    sorted_cats = sorted(categories.items(), key=lambda x: len(x[1]), reverse=True)

    taxonomy = {}
    for cat, errs in sorted_cats:
        taxonomy[cat] = {
            'count': len(errs),
            'examples': errs[:5]  # Up to 5 examples
        }
    return taxonomy


def save_errors_to_csv(errors, filename="errors.csv"):
    """
    Save errors list to a CSV file.

    Args:
        errors (list): List of error dicts.
        filename (str): CSV file path.
    """
    df = pd.DataFrame(errors)
    df.to_csv(filename, index=False)
