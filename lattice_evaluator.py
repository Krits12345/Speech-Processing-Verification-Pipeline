import re
from collections import defaultdict, Counter
import pandas as pd

def needleman_wunsch_align(seq1, seq2, match_score=1, mismatch_score=-1, gap_score=-1):
    """
    Needleman-Wunsch alignment for two sequences.
    Returns aligned seq1 and seq2 with gaps as '<eps>'.
    """
    tokens1 = seq1.split()
    tokens2 = seq2.split()
    n = len(tokens1)
    m = len(tokens2)

    # Initialize matrix
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i * gap_score
    for j in range(m + 1):
        dp[0][j] = j * gap_score

    # Fill matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match = dp[i-1][j-1] + (match_score if tokens1[i-1] == tokens2[j-1] else mismatch_score)
            delete = dp[i-1][j] + gap_score
            insert = dp[i][j-1] + gap_score
            dp[i][j] = max(match, delete, insert)

    # Traceback
    aligned1 = []
    aligned2 = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + (match_score if tokens1[i-1] == tokens2[j-1] else mismatch_score):
            aligned1.insert(0, tokens1[i-1])
            aligned2.insert(0, tokens2[j-1])
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + gap_score:
            aligned1.insert(0, tokens1[i-1])
            aligned2.insert(0, '<eps>')
            i -= 1
        else:
            aligned1.insert(0, '<eps>')
            aligned2.insert(0, tokens2[j-1])
            j -= 1

    return aligned1, aligned2

def align_sequences(sequences, reference):
    """
    Align multiple sequences with reference using Needleman-Wunsch.
    Returns list of aligned sequences (including reference).
    """
    aligned_sequences = []
    for seq in sequences + [reference]:
        aligned_ref, aligned_seq = needleman_wunsch_align(reference, seq)
        aligned_sequences.append(aligned_seq)
    return aligned_sequences

def build_lattice(aligned_sequences):
    """
    Build lattice from aligned sequences.
    Returns list of dicts: each bin {token: {'freq': count, 'confidence': 'high'/'low'}}
    """
    num_bins = len(aligned_sequences[0])  # All aligned to same length
    lattice = [defaultdict(lambda: {'freq': 0, 'confidence': 'low'}) for _ in range(num_bins)]

    # Count frequencies (exclude reference for consensus)
    model_aligned = aligned_sequences[:-1]  # Last is reference
    num_models = len(model_aligned)  # ADDED: correct denominator

    for bin_idx in range(num_bins):
        for seq in model_aligned:
            token = seq[bin_idx]
            if token != '<eps>':
                lattice[bin_idx][token]['freq'] += 1

        # Set confidence: >=60% of models (3 out of 5)
        for token, data in lattice[bin_idx].items():
            freq = data['freq']
            ratio = freq / num_models if num_models > 0 else 0
            # ADDED debug print
            print(f"DEBUG consensus: token={token}, freq={freq}, ratio={ratio:.2f}")
            if ratio >= 0.6:  # ADDED ">="
                data['confidence'] = 'high'

    # Always include reference token
    ref_seq = aligned_sequences[-1]
    for bin_idx in range(num_bins):
        ref_token = ref_seq[bin_idx]
        if ref_token != '<eps>':
            lattice[bin_idx][ref_token]['freq'] += 1  # Reference counts separately

    return lattice

def lattice_wer(prediction, lattice):
    """
    Compute WER against lattice, handling <eps> correctly.
    """
    pred_tokens = prediction.split()
    ref_length = sum(1 for bin in lattice if any(token != '<eps>' for token in bin.keys()))

    substitutions = 0
    deletions = 0
    insertions = 0

    pred_idx = 0
    for bin_dict in lattice:
        valid_tokens = {k for k in bin_dict.keys() if k != '<eps>'}
        if not valid_tokens:
            continue  # Skip empty bins

        if pred_idx < len(pred_tokens):
            pred_token = pred_tokens[pred_idx]
            if pred_token in valid_tokens:
                pred_idx += 1
            else:
                substitutions += 1
                pred_idx += 1
        else:
            deletions += 1

    insertions = max(0, len(pred_tokens) - pred_idx)

    total_errors = substitutions + deletions + insertions
    wer = total_errors / ref_length if ref_length > 0 else 0
    return wer

def generalized_pipeline(sentences, reference):
    """
    Generalized pipeline: align, build lattice, compute WER for each sentence.

    Args:
        sentences: list of str (predictions to evaluate)
        reference: str

    Returns:
        dict: lattice, wers
    """
    sequences = sentences + [reference]
    aligned_sequences = align_sequences(sequences, reference)
    lattice = build_lattice(aligned_sequences)

    wers = {}
    for i, pred in enumerate(sentences):
        wers[f"prediction_{i}"] = lattice_wer(pred, lattice)

    return {
        'aligned_sequences': aligned_sequences,
        'lattice': lattice,
        'wers': wers
    }

# Example usage
if __name__ == "__main__":
    # Sample data
    reference = "यह एक परीक्षण वाक्य है"
    model_outputs = [
        "यह एक टेस्ट सेंटेंस है",
        "यह एक परीक्षण वाक्य है",
        "यह एक टेस्ट वाक्य है",
        "यह एक परीक्षण सेंटेंस है",
        "यह एक टेस्ट सेंटेंस है"
    ]

    # Align sequences
    sequences = model_outputs + [reference]
    aligned_sequences = align_sequences(sequences, reference)
    print("Aligned sequences:")
    for i, seq in enumerate(aligned_sequences):
        print(f"Seq {i}: {seq}")

    # Build lattice
    lattice = build_lattice(aligned_sequences)
    print("\nLattice bins:")
    for i, bin_dict in enumerate(lattice):
        print(f"Bin {i}: {dict(bin_dict)}")
        high_conf = [k for k, v in bin_dict.items() if v['confidence'] == 'high']
        if high_conf:
            print(f"  High-confidence tokens: {high_conf}")

    # Evaluate a prediction
    test_pred = "यह एक टेस्ट वाक्य है"
    wer = lattice_wer(test_pred, lattice)
    print(f"\nLattice WER for '{test_pred}': {wer:.4f}")

    # Generalized pipeline example
    predictions = ["यह एक टेस्ट वाक्य है", "यह एक परीक्षण सेंटेंस है"]
    result = generalized_pipeline(predictions, reference)
    print("\nGeneralized Pipeline Results:")
    print("WERs:", result['wers'])