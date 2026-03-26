#!/usr/bin/env python3
"""Test imports one by one"""

import sys

print("1: data_loader")
sys.stdout.flush()
from data_loader import load_data_from_json

print("2: preprocessor")
sys.stdout.flush()
from preprocessor import preprocess_dataset

print("3: evaluator")
sys.stdout.flush()
from evaluator import evaluate_baseline_and_finetuned

print("4: error_analyzer")
sys.stdout.flush()
from error_analyzer import collect_errors, analyze_errors

print("5: text_cleaner")
sys.stdout.flush()
from text_cleaner import normalize_numbers, detect_english_words, clean_text

print("6: word_classifier")
sys.stdout.flush()
from word_classifier import extract_unique_words, analyze_words

print("7: lattice_evaluator")
sys.stdout.flush()
from lattice_evaluator import generalized_pipeline

print("All imports complete!")
