import os
import librosa
import soundfile as sf
import re
from pathlib import Path

def preprocess_audio(audio_path, output_path, sample_rate=16000):
    """
    Convert audio to 16kHz mono and save.

    Args:
        audio_path (str): Path to input audio.
        output_path (str): Path to save processed audio.
        sample_rate (int): Target sample rate.

    Returns:
        float: Duration of the audio in seconds.
    """
    # Load audio
    audio, sr = librosa.load(audio_path, sr=None)

    # Convert to mono if stereo
    if audio.ndim > 1:
        audio = librosa.to_mono(audio)

    # Resample to 16kHz
    if sr != sample_rate:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)

    # Save
    sf.write(output_path, audio, sample_rate)

    # Get duration
    duration = len(audio) / sample_rate
    return duration

def normalize_text(text):
    """
    Normalize Hindi text: remove extra spaces, punctuation, and other fixes.

    Args:
        text (str): Input text.

    Returns:
        str: Normalized text.
    """
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove punctuation (for ASR, sometimes helps)
    text = re.sub(r'[^\w\s]', '', text)

    # Lowercase (though Hindi may not need, but for consistency)
    text = text.lower()

    return text

def preprocess_dataset(dataset, processed_audio_dir='data/processed_audio', min_duration=1.0, max_duration=30.0):
    """
    Preprocess the dataset: convert audio, normalize text, filter by duration.

    Args:
        dataset (list): List of dicts with 'audio_path', 'text', 'duration'.
        processed_audio_dir (str): Directory to save processed audio.
        min_duration (float): Minimum duration in seconds.
        max_duration (float): Maximum duration in seconds.

    Returns:
        list: Filtered and processed dataset.
    """
    Path(processed_audio_dir).mkdir(parents=True, exist_ok=True)

    processed_dataset = []
    for i, item in enumerate(dataset):
        audio_path = item['audio_path']
        text = item['text']
        duration = item['duration']

        # Normalize text
        normalized_text = normalize_text(text)

        # Filter by duration using provided duration
        if not (min_duration <= duration <= max_duration):
            continue

        # Process audio
        processed_audio_filename = f"processed_audio_{i}.wav"
        processed_audio_path = os.path.join(processed_audio_dir, processed_audio_filename)
        try:
            _ = preprocess_audio(audio_path, processed_audio_path)  # Still process to ensure format
        except Exception as e:
            print(f"Failed to process audio {audio_path}: {e}")
            continue

        processed_dataset.append({
            'audio': processed_audio_path,
            'text': normalized_text
        })

    return processed_dataset