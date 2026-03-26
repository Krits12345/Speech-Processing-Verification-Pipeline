# data_loader.py
import os
import json
import requests
from pathlib import Path

def load_data_from_json(json_file_path, audio_dir='data/audio', transcript_dir='data/transcripts'):
    """
    Load dataset from JSON file containing audio and transcription URLs.
    
    Ensures that even if audio download fails, the text is still preserved for
    preprocessing and word spelling classification.

    Args:
        json_file_path (str): Path to the JSON file with data entries.
        audio_dir (str): Directory to save downloaded audio files.
        transcript_dir (str): Directory to save fetched transcriptions.

    Returns:
        tuple: (dataset, total_samples, successful_downloads)
            - dataset (list): List of dictionaries with 'audio_path', 'text', 'duration'
            - total_samples (int): Total entries in the JSON file
            - successful_downloads (int): Number of audio files successfully downloaded
    """
    # Create directories if they don't exist
    Path(audio_dir).mkdir(parents=True, exist_ok=True)
    Path(transcript_dir).mkdir(parents=True, exist_ok=True)

    # Load JSON data
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    dataset = []
    total_samples = len(data)
    print(f"Total samples in JSON: {total_samples}")

    successful_downloads = 0
    for i, entry in enumerate(data):
        rec_url = entry.get('rec_url_gcp', None)
        trans_url = entry.get('transcription_url', None)
        duration = entry.get('duration', 0.0)

        audio_path = None
        # Download audio if URL exists
        if rec_url:
            audio_filename = f"audio_{i}.wav"
            audio_path = os.path.join(audio_dir, audio_filename)
            try:
                response = requests.get(rec_url, timeout=30)
                response.raise_for_status()
                with open(audio_path, 'wb') as f:
                    f.write(response.content)
                successful_downloads += 1
            except Exception as e:
                print(f"Failed to download audio from {rec_url}: {e}")
                audio_path = None  # keep None but continue to save text

        # Fetch transcription
        text = ""
        if trans_url:
            try:
                response = requests.get(trans_url, timeout=30)
                response.raise_for_status()
                trans_data = response.json()
                # Sometimes transcription JSON is list of segments
                if isinstance(trans_data, list):
                    # concatenate all segments' text
                    text = " ".join([seg.get("text", "") for seg in trans_data])
                elif isinstance(trans_data, dict):
                    text = trans_data.get('text', '')
            except Exception as e:
                print(f"Failed to fetch transcription from {trans_url}: {e}")
                text = ""

        # Save transcription locally (optional)
        trans_filename = f"transcript_{i}.txt"
        trans_path = os.path.join(transcript_dir, trans_filename)
        with open(trans_path, 'w', encoding='utf-8') as f:
            f.write(text)

        # Add sample to dataset even if audio download failed
        dataset.append({
            'audio_path': audio_path,
            'text': text,
            'duration': duration
        })

    print(f"Successfully downloaded audio samples: {successful_downloads}")
    print(f"Total dataset entries loaded (text included): {len(dataset)}")
    return dataset, total_samples, successful_downloads