"""
Voiceover Generation Module

Converts the text from the script into an audio file, then extracts
exact word-level timestamps using Forced Alignment APIs for perfect sync.
"""

import os
import sys
import time
import json
import logging
import argparse
import requests
import pyttsx3
import mutagen
from typing import Dict, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

VOICE_MAP = {
    "trivia": {
        "elevenlabs_id": os.getenv("VOICE_ID_TRIVIA", "EXAVITQu4vr4xnSDxMaL"),
        "local_rate": 180
    },
    "scary_story": {
        "elevenlabs_id": os.getenv("VOICE_ID_SCARY", "onwK4e9ZLuTAKqWW03F9"), 
        "local_rate": 130
    }
}

def _generate_elevenlabs(text: str, output_path: str, voice_id: str) -> None:
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key": Config.ELEVENLABS_API_KEY or ""
    }
    data = {
        "text": text,
        "model_id": "eleven_flash_v2_5",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.5}
    }

    for attempt in range(3):
        try:
            response = requests.post(url, json=data, headers=headers)
            response.raise_for_status()
            with open(output_path, "wb") as f:
                f.write(response.content)
            return
        except requests.exceptions.RequestException as e:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)

def _generate_local(text: str, output_path: str, rate: int) -> None:
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', rate) 
        engine.save_to_file(text, output_path)
        engine.runAndWait()
    except Exception as e:
        logger.error(f"Local TTS failed: {e}")
        raise

def _align_elevenlabs(audio_path: str, text: str) -> dict:
    """Calls ElevenLabs v1/forced-alignment endpoint."""
    url = "https://api.elevenlabs.io/v1/forced-alignment"
    headers = {"xi-api-key": Config.ELEVENLABS_API_KEY or ""}
    
    with open(audio_path, "rb") as f:
        files = {"file": (os.path.basename(audio_path), f, "audio/mpeg")}
        data = {"text": text}
        response = requests.post(url, headers=headers, files=files, data=data)
        response.raise_for_status()
        return response.json()

def _align_local(audio_path: str) -> dict:
    """Uses faster-whisper to align locally generated pyttsx3 audio."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        logger.error("Missing faster-whisper. Run: pip install faster-whisper")
        raise
        
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio_path, word_timestamps=True)
    
    words = []
    for segment in segments:
        for word in segment.words:
            words.append({
                "text": word.word.strip(),
                "start": word.start,
                "end": word.end
            })
    return {"words": words}

def generate_voiceover(script_data: Dict[str, Any], run_id: str, content_type: str = "trivia") -> Dict[str, Any]:
    text_parts = [script_data.get("hook", "")]
    text_parts.extend([line["text"] for line in script_data.get("script_lines", [])])
    text_parts.append(script_data.get("cta", ""))
    
    full_text = " ".join(filter(bool, text_parts))
    
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", run_id)
    os.makedirs(output_dir, exist_ok=True)

    voice_settings = VOICE_MAP.get(content_type, VOICE_MAP["trivia"])
    alignment_path = os.path.join(output_dir, "alignment.json")

    # 1. Generate Audio
    if Config.TTS_PROVIDER == "elevenlabs":
        output_path = os.path.join(output_dir, "voiceover.mp3")
        _generate_elevenlabs(full_text, output_path, voice_settings["elevenlabs_id"])
        
        logger.info("Extracting word timestamps via ElevenLabs Forced Alignment...")
        alignment_data = _align_elevenlabs(output_path, full_text)
    else:
        output_path = os.path.join(output_dir, "voiceover.wav")
        _generate_local(full_text, output_path, voice_settings["local_rate"])
        
        logger.info("Extracting word timestamps via faster-whisper...")
        alignment_data = _align_local(output_path)

    # 2. Save Alignment Data
    with open(alignment_path, "w", encoding="utf-8") as f:
        json.dump(alignment_data, f, indent=2)

    audio_meta = mutagen.File(output_path)
    duration = audio_meta.info.length

    logger.info(f"Generated {content_type} voiceover and alignment. Duration: {duration:.2f}s")
    return {"audio_path": output_path, "duration": duration, "alignment_path": alignment_path}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--content_type", choices=["trivia", "scary_story"], default="trivia")
    args = parser.parse_args()

    script_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", args.run_id, "script.json")
    with open(script_path, "r") as f:
        test_script = json.load(f)

    result = generate_voiceover(test_script, args.run_id, args.content_type)
    print(f"Path: {result['audio_path']} | Alignment: {result['alignment_path']}")
