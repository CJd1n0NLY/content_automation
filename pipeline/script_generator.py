"""
Script Generator Module

Uses the Gemini API to generate structured short-form video scripts.
Supports multiple content styles ("trivia" or "scary_story").
Scripts are intentionally paced to exceed 60 seconds for monetization.
"""

import os
import sys
import json
import time
import logging
import argparse
from typing import Dict, Any

from pydantic import BaseModel, Field, ValidationError
from google import genai
from google.genai import types

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# --- Pydantic Schemas ---

class ScriptLine(BaseModel):
    """Represents a single caption chunk and its visual requirement."""
    text: str = Field(..., description="The spoken text and caption for this chunk.")
    search_keyword: str = Field(..., description="1-3 word search term to find a specific Pexels stock video matching this line.")

class VideoScript(BaseModel):
    """The root schema for the expected Gemini output."""
    topic: str = Field(..., description="The core topic of the video.")
    hook: str = Field(..., description="First 3 seconds spoken text.")
    script_lines: list[ScriptLine] = Field(..., description="The body of the video, broken into individual spoken lines with associated keywords.")
    cta: str = Field(..., description="Call to action text. Leave blank if content_type requires no CTA.")
    estimated_duration_seconds: float = Field(..., description="Total estimated duration in seconds.")

# --- Core Logic ---

def _call_gemini_with_retries(client: genai.Client, model: str, prompt: str, config: types.GenerateContentConfig, max_retries: int = 3) -> str:
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config
            )
            return response.text
        except Exception as e:
            logger.warning(f"Gemini API attempt {attempt + 1} failed: {e}")
            if attempt == max_retries - 1:
                logger.error("Max retries reached for Gemini API. Failing pipeline.")
                raise
            time.sleep(2 ** attempt)

def generate_script(topic: str, run_id: str, content_type: str = "trivia") -> Dict[str, Any]:
    client = genai.Client(api_key=Config.GEMINI_API_KEY)
    schema_str = json.dumps(VideoScript.model_json_schema(), indent=2)

    # Added explicit length requirements to guarantee monetization eligibility
    if content_type == "scary_story":
        tone_instruction = (
            "TONE: Slow-build tension, atmospheric pacing, second-person or first-person narration. "
            "LENGTH: The script MUST contain 160-190 words to ensure the final spoken audio exceeds 65 seconds. "
            "HOOK: Must plant unease immediately. "
            "CTA: Ask a polarizing or unanswerable question to drive comments. End abruptly on a creepy beat. "
            "KEYWORDS: Dark, foggy, abandoned, night-time, eerie, unsettling footage."
        )
    else:
        tone_instruction = (
            "TONE: Fast, punchy, modern internet tone (Gen-Z energy). "
            "LENGTH: The script MUST contain 180-210 words to ensure the final spoken audio exceeds 65 seconds. "
            "HOOK: Pattern-interrupt (e.g., 'You've been doing X wrong your whole life'). "
            "CTA: Ask a polarizing or unanswerable question to drive comments. "
            "KEYWORDS: Bright, fast, everyday objects, dynamic, colorful footage."
        )

    system_instruction = (
        "You are an expert short-form video scriptwriter. "
        f"Write a highly engaging script for the topic provided. \n\n{tone_instruction}\n\n"
        "Break the body into short, digestible `script_lines` (approx 5-10 words each). "
        "For EACH line, provide a highly specific `search_keyword` for Pexels background footage that matches the scene visually. "
        "You MUST return ONLY valid JSON that strictly matches this JSON schema:\n"
        f"{schema_str}"
    )

    api_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        temperature=0.7,
    )

    logger.info(f"Generating '{content_type}' script for topic: '{topic}'")
    raw_json = _call_gemini_with_retries(client, Config.GEMINI_MODEL, f"Topic: {topic}", api_config)
    
    try:
        script_data = VideoScript.model_validate_json(raw_json)
    except ValidationError as ve:
        logger.warning(f"Pydantic validation failed. Retrying with error correction...\n{ve}")
        correction_prompt = f"Topic: {topic}\n\nFix these validation errors:\n{ve}"
        raw_json = _call_gemini_with_retries(client, Config.GEMINI_MODEL, correction_prompt, api_config)
        script_data = VideoScript.model_validate_json(raw_json)

    final_dict = script_data.model_dump()

    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", run_id)
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "script.json")
    
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_dict, f, indent=2)

    logger.info(f"Script successfully validated and saved to {out_path}")
    return final_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True)
    parser.add_argument("--content_type", choices=["trivia", "scary_story"], default="trivia")
    args = parser.parse_args()

    test_run_id = f"test_run_{int(time.time())}"
    result = generate_script(args.topic, test_run_id, args.content_type)
    print(json.dumps(result, indent=2))