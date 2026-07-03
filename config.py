"""
Global Configuration Module

Loads environment variables using python-dotenv and provides a centralized
Config class for all tunable values. Validates required secrets upon import.
"""

import os
from dotenv import load_dotenv

# Load environment variables from the .env file in the project root
load_dotenv()

class Config:
    """Centralized configuration values and secrets for the video pipeline."""
    
    # --- Gemini Settings ---
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
    # Using the fast, cost-effective flash model by default
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    
    # --- Pexels Settings ---
    PEXELS_API_KEY: str | None = os.getenv("PEXELS_API_KEY")
    
    # --- TTS Settings ---
    TTS_PROVIDER: str = os.getenv("TTS_PROVIDER", "local").lower()
    ELEVENLABS_API_KEY: str | None = os.getenv("ELEVENLABS_API_KEY")
    ELEVENLABS_VOICE_ID: str = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
    
    # --- Video/Assembly Settings ---
    # Default fallback duration bumped to 75 seconds to ensure monetization eligibility
    VIDEO_TARGET_DURATION: int = int(os.getenv("VIDEO_TARGET_DURATION", "75"))
    VIDEO_WIDTH: int = int(os.getenv("VIDEO_WIDTH", "1080"))
    VIDEO_HEIGHT: int = int(os.getenv("VIDEO_HEIGHT", "1920"))
    VIDEO_FPS: int = int(os.getenv("VIDEO_FPS", "30"))
    
    # Font settings for burned-in captions
    CAPTION_FONT: str = os.getenv("CAPTION_FONT", "Arial-Bold")
    CAPTION_FONT_SIZE: int = int(os.getenv("CAPTION_FONT_SIZE", "70"))
    CAPTION_COLOR: str = os.getenv("CAPTION_COLOR", "white")

    # --- Background Music Settings ---
    BACKGROUND_MUSIC_ENABLED: bool = os.getenv("BACKGROUND_MUSIC_ENABLED", "true").lower() == "true"

    @classmethod
    def validate(cls) -> None:
        """
        Validates that all required configuration variables are present.
        Raises ValueError if any critical secrets are missing.
        """
        missing_keys = []
        
        if not cls.GEMINI_API_KEY:
            missing_keys.append("GEMINI_API_KEY")
            
        if not cls.PEXELS_API_KEY:
            missing_keys.append("PEXELS_API_KEY")
            
        if cls.TTS_PROVIDER == "elevenlabs" and not cls.ELEVENLABS_API_KEY:
            missing_keys.append("ELEVENLABS_API_KEY (required when TTS_PROVIDER is 'elevenlabs')")
            
        if missing_keys:
            raise ValueError(
                f"Configuration Error. Missing required environment variables: {', '.join(missing_keys)}. "
                "Please check your .env file."
            )

# Execute validation immediately when the module is imported
Config.validate()