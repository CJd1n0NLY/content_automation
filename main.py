"""
Main Orchestrator Module

Provides a unified CLI wrapper to execute the entire short-form content pipeline 
sequentially (Phases 2 through 5). Generates unique run IDs, handles logging,
measures elapsed time per stage, and stops cleanly on any intermediate error.
"""

import os
import time
import logging
import argparse
import sys
from typing import Dict, Any

# Import modular pipeline steps
from pipeline.script_generator import generate_script
from pipeline.voiceover import generate_voiceover
from pipeline.stock_footage import fetch_background_clips
from pipeline.assembler import assemble_video

# Set up logging for the orchestrator
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("orchestrator")

def run_pipeline(topic: str, content_type: str) -> None:
    """
    Executes the full automated video generation pipeline sequentially.
    
    Args:
        topic (str): The video topic requested by the user.
        content_type (str): The content profile ('trivia' or 'scary_story').
    """
    pipeline_start = time.time()
    
    # 1. Generate a unique, timestamp-based run_id for tracking artifacts
    run_id = f"{content_type}_{int(time.time())}"
    logger.info(f"====== STARTING PIPELINE RUN: {run_id} ======")
    logger.info(f"Topic: '{topic}' | Content Type: '{content_type}'")

    # 2. Phase 2: Script Generation
    logger.info("--- [STAGE 1/4] Executing Script Generation ---")
    stage_start = time.time()
    try:
        script_data = generate_script(topic, run_id, content_type)
        logger.info(f"Stage 1 Success. Elapsed: {time.time() - stage_start:.2f}s")
    except Exception as e:
        logger.error(f"FATAL ERROR in Stage 1 (Script Generation): {e}")
        sys.exit(1)

    # 3. Phase 3: Voiceover & Alignment
    logger.info("--- [STAGE 2/4] Executing Voiceover & Forced Alignment ---")
    stage_start = time.time()
    try:
        voiceover_data = generate_voiceover(script_data, run_id, content_type)
        audio_path = voiceover_data["audio_path"]
        duration = voiceover_data["duration"]
        logger.info(f"Stage 2 Success. Audio duration: {duration:.2f}s. Elapsed: {time.time() - stage_start:.2f}s")
    except Exception as e:
        logger.error(f"FATAL ERROR in Stage 2 (Voiceover Generation): {e}")
        sys.exit(1)

    # 4. Phase 4: Stock Footage Extraction
    logger.info("--- [STAGE 3/4] Fetching Per-Scene Stock Clips ---")
    stage_start = time.time()
    try:
        # Pass the individual scene lines and total audio duration down
        clip_paths = fetch_background_clips(
            script_lines=script_data.get("script_lines", []),
            target_duration=duration,
            run_id=run_id,
            content_type=content_type
        )
        logger.info(f"Stage 3 Success. Secured {len(clip_paths)} clips. Elapsed: {time.time() - stage_start:.2f}s")
    except Exception as e:
        logger.error(f"FATAL ERROR in Stage 3 (Stock Footage Retrieval): {e}")
        sys.exit(1)

    # 5. Phase 5: Compositing and Assembly
    logger.info("--- [STAGE 4/4] Compositing Final Video Assets ---")
    stage_start = time.time()
    try:
        final_video_path = assemble_video(
            audio_path=audio_path,
            clip_paths=clip_paths,
            script_data=script_data,
            run_id=run_id
        )
        logger.info(f"Stage 4 Success. Elapsed: {time.time() - stage_start:.2f}s")
    except Exception as e:
        logger.error(f"FATAL ERROR in Stage 4 (Video Compositing): {e}")
        sys.exit(1)

    # 6. Pipeline Wrap-Up
    total_elapsed = time.time() - pipeline_start
    logger.info("====== PIPELINE RUN COMPLETED SUCCESSFULLY ======")
    logger.info(f"Final Rendered File: {final_video_path}")
    logger.info(f"Total Combined Pipeline Execution Time: {total_elapsed:.2f}s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Programmatic Content Automation Pipeline CLI Orchestrator.")
    
    parser.add_argument(
        "--topic", 
        required=True, 
        help="The trending topic or theme you want the video pipeline to process."
    )
    parser.add_argument(
        "--content_type", 
        choices=["trivia", "scary_story"], 
        default="trivia",
        help="Select the content style type. Dictates script tone, pacing, voice, and footage aesthetics."
    )
    parser.add_argument(
        "--skip-post", 
        action="store_true", 
        help="Flag to skip automatic distribution posting (reserved for Phase 7 implementation)."
    )

    args = parser.parse_args()
    
    run_pipeline(topic=args.topic, content_type=args.content_type)