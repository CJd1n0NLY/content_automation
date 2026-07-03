"""
Stock Footage Module

Fetches background video clips per scene. Ensures diverse clips, prioritizes
vertical orientation, handles caching, and loops assets to cover duration gaps.
"""

import os
import sys
import time
import json
import logging
import argparse
import requests
from typing import List, Dict, Any, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def _requests_retry_get(url: str, headers: dict, params: dict = None, stream: bool = False) -> requests.Response:
    for attempt in range(3):
        try:
            response = requests.get(url, headers=headers, params=params, stream=stream, timeout=15)
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)

def _get_best_video_link(video_files: List[Dict[str, Any]]) -> Optional[str]:
    """Finds the best vertical/HD link."""
    if not video_files:
        return None
    
    # Priority 1: HD and Vertical
    hd_vert = [f for f in video_files if f.get('quality') == 'hd' and f.get('width', 1) < f.get('height', 0)]
    if hd_vert:
        return hd_vert[0].get('link')
    
    # Priority 2: Any HD
    hd_files = [f for f in video_files if f.get('quality') == 'hd']
    if hd_files:
        return hd_files[0].get('link')
    
    return video_files[0].get('link')

def fetch_background_clips(script_lines: List[Dict[str, Any]], target_duration: float, run_id: str, content_type: str = "trivia") -> List[Dict[str, Any]]:
    """
    Searches Pexels per script line, downloads vertical videos, and ensures
    we have enough footage to cover the target_duration by cycling if necessary.
    """
    cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "pexels")
    os.makedirs(cache_dir, exist_ok=True)
    headers = {"Authorization": Config.PEXELS_API_KEY or ""}
    
    fetched_clips = []
    seen_video_ids = set()
    total_fetched_duration = 0.0

    fallback_keyword = "abstract dark" if content_type == "scary_story" else "abstract satisfying"
    scenes_needed = len(script_lines)

    for i, line in enumerate(script_lines):
        keyword = line.get("search_keyword", fallback_keyword)
        logger.info(f"Scene {i+1}/{scenes_needed}: Querying '{keyword}'")
        
        search_url = "https://api.pexels.com/videos/search"
        params = {"query": keyword, "orientation": "portrait", "size": "medium", "per_page": 10}

        try:
            data = _requests_retry_get(search_url, headers=headers, params=params).json()
            videos = data.get("videos", [])
        except Exception:
            videos = []

        if not videos:
            logger.warning(f"No results for '{keyword}', using fallback '{fallback_keyword}'.")
            try:
                params["query"] = fallback_keyword
                data = _requests_retry_get(search_url, headers=headers, params=params).json()
                videos = data.get("videos", [])
            except:
                pass

        # Find first unseen valid clip from the batch
        selected_video = None
        for v in videos:
            if v.get("id") not in seen_video_ids and _get_best_video_link(v.get("video_files", [])):
                selected_video = v
                break
        
        if not selected_video:
            continue

        vid_id = selected_video.get("id")
        duration = float(selected_video.get("duration", 0))
        link = _get_best_video_link(selected_video.get("video_files", []))
        
        seen_video_ids.add(vid_id)
        file_path = os.path.join(cache_dir, f"pexels_{vid_id}.mp4")

        if os.path.exists(file_path):
            logger.info(f"Cache hit for video {vid_id}.")
        else:
            try:
                response = _requests_retry_get(link, headers={}, stream=True)
                with open(file_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk: f.write(chunk)
            except Exception as e:
                logger.error(f"Download failed for {vid_id}: {e}")
                if os.path.exists(file_path): os.remove(file_path)
                continue

        fetched_clips.append({"path": file_path, "duration": duration})
        total_fetched_duration += duration

    logger.info(f"Fetched {len(fetched_clips)} unique clips for {scenes_needed} scenes. "
                f"Total unique duration: {total_fetched_duration:.2f}s (Target: {target_duration:.2f}s)")

    # If short on duration, loop through our fetched clips round-robin to fill the gap
    final_sequence = list(fetched_clips)
    current_duration = total_fetched_duration

    if current_duration < target_duration and fetched_clips:
        logger.warning(f"Duration gap detected. Looping assets to reach {target_duration}s.")
        loop_index = 0
        while current_duration < target_duration:
            clip = fetched_clips[loop_index % len(fetched_clips)]
            final_sequence.append(clip)
            current_duration += clip["duration"]
            loop_index += 1

    return [c["path"] for c in final_sequence]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--content_type", choices=["trivia", "scary_story"], default="trivia")
    args = parser.parse_args()

    script_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", args.run_id, "script.json")
    with open(script_path, "r") as f:
        test_script = json.load(f)

    target_duration = test_script.get("estimated_duration_seconds", 30.0)
    lines = test_script.get("script_lines", [])

    paths = fetch_background_clips(lines, target_duration, args.run_id, args.content_type)
    for p in paths:
        print(f"Using clip: {p}")