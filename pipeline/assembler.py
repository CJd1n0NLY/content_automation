"""
Video Assembler Module

Composites background video clips, the voiceover audio track, and timed 
burned-in captions synchronized dynamically via forced alignment data.
"""

import os
import sys
import re
import json
import logging
import argparse
import textwrap
import numpy as np
from typing import List, Dict, Any

from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import (
    VideoFileClip,
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    concatenate_videoclips
)
import moviepy.video.fx.all as vfx

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def _create_caption_clip(text: str, duration: float, width: int, height: int) -> ImageClip:
    img = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("arialbd.ttf", Config.CAPTION_FONT_SIZE)
    except IOError:
        try:
            font = ImageFont.truetype("arial.ttf", Config.CAPTION_FONT_SIZE)
        except IOError:
            font = ImageFont.load_default()

    wrapped_text = textwrap.fill(text, width=22)
    bbox = draw.textbbox((0, 0), wrapped_text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    
    x = (width - text_w) / 2
    y = (height - text_h) / 2 - 100 
    
    stroke_color = "black"
    stroke_width = 3
    for dx in range(-stroke_width, stroke_width + 1):
        for dy in range(-stroke_width, stroke_width + 1):
            draw.text((x + dx, y + dy), wrapped_text, font=font, fill=stroke_color, align="center")
            
    draw.text((x, y), wrapped_text, font=font, fill=Config.CAPTION_COLOR, align="center")
    
    img_array = np.array(img)
    return ImageClip(img_array).set_duration(duration)

def _format_video_clip(clip: VideoFileClip, target_w: int, target_h: int) -> VideoFileClip:
    target_ratio = target_w / target_h
    clip_ratio = clip.w / clip.h
    
    if clip_ratio > target_ratio:
        new_w = int(clip.h * target_ratio)
        clip = vfx.crop(clip, width=new_w, height=clip.h, x_center=clip.w / 2)
    else:
        new_h = int(clip.w / target_ratio)
        clip = vfx.crop(clip, width=clip.w, height=new_h, y_center=clip.h / 2)
        
    return clip.resize(newsize=(target_w, target_h))

def assemble_video(audio_path: str, clip_paths: List[str], script_data: Dict[str, Any], run_id: str) -> str:
    logger.info("Starting video assembly...")
    
    audio_clip = AudioFileClip(audio_path)
    total_duration = audio_clip.duration
    target_w, target_h = Config.VIDEO_WIDTH, Config.VIDEO_HEIGHT

    # 1. Load Forced Alignment Data FIRST so we can time the background clips
    alignment_path = os.path.join(os.path.dirname(audio_path), "alignment.json")
    try:
        with open(alignment_path, "r", encoding="utf-8") as f:
            aligned_words = json.load(f).get("words", [])
    except Exception as e:
        logger.warning(f"Failed to load alignment data, falling back to empty. Error: {e}")
        aligned_words = []

    script_lines = script_data.get("script_lines", [])
    hook = script_data.get("hook", "")
    cta = script_data.get("cta", "")
    all_lines = [{"text": hook}] + script_lines + [{"text": cta}]
    
    # Text-matching to map timestamps to lines regardless of tokenization differences
    aligned_idx = 0
    for item in all_lines:
        line_text_clean = re.sub(r'[\W_]+', '', item.get("text", "")).lower()
        if not line_text_clean:
            item["start_time"] = aligned_words[aligned_idx]["start"] if aligned_idx < len(aligned_words) else 0.0
            item["end_time"] = item["start_time"]
            continue
            
        accumulated_text = ""
        item["start_time"] = aligned_words[aligned_idx]["start"] if aligned_idx < len(aligned_words) else 0.0
        
        while aligned_idx < len(aligned_words):
            word_data = aligned_words[aligned_idx]
            word_clean = re.sub(r'[\W_]+', '', word_data.get("text", "")).lower()
            
            if not word_clean:
                aligned_idx += 1
                continue
                
            accumulated_text += word_clean
            item["end_time"] = word_data.get("end", item["start_time"])
            aligned_idx += 1
            
            # If we've collected 90% of the characters for this line, we match it!
            if len(accumulated_text) >= len(line_text_clean) * 0.9:
                break

    # 2. Process Background Video Clips EXACTLY matched to scenes
    processed_clips = []
    num_scenes = len(script_lines)
    
    for i, line in enumerate(script_lines):
        # Determine the contiguous time window for this scene
        if i == 0:
            scene_start = 0.0
        else:
            scene_start = line.get("start_time", 0.0)
            
        if i < num_scenes - 1:
            scene_end = script_lines[i + 1].get("start_time", scene_start + 1.0)
        else:
            scene_end = total_duration
            
        # Hard bounds
        if scene_start >= total_duration:
            break
        if scene_end > total_duration:
            scene_end = total_duration
            
        req_duration = scene_end - scene_start
        if req_duration <= 0:
            continue
            
        # Get the corresponding clip (safeguard with modulo in case clip count mismatches)
        c_path = clip_paths[i % len(clip_paths)]
        
        try:
            vc = VideoFileClip(c_path).without_audio()
            vc = _format_video_clip(vc, target_w, target_h)
            
            # Trim or loop to perfectly fit the req_duration
            if vc.duration < req_duration:
                vc = vfx.loop(vc, duration=req_duration)
            else:
                vc = vc.subclip(0, req_duration)
                
            processed_clips.append(vc)
            
            # Log the exact placement mapping
            logger.info(f"Scene {i+1}/{num_scenes}: clip {os.path.basename(c_path)} placed at {scene_start:.2f}s-{scene_end:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to process video clip {c_path}: {e}")
            
    if not processed_clips:
        raise RuntimeError("No valid video clips found to assemble.")

    # Since all processed clips are perfectly timed to seamlessly touch end-to-end,
    # we can safely compose them as a flat sequence.
    bg_sequence = concatenate_videoclips(processed_clips, method="compose")
    
    # Safety check in case floating point arithmetic drifted slightly
    if bg_sequence.duration > total_duration:
        bg_sequence = bg_sequence.subclip(0, total_duration)

    # 3. Build Caption Clips synced tightly to extracted times
    caption_clips = []
    for i, line in enumerate(script_lines):
        start_time = line.get("start_time", 0.0)
        end_time = line.get("end_time", start_time + 1.0)
        
        # Visually connect the caption to the start of the next line (or CTA)
        if i < len(script_lines) - 1:
            end_time = max(end_time, script_lines[i + 1].get("start_time", end_time))
        else:
            end_time = max(end_time, all_lines[-1].get("start_time", end_time))
            
        # Hard bounds
        if start_time >= total_duration:
            break
        if end_time > total_duration:
            end_time = total_duration
            
        duration = end_time - start_time
        if duration <= 0:
            continue
            
        text_clip = _create_caption_clip(line["text"], duration, target_w, target_h)
        text_clip = text_clip.set_start(start_time).set_position("center")
        caption_clips.append(text_clip)

    # 4. Final Compositing
    final_video = CompositeVideoClip([bg_sequence] + caption_clips)
    final_video = final_video.set_audio(audio_clip)

    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", run_id)
    os.makedirs(output_dir, exist_ok=True)
    final_output_path = os.path.join(output_dir, "final.mp4")

    logger.info(f"Rendering final video to {final_output_path}")
    try:
        final_video.write_videofile(
            final_output_path,
            fps=Config.VIDEO_FPS,
            codec="libx264",
            audio_codec="aac",
            preset="fast",
            threads=4,
            logger="bar"
        )
    finally:
        audio_clip.close()
        final_video.close()
        for vc in processed_clips:
            vc.close()

    return final_output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", required=True)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "output", args.run_id)
    
    script_path = os.path.join(output_dir, "script.json")
    audio_path = os.path.join(output_dir, "voiceover.wav")
    if not os.path.exists(audio_path):
        audio_path = os.path.join(output_dir, "voiceover.mp3")

    with open(script_path, "r", encoding="utf-8") as f:
        script_data = json.load(f)

    cache_dir = os.path.join(base_dir, "cache", "pexels")
    clip_paths = [os.path.join(cache_dir, f) for f in os.listdir(cache_dir) if f.endswith(".mp4")]

    try:
        final_file = assemble_video(audio_path, clip_paths, script_data, args.run_id)
        print(f"\nSuccess! Video rendered at: {final_file}")
    except Exception as e:
        logger.error(f"Standalone execution failed: {e}")