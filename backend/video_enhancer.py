"""
Video Enhancer — Real FFmpeg-based video post-processing.

Replaces all placeholder/fake enhancement functions with actual
FFmpeg commands that execute and produce real results.
"""

import os
import subprocess
import shutil
import tempfile
from typing import Dict, Optional


def _ffmpeg_available() -> bool:
    """Check if FFmpeg is installed and accessible."""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True, timeout=5
        )
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


FFMPEG_OK = _ffmpeg_available()


class VideoEnhancer:
    """
    Service for enhancing video quality using FFmpeg.
    All methods actually execute — no more placeholders.
    """

    @staticmethod
    def apply_motion_smoothing(
        input_path: str, output_path: Optional[str] = None, frame_rate: int = 30
    ) -> str:
        """
        Apply motion smoothing using FFmpeg frame interpolation.
        Uses minterpolate filter for smooth motion between frames.
        """
        if not os.path.exists(input_path):
            return input_path

        if not output_path:
            base, ext = os.path.splitext(input_path)
            output_path = f"{base}_smooth{ext}"

        if not FFMPEG_OK:
            print("[VideoEnhancer] FFmpeg not available, skipping motion smoothing")
            shutil.copy(input_path, output_path)
            return output_path

        try:
            cmd = [
                "ffmpeg", "-y",
                "-i", input_path,
                "-filter:v", f"minterpolate=fps={frame_rate}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
                "-c:a", "copy",
                "-preset", "fast",
                output_path,
            ]
            print(f"[VideoEnhancer] Running motion smoothing: fps={frame_rate}")
            result = subprocess.run(cmd, capture_output=True, timeout=300, text=True)

            if result.returncode != 0:
                print(f"[VideoEnhancer] minterpolate failed, trying simpler blend mode")
                # Fallback to simpler blend mode
                cmd_simple = [
                    "ffmpeg", "-y",
                    "-i", input_path,
                    "-filter:v", f"minterpolate=fps={frame_rate}:mi_mode=blend",
                    "-c:a", "copy",
                    output_path,
                ]
                result = subprocess.run(cmd_simple, capture_output=True, timeout=300, text=True)

                if result.returncode != 0:
                    print(f"[VideoEnhancer] Motion smoothing failed entirely: {result.stderr[:200]}")
                    shutil.copy(input_path, output_path)

            return output_path

        except subprocess.TimeoutExpired:
            print("[VideoEnhancer] Motion smoothing timed out")
            shutil.copy(input_path, output_path)
            return output_path
        except Exception as e:
            print(f"[VideoEnhancer] Motion smoothing error: {e}")
            shutil.copy(input_path, output_path)
            return output_path

    @staticmethod
    def apply_video_style(
        input_path: str, style: str, output_path: Optional[str] = None
    ) -> str:
        """
        Apply visual style enhancements using FFmpeg filters.
        Actually executes — not a placeholder.
        """
        if not os.path.exists(input_path):
            return input_path

        if not output_path:
            base, ext = os.path.splitext(input_path)
            output_path = f"{base}_{style}{ext}"

        if not FFMPEG_OK:
            print("[VideoEnhancer] FFmpeg not available, skipping style application")
            shutil.copy(input_path, output_path)
            return output_path

        style_filters = {
            "cinematic": (
                "eq=brightness=0.04:saturation=1.3:gamma=1.1,"
                "unsharp=3:3:1.0,"
                "colorbalance=rs=0.05:gs=-0.02:bs=-0.05"
            ),
            "commercial": (
                "eq=brightness=0.08:saturation=1.4:contrast=1.1,"
                "unsharp=5:5:0.8"
            ),
            "testimonial": (
                "eq=brightness=0.05:contrast=1.05:saturation=1.1,"
                "unsharp=3:3:0.5"
            ),
            "warm": (
                "eq=brightness=0.06:saturation=1.2,"
                "colorbalance=rs=0.1:gs=0.05:bs=-0.1"
            ),
            "cool": (
                "eq=brightness=0.04:saturation=1.1,"
                "colorbalance=rs=-0.08:gs=0.0:bs=0.12"
            ),
            "vibrant": (
                "eq=brightness=0.06:saturation=1.6:contrast=1.15,"
                "unsharp=5:5:1.2"
            ),
            "muted": (
                "eq=brightness=0.02:saturation=0.7:contrast=0.95"
            ),
            "dark": (
                "eq=brightness=-0.05:saturation=1.1:contrast=1.2,"
                "colorbalance=rs=-0.02:gs=-0.02:bs=0.05"
            ),
            "professional": (
                "eq=brightness=0.05:saturation=1.15:contrast=1.05,"
                "unsharp=3:3:0.6"
            ),
        }

        filter_string = style_filters.get(
            style.lower(),
            "eq=brightness=0.03:saturation=1.1:contrast=1.05"
        )

        try:
            cmd = [
                "ffmpeg", "-y",
                "-i", input_path,
                "-vf", filter_string,
                "-c:a", "copy",
                "-preset", "fast",
                output_path,
            ]
            print(f"[VideoEnhancer] Applying style '{style}'")
            result = subprocess.run(cmd, capture_output=True, timeout=120, text=True)

            if result.returncode != 0:
                print(f"[VideoEnhancer] Style application failed: {result.stderr[:200]}")
                shutil.copy(input_path, output_path)

            return output_path

        except Exception as e:
            print(f"[VideoEnhancer] Style error: {e}")
            shutil.copy(input_path, output_path)
            return output_path

    @staticmethod
    def enhance_quality(
        input_path: str, output_path: Optional[str] = None,
        denoise: bool = True, sharpen: bool = True
    ) -> str:
        """
        Enhance overall video quality — denoising and sharpening.
        """
        if not os.path.exists(input_path):
            return input_path

        if not output_path:
            base, ext = os.path.splitext(input_path)
            output_path = f"{base}_enhanced{ext}"

        if not FFMPEG_OK:
            shutil.copy(input_path, output_path)
            return output_path

        filters = []
        if denoise:
            filters.append("hqdn3d=4:3:6:4.5")
        if sharpen:
            filters.append("unsharp=5:5:1.0:5:5:0.5")

        if not filters:
            shutil.copy(input_path, output_path)
            return output_path

        try:
            cmd = [
                "ffmpeg", "-y",
                "-i", input_path,
                "-vf", ",".join(filters),
                "-c:a", "copy",
                "-preset", "fast",
                output_path,
            ]
            print(f"[VideoEnhancer] Enhancing quality (denoise={denoise}, sharpen={sharpen})")
            result = subprocess.run(cmd, capture_output=True, timeout=120, text=True)

            if result.returncode != 0:
                shutil.copy(input_path, output_path)

            return output_path
        except Exception as e:
            print(f"[VideoEnhancer] Quality enhancement error: {e}")
            shutil.copy(input_path, output_path)
            return output_path

    @staticmethod
    def add_fade(
        input_path: str, output_path: Optional[str] = None,
        fade_in: float = 0.5, fade_out: float = 0.5
    ) -> str:
        """Add fade in/out to video."""
        if not os.path.exists(input_path) or not FFMPEG_OK:
            return input_path

        if not output_path:
            base, ext = os.path.splitext(input_path)
            output_path = f"{base}_faded{ext}"

        try:
            # Get video duration
            probe_cmd = [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                input_path,
            ]
            duration_str = subprocess.run(
                probe_cmd, capture_output=True, text=True, timeout=10
            ).stdout.strip()
            duration = float(duration_str) if duration_str else 10.0

            fade_filter = f"fade=t=in:st=0:d={fade_in},fade=t=out:st={duration - fade_out}:d={fade_out}"

            cmd = [
                "ffmpeg", "-y",
                "-i", input_path,
                "-vf", fade_filter,
                "-c:a", "copy",
                output_path,
            ]
            subprocess.run(cmd, capture_output=True, timeout=60)
            return output_path
        except Exception as e:
            print(f"[VideoEnhancer] Fade error: {e}")
            return input_path

    @staticmethod
    def process_video(
        input_path: str,
        output_path: Optional[str] = None,
        apply_smoothing: bool = True,
        style: Optional[str] = None,
        denoise: bool = True,
        sharpen: bool = True,
        frame_rate: int = 30,
    ) -> str:
        """
        Apply all selected enhancements to a video in sequence.
        """
        if not os.path.exists(input_path):
            print(f"[VideoEnhancer] Input not found: {input_path}")
            return input_path

        if not FFMPEG_OK:
            print("[VideoEnhancer] FFmpeg not available, returning original")
            if output_path and input_path != output_path:
                shutil.copy(input_path, output_path)
                return output_path
            return input_path

        print(f"[VideoEnhancer] Processing: {input_path}")
        current = input_path

        with tempfile.TemporaryDirectory() as temp_dir:
            step = 0

            if apply_smoothing:
                step += 1
                temp_out = os.path.join(temp_dir, f"step{step}_smooth.mp4")
                current = VideoEnhancer.apply_motion_smoothing(current, temp_out, frame_rate)

            if denoise or sharpen:
                step += 1
                temp_out = os.path.join(temp_dir, f"step{step}_quality.mp4")
                current = VideoEnhancer.enhance_quality(current, temp_out, denoise, sharpen)

            if style:
                step += 1
                temp_out = os.path.join(temp_dir, f"step{step}_{style}.mp4")
                current = VideoEnhancer.apply_video_style(current, style, temp_out)

            # Copy final result to output
            if output_path:
                shutil.copy(current, output_path)
                current = output_path

        print(f"[VideoEnhancer] Done: {current}")
        return current
