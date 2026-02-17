"""
Scene Composer — Stitches individual scenes into a complete video.

Takes scene-by-scene content (images, video clips, voiceover, text overlays,
music) and composes them into a final video with transitions, audio sync,
and platform-correct aspect ratios.
"""

import os
import tempfile
import time
import subprocess
import shutil
from typing import Dict, Any, List, Optional
from moviepy.editor import (
    VideoFileClip, ImageClip, AudioFileClip,
    CompositeVideoClip, concatenate_videoclips,
    TextClip, ColorClip, CompositeAudioClip,
)
from moviepy.video.fx import all as vfx
import numpy as np


# ── Aspect ratio configs ──────────────────────────────────────────────

ASPECT_RATIOS = {
    "9:16": (1080, 1920),   # TikTok, Reels, Shorts
    "16:9": (1920, 1080),   # YouTube, LinkedIn
    "1:1": (1080, 1080),    # Instagram feed
    "4:5": (1080, 1350),    # Instagram portrait
}


class SceneComposer:
    """Composes scenes into a final video with transitions and audio sync."""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def compose(
        self,
        scenes: List[Dict[str, Any]],
        voiceover_path: Optional[str] = None,
        music_path: Optional[str] = None,
        aspect_ratio: str = "9:16",
        output_filename: Optional[str] = None,
        music_volume: float = 0.15,
        fps: int = 30,
    ) -> Dict[str, Any]:
        """
        Compose a final video from individual scenes.

        Args:
            scenes: List of scene dicts, each with:
                - image_path or video_path: Visual content for the scene
                - duration: Scene duration in seconds
                - text_overlay (optional): Text to display
                - text_position (optional): top/center/bottom
                - transition (optional): cut/crossfade/wipe/zoom
            voiceover_path: Path to the voiceover audio file.
            music_path: Path to background music file.
            aspect_ratio: Target aspect ratio string.
            output_filename: Custom output filename.
            music_volume: Volume level for background music (0.0 - 1.0).
            fps: Output frames per second.

        Returns:
            Dict with success, output_path, duration, etc.
        """
        if not scenes:
            return {"success": False, "error": "No scenes provided"}

        target_size = ASPECT_RATIOS.get(aspect_ratio, ASPECT_RATIOS["9:16"])

        if not output_filename:
            output_filename = f"composed_{int(time.time())}.mp4"
        output_path = os.path.join(self.output_dir, output_filename)

        try:
            # Build clips for each scene
            scene_clips = []
            for i, scene in enumerate(scenes):
                clip = self._build_scene_clip(scene, target_size, i, len(scenes))
                if clip:
                    scene_clips.append(clip)

            if not scene_clips:
                return {"success": False, "error": "No valid scene clips could be created"}

            # Concatenate all scene clips
            final = concatenate_videoclips(scene_clips, method="compose")

            # Add audio tracks
            final = self._add_audio(final, voiceover_path, music_path, music_volume)

            # Write output
            final.write_videofile(
                output_path,
                fps=fps,
                codec="libx264",
                audio_codec="aac",
                bitrate="5000k",
                preset="medium",
                threads=4,
            )

            # Clean up
            final.close()
            for clip in scene_clips:
                clip.close()

            total_duration = sum(s.get("duration", 3) for s in scenes)
            print(f"[SceneComposer] Output: {output_path} ({total_duration:.1f}s)")

            return {
                "success": True,
                "output_path": output_path,
                "filename": output_filename,
                "duration": total_duration,
                "scene_count": len(scene_clips),
                "resolution": f"{target_size[0]}x{target_size[1]}",
            }

        except Exception as e:
            print(f"[SceneComposer] Error: {e}")
            import traceback
            traceback.print_exc()
            return {"success": False, "error": str(e)}

    def _build_scene_clip(
        self, scene: Dict[str, Any], target_size: tuple, index: int, total: int
    ) -> Optional[CompositeVideoClip]:
        """Build a single scene clip with effects and overlays."""
        duration = scene.get("duration", 3)

        # Create base clip from image or video
        if scene.get("video_path") and os.path.exists(scene["video_path"]):
            base = VideoFileClip(scene["video_path"])
            if base.duration > duration:
                base = base.subclip(0, duration)
            elif base.duration < duration:
                base = base.loop(duration=duration)
        elif scene.get("image_path") and os.path.exists(scene["image_path"]):
            base = ImageClip(scene["image_path"]).set_duration(duration)
        else:
            # Solid color fallback
            base = ColorClip(size=target_size, color=(20, 20, 30)).set_duration(duration)

        # Resize/crop to target aspect ratio
        base = self._fit_to_aspect(base, target_size)

        # Apply Ken Burns effect to still images
        if scene.get("image_path") and not scene.get("video_path"):
            base = self._apply_ken_burns(base, index)

        layers = [base]

        # Add text overlay
        text = scene.get("text_overlay", "")
        if text:
            txt_clip = self._create_text_overlay(
                text, duration, target_size,
                position=scene.get("text_position", "bottom"),
            )
            if txt_clip:
                layers.append(txt_clip)

        # Compose layers
        composed = CompositeVideoClip(layers, size=target_size).set_duration(duration)

        # Apply transitions
        transition = scene.get("transition", "crossfade")
        if transition == "crossfade" and duration > 1:
            composed = composed.fadein(0.5).fadeout(0.3)
        elif transition == "zoom":
            composed = composed.fadein(0.3)

        return composed

    def _fit_to_aspect(self, clip, target_size: tuple):
        """Resize and crop clip to exactly fit target aspect ratio."""
        tw, th = target_size
        target_aspect = tw / th

        cw, ch = clip.size
        clip_aspect = cw / ch

        if abs(clip_aspect - target_aspect) < 0.01:
            # Already correct aspect ratio, just resize
            return clip.resize(target_size)

        if clip_aspect > target_aspect:
            # Clip is wider — resize by height, crop width
            scale = th / ch
            new_w = int(cw * scale)
            clip = clip.resize(height=th)
            x_center = new_w // 2
            x1 = max(0, x_center - tw // 2)
            clip = clip.crop(x1=x1, x2=x1 + tw, y1=0, y2=th)
        else:
            # Clip is taller — resize by width, crop height
            scale = tw / cw
            new_h = int(ch * scale)
            clip = clip.resize(width=tw)
            y_center = new_h // 2
            y1 = max(0, y_center - th // 2)
            clip = clip.crop(x1=0, x2=tw, y1=y1, y2=y1 + th)

        return clip

    def _apply_ken_burns(self, clip, scene_index: int):
        """Apply Ken Burns (pan + zoom) effect to a still image clip."""
        duration = clip.duration
        # Alternate between zoom-in and zoom-out per scene
        if scene_index % 2 == 0:
            # Slow zoom in
            clip = clip.resize(lambda t: 1 + 0.04 * (t / duration))
        else:
            # Slow zoom out
            clip = clip.resize(lambda t: 1.04 - 0.04 * (t / duration))
        return clip

    def _create_text_overlay(
        self, text: str, duration: float, target_size: tuple,
        position: str = "bottom"
    ) -> Optional[TextClip]:
        """Create a styled text overlay clip."""
        if not text.strip():
            return None

        tw, th = target_size
        fontsize = max(28, min(60, tw // 18))

        try:
            txt = TextClip(
                text,
                fontsize=fontsize,
                color="white",
                font="Arial-Bold",
                stroke_color="black",
                stroke_width=2,
                method="caption",
                size=(int(tw * 0.85), None),
                align="center",
            )
        except Exception:
            # Fallback without specific font
            try:
                txt = TextClip(
                    text,
                    fontsize=fontsize,
                    color="white",
                    stroke_color="black",
                    stroke_width=2,
                    method="caption",
                    size=(int(tw * 0.85), None),
                    align="center",
                )
            except Exception as e:
                print(f"[SceneComposer] Text overlay failed: {e}")
                return None

        # Position
        pos_map = {
            "top": ("center", 0.08),
            "center": ("center", "center"),
            "bottom": ("center", 0.82),
        }
        pos = pos_map.get(position, pos_map["bottom"])
        txt = txt.set_position(pos, relative=True).set_duration(duration)

        # Fade text in/out
        txt = txt.fadein(0.3).fadeout(0.3)

        return txt

    def _add_audio(
        self, video_clip, voiceover_path: Optional[str],
        music_path: Optional[str], music_volume: float
    ):
        """Add voiceover and background music to the video."""
        audio_tracks = []

        if voiceover_path and os.path.exists(voiceover_path):
            try:
                vo = AudioFileClip(voiceover_path)
                # Trim or pad to match video duration
                if vo.duration > video_clip.duration:
                    vo = vo.subclip(0, video_clip.duration)
                audio_tracks.append(vo)
            except Exception as e:
                print(f"[SceneComposer] Voiceover load error: {e}")

        if music_path and os.path.exists(music_path):
            try:
                music = AudioFileClip(music_path)
                # Loop music to match video duration
                if music.duration < video_clip.duration:
                    music = music.audio_loop(duration=video_clip.duration)
                else:
                    music = music.subclip(0, video_clip.duration)
                # Lower music volume
                music = music.volumex(music_volume)

                # Auto-duck music during voiceover (simple approach)
                if audio_tracks:
                    # Further reduce music when voice is present
                    music = music.volumex(0.6)

                audio_tracks.append(music)
            except Exception as e:
                print(f"[SceneComposer] Music load error: {e}")

        if audio_tracks:
            if len(audio_tracks) == 1:
                video_clip = video_clip.set_audio(audio_tracks[0])
            else:
                combined = CompositeAudioClip(audio_tracks)
                video_clip = video_clip.set_audio(combined)

        return video_clip

    @staticmethod
    def get_available_aspect_ratios() -> Dict[str, str]:
        return {
            "9:16": "Vertical (TikTok, Reels, Shorts)",
            "16:9": "Landscape (YouTube, LinkedIn)",
            "1:1": "Square (Instagram Feed)",
            "4:5": "Portrait (Instagram Portrait)",
        }
