"""
Music Service — Background music generation and management.

Priority order:
1. Local MusicGen (Meta, open-source, runs on GPU)
2. Local ACE-Step (open-source, fast)
3. Royalty-free bundled tracks (always available)
4. Suno API via third-party (paid)

For MVP: ships with curated royalty-free tracks + optional local generation.
"""

import os
import time
import uuid
import shutil
import random
from typing import Dict, Any, Optional, List


# ── Bundled royalty-free music moods ──────────────────────────────────
# These map to moods that the script engine outputs per scene.
# In production, replace with actual audio files in a music/ directory.

MUSIC_MOODS = {
    "energetic": "Upbeat, driving rhythm. Good for commercials and promos.",
    "calm": "Soft ambient. Good for explainers and testimonials.",
    "dramatic": "Building tension and release. Good for cinematic and storytelling.",
    "upbeat": "Happy, positive energy. Good for brand videos.",
    "suspenseful": "Tension-building. Good for problem/agitate sections.",
    "corporate": "Clean, professional. Good for B2B and LinkedIn.",
    "inspiring": "Motivational, building. Good for transformation stories.",
}


class MusicService:
    """Background music generation and selection service."""

    def __init__(self, music_dir: str = "music"):
        self.music_dir = music_dir
        os.makedirs(music_dir, exist_ok=True)

    def get_music(
        self,
        mood: str = "upbeat",
        duration: float = 30.0,
        provider: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get background music for a video.

        Args:
            mood: Music mood (energetic, calm, dramatic, etc.)
            duration: Target duration in seconds.
            provider: Force specific provider.
            prompt: Text description for AI generation.

        Returns:
            Dict with success, audio_path, provider_used.
        """
        providers = self._get_provider_chain(provider)

        for p in providers:
            try:
                if p == "local_musicgen":
                    result = self._generate_musicgen(mood, duration, prompt)
                elif p == "local_ace_step":
                    result = self._generate_ace_step(mood, duration, prompt)
                elif p == "bundled":
                    result = self._get_bundled_track(mood)
                elif p == "silent":
                    result = self._generate_silent(duration)
                else:
                    continue

                if result.get("success"):
                    result["provider_used"] = p
                    return result
            except Exception as e:
                print(f"[MusicService] Provider '{p}' failed: {e}")
                continue

        return {"success": False, "error": "No music providers available"}

    def _get_provider_chain(self, forced: Optional[str] = None) -> List[str]:
        if forced:
            return [forced]
        return ["local_musicgen", "local_ace_step", "bundled", "silent"]

    def _generate_musicgen(
        self, mood: str, duration: float, prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate music using Meta's MusicGen (local, open-source)."""
        try:
            from transformers import pipeline
            import scipy.io.wavfile

            music_prompt = prompt or f"{mood} background music for a video advertisement"

            synthesiser = pipeline("text-to-audio", model="facebook/musicgen-small")
            music = synthesiser(
                music_prompt,
                forward_params={"max_new_tokens": int(duration * 50)},
            )

            output_path = os.path.join(self.music_dir, f"musicgen_{uuid.uuid4().hex[:8]}.wav")
            scipy.io.wavfile.write(
                output_path,
                rate=music["sampling_rate"],
                data=music["audio"][0].T,
            )

            print(f"[MusicGen] Generated {output_path}")
            return {"success": True, "audio_path": output_path}

        except ImportError:
            return {"success": False, "error": "transformers/torch not installed for MusicGen"}
        except Exception as e:
            return {"success": False, "error": f"MusicGen failed: {e}"}

    def _generate_ace_step(
        self, mood: str, duration: float, prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate music using ACE-Step (local, open-source)."""
        # ACE-Step integration — requires the model to be running locally
        local_url = os.getenv("ACE_STEP_URL", "http://localhost:7862")
        try:
            import requests
            music_prompt = prompt or f"{mood} instrumental background music"

            response = requests.post(
                f"{local_url}/api/generate",
                json={"prompt": music_prompt, "duration": duration},
                timeout=120,
            )

            if response.status_code == 200:
                data = response.json()
                if data.get("audio_url"):
                    output_path = os.path.join(self.music_dir, f"ace_{uuid.uuid4().hex[:8]}.wav")
                    audio_resp = requests.get(data["audio_url"], timeout=60)
                    with open(output_path, "wb") as f:
                        f.write(audio_resp.content)
                    return {"success": True, "audio_path": output_path}

            return {"success": False, "error": "ACE-Step server not responding"}
        except Exception as e:
            return {"success": False, "error": f"ACE-Step failed: {e}"}

    def _get_bundled_track(self, mood: str) -> Dict[str, Any]:
        """Get a pre-bundled royalty-free track matching the mood."""
        # Look for existing tracks in the music directory
        if not os.path.exists(self.music_dir):
            return {"success": False, "error": "No music directory"}

        tracks = [
            f for f in os.listdir(self.music_dir)
            if f.endswith((".mp3", ".wav", ".m4a"))
        ]

        if not tracks:
            return {"success": False, "error": "No bundled music tracks found"}

        # Try to find a track matching the mood
        mood_tracks = [t for t in tracks if mood.lower() in t.lower()]
        if mood_tracks:
            track = random.choice(mood_tracks)
        else:
            track = random.choice(tracks)

        return {
            "success": True,
            "audio_path": os.path.join(self.music_dir, track),
        }

    def _generate_silent(self, duration: float) -> Dict[str, Any]:
        """Generate a silent audio track as ultimate fallback."""
        try:
            from moviepy.editor import AudioClip
            import numpy as np

            output_path = os.path.join(self.music_dir, f"silent_{uuid.uuid4().hex[:8]}.mp3")
            silent = AudioClip(
                lambda t: np.array([0.0, 0.0]),
                duration=duration,
                fps=44100,
            )
            silent.write_audiofile(output_path, fps=44100)
            silent.close()

            return {"success": True, "audio_path": output_path}
        except Exception as e:
            return {"success": False, "error": f"Silent audio generation failed: {e}"}

    @staticmethod
    def get_available_moods() -> Dict[str, str]:
        return MUSIC_MOODS
