"""
Unified TTS Service — Zero-cost-first voice generation.

Priority order:
1. Edge TTS (free, neural voices, no API key, no GPU)
2. Kokoro TTS (free, open-source, runs on CPU, Apache 2.0)
3. ElevenLabs (paid, best quality, voice cloning)
4. OpenAI TTS (paid, good quality, simple)
5. gTTS fallback (free, robotic but reliable)
"""

import os
import asyncio
import tempfile
import time
import shutil
import requests
from typing import Optional, Dict, Any


class TTSService:
    """Unified text-to-speech service with free-first provider chain."""

    # Edge TTS voice presets by use case
    VOICE_PRESETS = {
        # Professional narration
        "narrator_male": "en-US-GuyNeural",
        "narrator_female": "en-US-AriaNeural",
        # Warm / conversational (ads, testimonials)
        "warm_male": "en-US-DavisNeural",
        "warm_female": "en-US-JennyNeural",
        # Energetic (commercials, promos)
        "energetic_male": "en-US-TonyNeural",
        "energetic_female": "en-US-SaraNeural",
        # Authoritative (explainers, corporate)
        "authority_male": "en-US-BrandonNeural",
        "authority_female": "en-US-MichelleNeural",
        # British accents
        "british_male": "en-GB-RyanNeural",
        "british_female": "en-GB-SoniaNeural",
    }

    # Map content styles to voice presets
    STYLE_VOICE_MAP = {
        "commercial": "energetic_female",
        "ad": "energetic_female",
        "testimonial": "warm_male",
        "explainer": "authority_female",
        "cinematic": "narrator_male",
        "corporate": "authority_male",
        "casual": "warm_female",
        "professional": "narrator_female",
    }

    def __init__(self):
        self.eleven_labs_key = os.getenv("ELEVEN_LABS_API_KEY", "")
        self.openai_key = os.getenv("OPENAI_API_KEY", "")

    def generate_speech(
        self,
        text: str,
        output_path: Optional[str] = None,
        style: str = "professional",
        voice_preset: Optional[str] = None,
        provider: Optional[str] = None,
        voice_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate speech from text using the best available provider.

        Args:
            text: Text to convert to speech.
            output_path: Where to save the audio file.
            style: Content style (commercial, explainer, etc.) for voice selection.
            voice_preset: Specific voice preset name to use.
            provider: Force a specific provider (edge, kokoro, elevenlabs, openai, gtts).
            voice_file: Path to a voice sample for cloning (ElevenLabs/Fish only).

        Returns:
            Dict with success, audio_path, provider_used, and duration_estimate.
        """
        if not output_path:
            os.makedirs("temp", exist_ok=True)
            output_path = f"temp/tts_{int(time.time())}.mp3"

        # If voice cloning is requested, route to ElevenLabs
        if voice_file and os.path.exists(voice_file):
            result = self._generate_elevenlabs(text, output_path, voice_file=voice_file)
            if result["success"]:
                return result

        # Provider chain: try each in order
        providers = self._get_provider_chain(provider)

        for p in providers:
            try:
                if p == "edge":
                    result = self._generate_edge_tts(text, output_path, style, voice_preset)
                elif p == "kokoro":
                    result = self._generate_kokoro(text, output_path)
                elif p == "elevenlabs":
                    result = self._generate_elevenlabs(text, output_path)
                elif p == "openai":
                    result = self._generate_openai_tts(text, output_path)
                elif p == "gtts":
                    result = self._generate_gtts(text, output_path)
                else:
                    continue

                if result["success"]:
                    result["provider_used"] = p
                    return result
            except Exception as e:
                print(f"TTS provider '{p}' failed: {e}")
                continue

        return {"success": False, "error": "All TTS providers failed", "audio_path": None}

    def _get_provider_chain(self, forced_provider: Optional[str] = None) -> list:
        """Get ordered list of providers to try."""
        if forced_provider:
            return [forced_provider]
        chain = ["edge"]  # Always try Edge first (free, reliable)
        chain.append("kokoro")
        if self.eleven_labs_key:
            chain.append("elevenlabs")
        if self.openai_key:
            chain.append("openai")
        chain.append("gtts")
        return chain

    def _get_voice_for_style(self, style: str, voice_preset: Optional[str] = None) -> str:
        """Select the best Edge TTS voice for the content style."""
        if voice_preset and voice_preset in self.VOICE_PRESETS:
            return self.VOICE_PRESETS[voice_preset]
        preset_key = self.STYLE_VOICE_MAP.get(style, "narrator_female")
        return self.VOICE_PRESETS.get(preset_key, "en-US-AriaNeural")

    # ── Edge TTS (FREE, primary) ──────────────────────────────────────

    def _generate_edge_tts(
        self, text: str, output_path: str, style: str = "professional",
        voice_preset: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate speech using Microsoft Edge TTS (free, no API key)."""
        try:
            import edge_tts
        except ImportError:
            return {"success": False, "error": "edge-tts not installed. Run: pip install edge-tts"}

        voice = self._get_voice_for_style(style, voice_preset)
        print(f"[Edge TTS] Generating with voice: {voice}")

        async def _generate():
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(output_path)

        asyncio.run(_generate())

        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            duration = self._estimate_duration(text)
            print(f"[Edge TTS] Generated {output_path} (~{duration:.1f}s)")
            return {
                "success": True,
                "audio_path": output_path,
                "provider_used": "edge",
                "voice": voice,
                "duration_estimate": duration,
            }
        return {"success": False, "error": "Edge TTS produced empty output"}

    # ── Kokoro TTS (FREE, open-source, CPU) ───────────────────────────

    def _generate_kokoro(self, text: str, output_path: str) -> Dict[str, Any]:
        """Generate speech using Kokoro TTS (82M params, runs on CPU)."""
        try:
            from kokoro import KPipeline
        except ImportError:
            return {"success": False, "error": "kokoro not installed. Run: pip install kokoro"}

        try:
            pipeline = KPipeline(lang_code="a")  # American English
            generator = pipeline(text, voice="af_heart", speed=1.0)

            # Kokoro returns audio chunks — concatenate them
            import soundfile as sf
            import numpy as np

            all_audio = []
            sample_rate = 24000
            for _, _, audio_chunk in generator:
                all_audio.append(audio_chunk)

            if not all_audio:
                return {"success": False, "error": "Kokoro produced no audio"}

            full_audio = np.concatenate(all_audio)

            # Save as wav first, then convert if needed
            wav_path = output_path.replace(".mp3", ".wav")
            sf.write(wav_path, full_audio, sample_rate)

            # Convert to mp3 if FFmpeg available
            if output_path.endswith(".mp3"):
                try:
                    import subprocess
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", wav_path, "-b:a", "192k", output_path],
                        capture_output=True, timeout=30
                    )
                    os.remove(wav_path)
                except Exception:
                    # Keep wav if conversion fails
                    output_path = wav_path

            duration = len(full_audio) / sample_rate
            print(f"[Kokoro] Generated {output_path} ({duration:.1f}s)")
            return {
                "success": True,
                "audio_path": output_path,
                "provider_used": "kokoro",
                "duration_estimate": duration,
            }
        except Exception as e:
            return {"success": False, "error": f"Kokoro failed: {e}"}

    # ── ElevenLabs (PAID, best quality) ───────────────────────────────

    def _generate_elevenlabs(
        self, text: str, output_path: str, voice_file: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate speech using ElevenLabs API (v3 model)."""
        if not self.eleven_labs_key:
            return {"success": False, "error": "ELEVEN_LABS_API_KEY not set"}

        headers = {"xi-api-key": self.eleven_labs_key}
        voice_id = "EXAVITQu4vr4xnSDxMaL"  # Default: Bella

        # Voice cloning from file
        if voice_file and os.path.exists(voice_file):
            voice_id = self._get_or_create_elevenlabs_voice(voice_file, headers) or voice_id

        # Generate speech with latest model
        headers["Content-Type"] = "application/json"
        data = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "style": 0.4,
                "use_speaker_boost": True,
            },
        }

        try:
            response = requests.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers=headers, json=data, timeout=60
            )
            if response.status_code == 200:
                with open(output_path, "wb") as f:
                    f.write(response.content)
                print(f"[ElevenLabs] Generated {output_path}")
                return {
                    "success": True,
                    "audio_path": output_path,
                    "provider_used": "elevenlabs",
                    "duration_estimate": self._estimate_duration(text),
                }
            else:
                return {"success": False, "error": f"ElevenLabs API error: {response.status_code} {response.text[:200]}"}
        except Exception as e:
            return {"success": False, "error": f"ElevenLabs request failed: {e}"}

    def _get_or_create_elevenlabs_voice(self, voice_file: str, headers: dict) -> Optional[str]:
        """Get existing or create new ElevenLabs voice from file."""
        try:
            voice_name = os.path.basename(voice_file).split(".")[0]
            response = requests.get("https://api.elevenlabs.io/v1/voices", headers=headers, timeout=15)
            if response.status_code == 200:
                for v in response.json().get("voices", []):
                    if v["name"] == voice_name:
                        return v["voice_id"]

            # Create new voice
            with open(voice_file, "rb") as f:
                files = {"files": (os.path.basename(voice_file), f, "audio/mpeg")}
                data = {"name": voice_name, "description": "Cloned voice"}
                resp = requests.post(
                    "https://api.elevenlabs.io/v1/voices/add",
                    headers={"xi-api-key": self.eleven_labs_key},
                    files=files, data=data, timeout=30
                )
                if resp.status_code == 200:
                    return resp.json().get("voice_id")
        except Exception as e:
            print(f"[ElevenLabs] Voice clone error: {e}")
        return None

    # ── OpenAI TTS (PAID, simple) ─────────────────────────────────────

    def _generate_openai_tts(self, text: str, output_path: str) -> Dict[str, Any]:
        """Generate speech using OpenAI TTS API."""
        if not self.openai_key:
            return {"success": False, "error": "OPENAI_API_KEY not set"}

        try:
            import openai
            client = openai.OpenAI(api_key=self.openai_key)
            response = client.audio.speech.create(
                model="tts-1-hd",
                voice="nova",
                input=text[:4096],
            )
            response.stream_to_file(output_path)
            print(f"[OpenAI TTS] Generated {output_path}")
            return {
                "success": True,
                "audio_path": output_path,
                "provider_used": "openai",
                "duration_estimate": self._estimate_duration(text),
            }
        except Exception as e:
            return {"success": False, "error": f"OpenAI TTS failed: {e}"}

    # ── gTTS fallback (FREE, robotic) ─────────────────────────────────

    def _generate_gtts(self, text: str, output_path: str) -> Dict[str, Any]:
        """Generate speech using Google Text-to-Speech (free fallback)."""
        try:
            from gtts import gTTS
            tts = gTTS(text=text, lang="en", slow=False)
            tts.save(output_path)
            print(f"[gTTS] Generated {output_path}")
            return {
                "success": True,
                "audio_path": output_path,
                "provider_used": "gtts",
                "duration_estimate": self._estimate_duration(text),
            }
        except Exception as e:
            return {"success": False, "error": f"gTTS failed: {e}"}

    # ── Utilities ─────────────────────────────────────────────────────

    @staticmethod
    def _estimate_duration(text: str) -> float:
        """Estimate audio duration from text (approx 150 words/min)."""
        words = len(text.split())
        return max(2.0, words / 2.5)

    @staticmethod
    def list_edge_voices() -> list:
        """List all available Edge TTS voices."""
        try:
            import edge_tts
            voices = asyncio.run(edge_tts.list_voices())
            return [
                {"name": v["ShortName"], "gender": v["Gender"], "locale": v["Locale"]}
                for v in voices
            ]
        except Exception:
            return []
