"""
Provider Manager — Multi-provider video & image generation with free-first routing.

Abstracts away the API differences between providers and handles:
- Automatic provider selection based on cost/availability
- Fallback chains (free → paid)
- Clip stitching for longer videos from short-clip APIs
- Image generation for scene frames
"""

import os
import time
import json
import uuid
import shutil
import tempfile
import requests
import subprocess
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv

load_dotenv()


class ProviderManager:
    """Routes video/image generation to the best available provider."""

    def __init__(self):
        # API keys (all optional — system works without any)
        self.openai_key = os.getenv("OPENAI_API_KEY", "")
        self.runway_key = os.getenv("RUNWAYML_API_KEY", "")
        self.stability_key = os.getenv("STABILITY_API_KEY", "")
        self.pexels_key = os.getenv("PEXELS_API_KEY", "")
        self.kling_key = os.getenv("KLING_API_KEY", "")
        self.replicate_key = os.getenv("REPLICATE_API_TOKEN", "")
        self.fal_key = os.getenv("FAL_KEY", "")

        os.makedirs("temp", exist_ok=True)
        os.makedirs("output", exist_ok=True)

    # ── VIDEO GENERATION ──────────────────────────────────────────────

    def generate_video(
        self,
        prompt: str,
        duration: int = 5,
        style: str = "realistic",
        provider: Optional[str] = None,
        image_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate a video clip using the best available provider.

        Provider priority (free first):
        1. Local/Colab (Wan 2.1 — if available via local endpoint)
        2. Replicate free credits
        3. fal.ai free credits
        4. Pexels stock footage (free, API key needed)
        5. Kling API (paid)
        6. Runway API (paid)
        7. Stability AI (paid)
        8. Fallback: generate image + Ken Burns effect
        """
        providers = self._get_video_provider_chain(provider)

        for p in providers:
            try:
                print(f"[ProviderManager] Trying video provider: {p}")
                if p == "local_wan":
                    result = self._generate_local_wan(prompt, duration, image_path)
                elif p == "replicate":
                    result = self._generate_replicate_video(prompt, duration, image_path)
                elif p == "fal":
                    result = self._generate_fal_video(prompt, duration, image_path)
                elif p == "pexels":
                    result = self._fetch_pexels_video(prompt, duration)
                elif p == "kling":
                    result = self._generate_kling_video(prompt, duration, image_path)
                elif p == "runway":
                    result = self._generate_runway_video(prompt, duration, image_path)
                elif p == "stability":
                    result = self._generate_stability_video(prompt, image_path)
                elif p == "image_fallback":
                    result = self._generate_image_as_video(prompt, duration)
                else:
                    continue

                if result.get("success"):
                    result["provider_used"] = p
                    return result
                else:
                    print(f"[ProviderManager] Provider '{p}' failed: {result.get('error', 'unknown')}")
            except Exception as e:
                print(f"[ProviderManager] Provider '{p}' exception: {e}")
                continue

        return {"success": False, "error": "All video providers failed"}

    def _get_video_provider_chain(self, forced: Optional[str] = None) -> List[str]:
        if forced:
            return [forced, "image_fallback"]

        chain = []
        # Free providers first
        chain.append("local_wan")  # Local Wan 2.1 (if running)
        if self.replicate_key:
            chain.append("replicate")
        if self.fal_key:
            chain.append("fal")
        if self.pexels_key:
            chain.append("pexels")
        # Paid providers
        if self.kling_key:
            chain.append("kling")
        if self.runway_key:
            chain.append("runway")
        if self.stability_key:
            chain.append("stability")
        # Ultimate fallback
        chain.append("image_fallback")
        return chain

    # ── IMAGE GENERATION ──────────────────────────────────────────────

    def generate_image(
        self,
        prompt: str,
        output_path: Optional[str] = None,
        size: str = "1024x1024",
        provider: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate an image using the best available provider.

        Priority: Local FLUX → Replicate FLUX → DALL-E 3 → Pexels stock
        """
        if not output_path:
            output_path = f"temp/img_{uuid.uuid4().hex[:8]}.png"

        providers = self._get_image_provider_chain(provider)

        for p in providers:
            try:
                if p == "local_flux":
                    result = self._generate_local_flux(prompt, output_path)
                elif p == "replicate_flux":
                    result = self._generate_replicate_image(prompt, output_path)
                elif p == "dalle":
                    result = self._generate_dalle(prompt, output_path, size)
                elif p == "pexels_image":
                    result = self._fetch_pexels_image(prompt, output_path)
                else:
                    continue

                if result.get("success"):
                    result["provider_used"] = p
                    return result
            except Exception as e:
                print(f"[ProviderManager] Image provider '{p}' failed: {e}")
                continue

        return {"success": False, "error": "All image providers failed"}

    def _get_image_provider_chain(self, forced: Optional[str] = None) -> List[str]:
        if forced:
            return [forced]
        chain = ["local_flux"]  # Try local FLUX first
        if self.replicate_key:
            chain.append("replicate_flux")
        if self.openai_key:
            chain.append("dalle")
        if self.pexels_key:
            chain.append("pexels_image")
        return chain

    # ── MULTI-SCENE VIDEO ─────────────────────────────────────────────

    def generate_scenes(
        self, scenes: List[Dict[str, Any]], style: str = "realistic"
    ) -> List[Dict[str, Any]]:
        """
        Generate visual content for each scene in a script.
        Returns scenes enriched with image_path or video_path.
        """
        results = []
        for i, scene in enumerate(scenes):
            print(f"[ProviderManager] Generating scene {i+1}/{len(scenes)}: {scene.get('name', '')}")
            visual_desc = scene.get("visual_description", scene.get("description", ""))

            # Try video first for short scenes, fall back to image
            duration = scene.get("duration", 3)
            result = self.generate_video(visual_desc, duration=min(duration, 10), style=style)

            if result.get("success") and result.get("video_path"):
                scene["video_path"] = result["video_path"]
                scene["visual_provider"] = result.get("provider_used", "unknown")
            else:
                # Fall back to image
                img_result = self.generate_image(visual_desc)
                if img_result.get("success"):
                    scene["image_path"] = img_result["image_path"]
                    scene["visual_provider"] = img_result.get("provider_used", "unknown")
                else:
                    print(f"[ProviderManager] Scene {i+1} visual generation failed entirely")

            results.append(scene)

        return results

    # ── LOCAL PROVIDERS (FREE) ────────────────────────────────────────

    def _generate_local_wan(
        self, prompt: str, duration: int, image_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Call local Wan 2.1 inference server (if running on Colab/local GPU)."""
        local_url = os.getenv("WAN_LOCAL_URL", "http://localhost:7860")
        try:
            payload = {"prompt": prompt, "duration": min(duration, 5)}
            if image_path:
                payload["image_path"] = image_path

            response = requests.post(
                f"{local_url}/api/generate",
                json=payload, timeout=300
            )
            if response.status_code == 200:
                data = response.json()
                if data.get("video_url"):
                    video_path = f"temp/wan_{uuid.uuid4().hex[:8]}.mp4"
                    vid_resp = requests.get(data["video_url"], timeout=120)
                    with open(video_path, "wb") as f:
                        f.write(vid_resp.content)
                    return {"success": True, "video_path": video_path}
            return {"success": False, "error": "Local Wan server not responding correctly"}
        except requests.exceptions.ConnectionError:
            return {"success": False, "error": "Local Wan server not running"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _generate_local_flux(self, prompt: str, output_path: str) -> Dict[str, Any]:
        """Call local FLUX inference server (if running)."""
        local_url = os.getenv("FLUX_LOCAL_URL", "http://localhost:7861")
        try:
            response = requests.post(
                f"{local_url}/api/generate",
                json={"prompt": prompt}, timeout=120
            )
            if response.status_code == 200:
                data = response.json()
                if data.get("image_url"):
                    img_resp = requests.get(data["image_url"], timeout=60)
                    with open(output_path, "wb") as f:
                        f.write(img_resp.content)
                    return {"success": True, "image_path": output_path}
            return {"success": False, "error": "Local FLUX server not responding"}
        except requests.exceptions.ConnectionError:
            return {"success": False, "error": "Local FLUX server not running"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── REPLICATE (FREE CREDITS) ──────────────────────────────────────

    def _generate_replicate_video(
        self, prompt: str, duration: int, image_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate video using Replicate API (Wan 2.1 or similar)."""
        if not self.replicate_key:
            return {"success": False, "error": "REPLICATE_API_TOKEN not set"}

        try:
            headers = {"Authorization": f"Bearer {self.replicate_key}", "Content-Type": "application/json"}
            # Use Wan 2.1 on Replicate
            payload = {
                "version": "wan-ai/wan2.1-t2v-14b",
                "input": {
                    "prompt": prompt,
                    "num_frames": min(duration * 24, 81),  # ~3.4s at 24fps
                }
            }

            response = requests.post(
                "https://api.replicate.com/v1/predictions",
                headers=headers, json=payload, timeout=30
            )

            if response.status_code in (200, 201):
                prediction = response.json()
                pred_id = prediction["id"]

                # Poll for completion
                for _ in range(120):  # 10 min max
                    time.sleep(5)
                    status_resp = requests.get(
                        f"https://api.replicate.com/v1/predictions/{pred_id}",
                        headers=headers, timeout=15
                    )
                    status = status_resp.json()
                    if status["status"] == "succeeded":
                        video_url = status["output"]
                        if isinstance(video_url, list):
                            video_url = video_url[0]
                        video_path = f"temp/replicate_{uuid.uuid4().hex[:8]}.mp4"
                        vid_resp = requests.get(video_url, timeout=120)
                        with open(video_path, "wb") as f:
                            f.write(vid_resp.content)
                        return {"success": True, "video_path": video_path}
                    elif status["status"] == "failed":
                        return {"success": False, "error": status.get("error", "Replicate prediction failed")}

                return {"success": False, "error": "Replicate prediction timed out"}
            return {"success": False, "error": f"Replicate API error: {response.status_code}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _generate_replicate_image(self, prompt: str, output_path: str) -> Dict[str, Any]:
        """Generate image using FLUX on Replicate."""
        if not self.replicate_key:
            return {"success": False, "error": "REPLICATE_API_TOKEN not set"}

        try:
            headers = {"Authorization": f"Bearer {self.replicate_key}", "Content-Type": "application/json"}
            payload = {
                "version": "black-forest-labs/flux-schnell",
                "input": {"prompt": prompt, "num_outputs": 1}
            }

            response = requests.post(
                "https://api.replicate.com/v1/predictions",
                headers=headers, json=payload, timeout=30
            )

            if response.status_code in (200, 201):
                pred_id = response.json()["id"]
                for _ in range(60):
                    time.sleep(3)
                    status = requests.get(
                        f"https://api.replicate.com/v1/predictions/{pred_id}",
                        headers=headers, timeout=15
                    ).json()
                    if status["status"] == "succeeded":
                        img_url = status["output"]
                        if isinstance(img_url, list):
                            img_url = img_url[0]
                        img_resp = requests.get(img_url, timeout=60)
                        with open(output_path, "wb") as f:
                            f.write(img_resp.content)
                        return {"success": True, "image_path": output_path}
                    elif status["status"] == "failed":
                        return {"success": False, "error": "FLUX generation failed"}
            return {"success": False, "error": f"Replicate API error: {response.status_code}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── FAL.AI (FREE CREDITS) ─────────────────────────────────────────

    def _generate_fal_video(
        self, prompt: str, duration: int, image_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate video using fal.ai API."""
        if not self.fal_key:
            return {"success": False, "error": "FAL_KEY not set"}

        try:
            headers = {"Authorization": f"Key {self.fal_key}", "Content-Type": "application/json"}
            payload = {
                "prompt": prompt,
                "num_frames": min(duration * 24, 81),
            }

            response = requests.post(
                "https://queue.fal.run/fal-ai/wan-t2v",
                headers=headers, json=payload, timeout=30
            )

            if response.status_code in (200, 201):
                data = response.json()
                request_id = data.get("request_id")
                if request_id:
                    # Poll for completion
                    for _ in range(120):
                        time.sleep(5)
                        status = requests.get(
                            f"https://queue.fal.run/fal-ai/wan-t2v/requests/{request_id}/status",
                            headers=headers, timeout=15
                        ).json()
                        if status.get("status") == "COMPLETED":
                            result = requests.get(
                                f"https://queue.fal.run/fal-ai/wan-t2v/requests/{request_id}",
                                headers=headers, timeout=15
                            ).json()
                            video_url = result.get("video", {}).get("url", "")
                            if video_url:
                                video_path = f"temp/fal_{uuid.uuid4().hex[:8]}.mp4"
                                vid_resp = requests.get(video_url, timeout=120)
                                with open(video_path, "wb") as f:
                                    f.write(vid_resp.content)
                                return {"success": True, "video_path": video_path}
                        elif status.get("status") == "FAILED":
                            return {"success": False, "error": "fal.ai generation failed"}

            return {"success": False, "error": f"fal.ai error: {response.status_code}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── PEXELS (FREE STOCK) ───────────────────────────────────────────

    def _fetch_pexels_video(self, prompt: str, duration: int) -> Dict[str, Any]:
        """Fetch a stock video from Pexels API (free)."""
        if not self.pexels_key:
            return {"success": False, "error": "PEXELS_API_KEY not set"}

        try:
            headers = {"Authorization": self.pexels_key}
            # Search for relevant video
            search_query = " ".join(prompt.split()[:5])  # First 5 words
            response = requests.get(
                f"https://api.pexels.com/videos/search?query={search_query}&per_page=3&size=medium",
                headers=headers, timeout=15
            )

            if response.status_code == 200:
                videos = response.json().get("videos", [])
                if videos:
                    # Pick the first result
                    video = videos[0]
                    video_files = video.get("video_files", [])
                    # Prefer HD quality
                    best = None
                    for vf in video_files:
                        if vf.get("quality") == "hd":
                            best = vf
                            break
                    if not best and video_files:
                        best = video_files[0]

                    if best:
                        video_path = f"temp/pexels_{uuid.uuid4().hex[:8]}.mp4"
                        vid_resp = requests.get(best["link"], timeout=60)
                        with open(video_path, "wb") as f:
                            f.write(vid_resp.content)
                        return {"success": True, "video_path": video_path}

            return {"success": False, "error": "No matching Pexels videos found"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _fetch_pexels_image(self, prompt: str, output_path: str) -> Dict[str, Any]:
        """Fetch a stock image from Pexels."""
        if not self.pexels_key:
            return {"success": False, "error": "PEXELS_API_KEY not set"}

        try:
            headers = {"Authorization": self.pexels_key}
            search_query = " ".join(prompt.split()[:5])
            response = requests.get(
                f"https://api.pexels.com/v1/search?query={search_query}&per_page=1&size=large",
                headers=headers, timeout=15
            )
            if response.status_code == 200:
                photos = response.json().get("photos", [])
                if photos:
                    img_url = photos[0]["src"]["large2x"]
                    img_resp = requests.get(img_url, timeout=30)
                    with open(output_path, "wb") as f:
                        f.write(img_resp.content)
                    return {"success": True, "image_path": output_path}
            return {"success": False, "error": "No Pexels images found"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── KLING (PAID) ──────────────────────────────────────────────────

    def _generate_kling_video(
        self, prompt: str, duration: int, image_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate video using Kling AI API."""
        if not self.kling_key:
            return {"success": False, "error": "KLING_API_KEY not set"}

        try:
            headers = {
                "Authorization": f"Bearer {self.kling_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "prompt": prompt,
                "duration": str(min(duration, 10)),
                "aspect_ratio": "16:9",
            }

            response = requests.post(
                "https://api.klingai.com/v1/videos/text2video",
                headers=headers, json=payload, timeout=30
            )

            if response.status_code in (200, 201):
                task_id = response.json().get("data", {}).get("task_id")
                if task_id:
                    for _ in range(120):
                        time.sleep(5)
                        status = requests.get(
                            f"https://api.klingai.com/v1/videos/text2video/{task_id}",
                            headers=headers, timeout=15
                        ).json()
                        task_status = status.get("data", {}).get("task_status")
                        if task_status == "succeed":
                            videos = status.get("data", {}).get("task_result", {}).get("videos", [])
                            if videos:
                                video_url = videos[0].get("url")
                                video_path = f"temp/kling_{uuid.uuid4().hex[:8]}.mp4"
                                vid_resp = requests.get(video_url, timeout=120)
                                with open(video_path, "wb") as f:
                                    f.write(vid_resp.content)
                                return {"success": True, "video_path": video_path}
                        elif task_status == "failed":
                            return {"success": False, "error": "Kling generation failed"}

            return {"success": False, "error": f"Kling API error: {response.status_code}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── RUNWAY (PAID) ─────────────────────────────────────────────────

    def _generate_runway_video(
        self, prompt: str, duration: int, image_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate video using Runway Gen-4 API."""
        if not self.runway_key:
            return {"success": False, "error": "RUNWAYML_API_KEY not set"}

        try:
            headers = {
                "Authorization": f"Bearer {self.runway_key}",
                "Content-Type": "application/json",
                "X-Runway-Version": "2024-11-06",
            }
            payload = {
                "promptText": prompt,
                "model": "gen4_turbo",
                "duration": min(duration, 10),
                "ratio": "16:9",
            }

            response = requests.post(
                "https://api.dev.runwayml.com/v1/tasks",
                headers=headers, json=payload, timeout=30
            )

            if response.status_code in (200, 201):
                task_id = response.json().get("id")
                if task_id:
                    for _ in range(120):
                        time.sleep(5)
                        status = requests.get(
                            f"https://api.dev.runwayml.com/v1/tasks/{task_id}",
                            headers=headers, timeout=15
                        ).json()
                        if status.get("status") == "SUCCEEDED":
                            video_url = status.get("output", [None])[0]
                            if video_url:
                                video_path = f"temp/runway_{uuid.uuid4().hex[:8]}.mp4"
                                vid_resp = requests.get(video_url, timeout=120)
                                with open(video_path, "wb") as f:
                                    f.write(vid_resp.content)
                                return {"success": True, "video_path": video_path}
                        elif status.get("status") == "FAILED":
                            return {"success": False, "error": "Runway generation failed"}

            return {"success": False, "error": f"Runway API error: {response.status_code}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── STABILITY AI (PAID) ───────────────────────────────────────────

    def _generate_stability_video(
        self, prompt: str, image_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate video using Stability AI (image-to-video)."""
        if not self.stability_key:
            return {"success": False, "error": "STABILITY_API_KEY not set"}

        if not image_path or not os.path.exists(image_path):
            return {"success": False, "error": "Stability SVD requires an input image"}

        try:
            headers = {"Authorization": f"Bearer {self.stability_key}"}
            with open(image_path, "rb") as f:
                files = {"image": f}
                data = {"seed": 0, "cfg_scale": 2.5, "motion_bucket_id": 40}
                response = requests.post(
                    "https://api.stability.ai/v2beta/image-to-video",
                    headers=headers, files=files, data=data, timeout=30
                )

            if response.status_code == 200:
                gen_id = response.json().get("id")
                if gen_id:
                    for _ in range(60):
                        time.sleep(5)
                        result = requests.get(
                            f"https://api.stability.ai/v2beta/image-to-video/result/{gen_id}",
                            headers={**headers, "Accept": "video/*"}, timeout=15
                        )
                        if result.status_code == 200:
                            video_path = f"temp/stability_{uuid.uuid4().hex[:8]}.mp4"
                            with open(video_path, "wb") as f:
                                f.write(result.content)
                            return {"success": True, "video_path": video_path}
                        elif result.status_code != 202:
                            return {"success": False, "error": f"Stability error: {result.status_code}"}

            return {"success": False, "error": f"Stability API error: {response.status_code}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── DALL-E (PAID) ─────────────────────────────────────────────────

    def _generate_dalle(self, prompt: str, output_path: str, size: str = "1024x1024") -> Dict[str, Any]:
        """Generate image using DALL-E 3."""
        if not self.openai_key:
            return {"success": False, "error": "OPENAI_API_KEY not set"}

        try:
            import openai
            client = openai.OpenAI(api_key=self.openai_key)
            response = client.images.generate(
                model="dall-e-3",
                prompt=prompt,
                size=size,
                quality="standard",
                n=1,
            )
            img_url = response.data[0].url
            img_resp = requests.get(img_url, timeout=60)
            with open(output_path, "wb") as f:
                f.write(img_resp.content)
            return {"success": True, "image_path": output_path}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── IMAGE-AS-VIDEO FALLBACK ───────────────────────────────────────

    def _generate_image_as_video(self, prompt: str, duration: int) -> Dict[str, Any]:
        """Last resort: generate an image and apply Ken Burns to make it a video."""
        img_result = self.generate_image(prompt)
        if not img_result.get("success"):
            return {"success": False, "error": "Could not generate even a fallback image"}

        try:
            from moviepy.editor import ImageClip
            img_path = img_result["image_path"]
            clip = ImageClip(img_path).set_duration(duration)
            # Apply slow zoom
            clip = clip.resize(lambda t: 1 + 0.03 * (t / duration))

            video_path = f"temp/fallback_{uuid.uuid4().hex[:8]}.mp4"
            clip.write_videofile(video_path, fps=24, codec="libx264", audio=False)
            clip.close()

            return {"success": True, "video_path": video_path}
        except Exception as e:
            return {"success": False, "error": f"Image-to-video fallback failed: {e}"}
