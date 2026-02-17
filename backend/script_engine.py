"""
Script Engine — Ad-framework-driven script generation.

Generates structured, scene-by-scene scripts using proven advertising
frameworks (AIDA, PAS, Hook-Story-Offer, Before-After-Bridge) with
platform-aware constraints and timing.
"""

import os
import json
import openai
from typing import Dict, Any, Optional, List


# ── Platform Specs ────────────────────────────────────────────────────

PLATFORM_SPECS = {
    "tiktok": {
        "aspect_ratio": "9:16",
        "resolution": (1080, 1920),
        "max_duration": 60,
        "hook_window": 3,
        "caption_style": "animated_word",
        "description": "TikTok / Instagram Reels — vertical, fast-paced, hook in first 3 seconds",
    },
    "youtube_shorts": {
        "aspect_ratio": "9:16",
        "resolution": (1080, 1920),
        "max_duration": 60,
        "hook_window": 5,
        "caption_style": "animated_word",
        "description": "YouTube Shorts — vertical, slightly longer hook window",
    },
    "youtube": {
        "aspect_ratio": "16:9",
        "resolution": (1920, 1080),
        "max_duration": 120,
        "hook_window": 8,
        "caption_style": "subtitle",
        "description": "YouTube — landscape, longer format, more detail",
    },
    "instagram_feed": {
        "aspect_ratio": "1:1",
        "resolution": (1080, 1080),
        "max_duration": 60,
        "hook_window": 3,
        "caption_style": "bold_center",
        "description": "Instagram Feed — square format, visual-first",
    },
    "linkedin": {
        "aspect_ratio": "16:9",
        "resolution": (1920, 1080),
        "max_duration": 90,
        "hook_window": 5,
        "caption_style": "subtitle",
        "description": "LinkedIn — professional, authority-building",
    },
}

# ── Ad Frameworks ─────────────────────────────────────────────────────

AD_FRAMEWORKS = {
    "aida": {
        "name": "AIDA",
        "description": "Attention → Interest → Desire → Action",
        "scenes": [
            {"name": "attention", "purpose": "Pattern interrupt / hook that stops the scroll", "duration_pct": 0.15},
            {"name": "interest", "purpose": "Present the problem or curiosity gap", "duration_pct": 0.25},
            {"name": "desire", "purpose": "Show the solution and its benefits in action", "duration_pct": 0.40},
            {"name": "action", "purpose": "Clear CTA with urgency", "duration_pct": 0.20},
        ],
    },
    "pas": {
        "name": "PAS (Problem-Agitate-Solve)",
        "description": "Problem → Agitate → Solution",
        "scenes": [
            {"name": "problem", "purpose": "Identify a specific pain point the audience has", "duration_pct": 0.25},
            {"name": "agitate", "purpose": "Make the problem feel urgent — what happens if they do nothing", "duration_pct": 0.30},
            {"name": "solution", "purpose": "Present the product/service as the answer + CTA", "duration_pct": 0.45},
        ],
    },
    "hook_story_offer": {
        "name": "Hook-Story-Offer",
        "description": "Hook → Story → Offer",
        "scenes": [
            {"name": "hook", "purpose": "Bold claim or question that creates instant curiosity", "duration_pct": 0.15},
            {"name": "story", "purpose": "Relatable narrative — show transformation or use case", "duration_pct": 0.50},
            {"name": "offer", "purpose": "What they get + CTA + urgency element", "duration_pct": 0.35},
        ],
    },
    "before_after_bridge": {
        "name": "Before-After-Bridge",
        "description": "Before → After → Bridge",
        "scenes": [
            {"name": "before", "purpose": "Current painful state the audience is in", "duration_pct": 0.25},
            {"name": "after", "purpose": "Dream state after using the product/service", "duration_pct": 0.35},
            {"name": "bridge", "purpose": "How the product/service gets them there + CTA", "duration_pct": 0.40},
        ],
    },
    "explainer": {
        "name": "Explainer",
        "description": "Hook → Problem → Solution → How It Works → CTA",
        "scenes": [
            {"name": "hook", "purpose": "Attention-grabbing question or statement", "duration_pct": 0.10},
            {"name": "problem", "purpose": "Define the problem clearly", "duration_pct": 0.20},
            {"name": "solution", "purpose": "Introduce the solution at a high level", "duration_pct": 0.15},
            {"name": "how_it_works", "purpose": "Step-by-step walkthrough or feature showcase", "duration_pct": 0.40},
            {"name": "cta", "purpose": "Call to action with next steps", "duration_pct": 0.15},
        ],
    },
}


class ScriptEngine:
    """Generates structured, scene-by-scene scripts for video generation."""

    def __init__(self):
        openai.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o")

    def generate_script(
        self,
        prompt: str,
        duration: int = 30,
        framework: str = "aida",
        platform: str = "tiktok",
        brand_name: str = "",
        tagline: str = "",
        target_audience: str = "",
        style: str = "professional",
        tone: str = "",
    ) -> Dict[str, Any]:
        """
        Generate a structured video script with scene breakdown.

        Returns a dict with:
            - scenes: List of scene dicts with timing, visuals, voiceover, text_overlay
            - full_voiceover: Complete voiceover text
            - framework_used: Which ad framework was applied
            - platform: Target platform specs
        """
        fw = AD_FRAMEWORKS.get(framework, AD_FRAMEWORKS["aida"])
        platform_spec = PLATFORM_SPECS.get(platform, PLATFORM_SPECS["tiktok"])

        # Cap duration to platform max
        duration = min(duration, platform_spec["max_duration"])

        # Build scene timing
        scene_specs = []
        for scene_def in fw["scenes"]:
            scene_duration = max(2, round(duration * scene_def["duration_pct"]))
            scene_specs.append({
                "name": scene_def["name"],
                "purpose": scene_def["purpose"],
                "duration": scene_duration,
            })

        system_prompt = self._build_system_prompt(fw, platform_spec, style, tone)
        user_prompt = self._build_user_prompt(
            prompt, duration, scene_specs, brand_name, tagline, target_audience, platform
        )

        try:
            response = openai.chat.completions.create(
                model=self.model,
                temperature=0.7,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                max_tokens=2000,
            )

            result = json.loads(response.choices[0].message.content)

            # Validate and enrich the result
            result["framework_used"] = framework
            result["platform"] = platform
            result["platform_spec"] = platform_spec
            result["total_duration"] = duration

            # Build full voiceover from scenes
            if "scenes" in result:
                result["full_voiceover"] = " ".join(
                    s.get("voiceover", "") for s in result["scenes"]
                )

            return {"success": True, **result}

        except Exception as e:
            print(f"[ScriptEngine] Error generating script: {e}")
            return self._fallback_script(prompt, duration, fw, scene_specs)

    def _build_system_prompt(self, framework: dict, platform: dict, style: str, tone: str) -> str:
        tone_instruction = f"\nTone: {tone}" if tone else ""
        return f"""You are an expert video ad copywriter and storyboard artist.

You write scripts that convert. You understand the {framework['name']} framework deeply:
{framework['description']}

Target platform: {platform['description']}
Aspect ratio: {platform['aspect_ratio']}
Hook window: First {platform['hook_window']} seconds must grab attention.
Style: {style}{tone_instruction}

RULES:
- The hook/first scene MUST be a pattern interrupt — not a generic intro
- Every scene must have a clear visual description optimized for AI video generation
- Voiceover must use short, punchy sentences (max 15 words each)
- Text overlays should be 3-7 words max (readable on mobile)
- End with a specific, actionable CTA
- Do NOT use generic phrases like "in today's world" or "have you ever wondered"

Return valid JSON with this structure:
{{
    "title": "Short video title",
    "scenes": [
        {{
            "name": "scene_name",
            "duration": <seconds>,
            "voiceover": "What the narrator says during this scene",
            "visual_description": "Detailed description for AI video/image generation",
            "text_overlay": "Short text shown on screen (or empty string)",
            "text_position": "top|center|bottom",
            "transition": "cut|crossfade|wipe|zoom",
            "music_mood": "energetic|calm|dramatic|upbeat|suspenseful"
        }}
    ],
    "music_suggestion": "Overall music style/mood",
    "color_mood": "warm|cool|vibrant|muted|dark"
}}"""

    def _build_user_prompt(
        self, prompt: str, duration: int, scene_specs: list,
        brand_name: str, tagline: str, target_audience: str, platform: str
    ) -> str:
        scenes_desc = "\n".join(
            f"  Scene {i+1} '{s['name']}' ({s['duration']}s): {s['purpose']}"
            for i, s in enumerate(scene_specs)
        )

        brand_info = ""
        if brand_name:
            brand_info += f"\nBrand: {brand_name}"
        if tagline:
            brand_info += f"\nTagline: {tagline}"
        if target_audience:
            brand_info += f"\nTarget audience: {target_audience}"

        return f"""Create a {duration}-second video script for: {prompt}
{brand_info}
Platform: {platform}

Scene breakdown:
{scenes_desc}

Make the hook genuinely attention-grabbing — something that would make someone stop scrolling.
Visual descriptions should be specific enough for an AI image/video generator to produce the exact scene."""

    def _fallback_script(
        self, prompt: str, duration: int, framework: dict, scene_specs: list
    ) -> Dict[str, Any]:
        """Generate a basic script without API if OpenAI fails."""
        scenes = []
        for spec in scene_specs:
            scenes.append({
                "name": spec["name"],
                "duration": spec["duration"],
                "voiceover": f"{spec['purpose']}. {prompt[:100]}",
                "visual_description": f"Professional scene showing: {prompt[:100]}",
                "text_overlay": spec["name"].replace("_", " ").title(),
                "text_position": "center",
                "transition": "crossfade",
                "music_mood": "upbeat",
            })

        return {
            "success": True,
            "title": prompt[:50],
            "scenes": scenes,
            "full_voiceover": " ".join(s["voiceover"] for s in scenes),
            "framework_used": framework["name"],
            "music_suggestion": "upbeat corporate",
            "color_mood": "warm",
            "fallback": True,
        }

    def auto_select_framework(self, prompt: str, content_type: str = "") -> str:
        """Auto-select the best ad framework based on content type and prompt."""
        prompt_lower = prompt.lower()

        if content_type == "explainer" or any(w in prompt_lower for w in ["how", "explain", "tutorial", "guide", "steps"]):
            return "explainer"
        if any(w in prompt_lower for w in ["problem", "struggle", "pain", "frustrat", "tired of"]):
            return "pas"
        if any(w in prompt_lower for w in ["story", "journey", "transformation", "before", "after"]):
            return "before_after_bridge"
        if any(w in prompt_lower for w in ["hook", "viral", "attention", "bold"]):
            return "hook_story_offer"
        return "aida"  # Default — most versatile

    @staticmethod
    def get_available_frameworks() -> Dict[str, str]:
        return {k: v["description"] for k, v in AD_FRAMEWORKS.items()}

    @staticmethod
    def get_available_platforms() -> Dict[str, str]:
        return {k: v["description"] for k, v in PLATFORM_SPECS.items()}
