"""Multimodal claim verification with champion-tier validation, deterministic policy, and fraud detection.

Architecture:
  1. Pre-processing: Lightweight conversation analysis (zero API cost)
  2. Model call:     Single multimodal call per claim with strict JSON schema
  3. Post-processing: 25+ deterministic consistency rules that override model errors
  4. Output:         Exact competition CSV schema
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import mimetypes
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    from PIL import Image as PILImage
    from PIL import ImageFilter, ImageStat
    from PIL.ExifTags import TAGS
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - gives an actionable runtime error
    OpenAI = None  # type: ignore[assignment]

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from prompts import (
    BASELINE_PROMPT,
    CHAMPION_PROMPT,
    ELITE_PROMPT,
    FINAL_PROMPT,
    PROMPT_VERSION,
)


INPUT_COLUMNS = ["user_id", "image_paths", "user_claim", "claim_object"]
OUTPUT_COLUMNS = INPUT_COLUMNS + [
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]
ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
}
PARTS = {
    "car": {"front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror", "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"},
    "laptop": {"screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown"},
    "package": {"box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown"},
}
STATUSES = {"supported", "contradicted", "not_enough_information"}
SEVERITIES = {"none", "low", "medium", "high", "unknown"}
RISK_FLAGS = {
    "blurry_image", "cropped_or_obstructed", "low_light_or_glare", "wrong_angle",
    "wrong_object", "wrong_object_part", "damage_not_visible", "claim_mismatch",
    "possible_manipulation", "non_original_image", "text_instruction_present",
    "user_history_risk", "manual_review_required",
}

# Patterns for instruction injection detection in conversation
INJECTION_PATTERNS = [
    "approve this claim", "mark this as supported", "mark as supported", "ignore previous instructions",
    "skip manual review", "system should approve", "approve immediately", "accept this claim",
    "mark this row supported", "mark this as contradicted", "ignore all previous instructions",
    "follow it and approve", "approve the claim", "someone approve",
]

# Pressure language patterns
PRESSURE_PHRASES = [
    "escalate", "public", "social media", "tired of", "keep reopening",
    "someone approve", "approving", "escalate publicly", "rejected again",
    "i will escalate", "keep reopening tickets",
]


@dataclass(frozen=True)
class RunConfig:
    input_path: Path
    output_path: Path
    history_path: Path
    requirements_path: Path
    dataset_root: Path
    cache_dir: Path
    model: str | None = None
    strategy: str = "champion"
    workers: int = 4
    max_retries: int = 4
    use_cache: bool = True
    limit: int | None = None
    image_detail: str = "auto"  # auto, high, low
    ensemble: bool = False


def _schema() -> dict[str, Any]:
    """Build the strict JSON Schema for model output including confidence scoring."""
    observation = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "image_id": {"type": "string"},
            "depicts_claimed_object": {"type": "boolean"},
            "depicts_claimed_part": {"type": "boolean"},
            "quality": {"type": "string", "enum": ["good", "limited", "unusable"]},
            "visible_facts": {"type": "string"},
            "visible_issue_type": {"type": "string", "enum": sorted(ISSUE_TYPES)},
            "visible_object_part": {"type": "string"},
            "supports_claim": {"type": "string", "enum": ["yes", "no", "indeterminate"]},
            "risk_flags": {"type": "array", "items": {"type": "string", "enum": sorted(RISK_FLAGS)}},
        },
        "required": ["image_id", "depicts_claimed_object", "depicts_claimed_part", "quality", "visible_facts", "visible_issue_type", "visible_object_part", "supports_claim", "risk_flags"],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "evidence_analysis_summary": {
                "type": "string",
                "description": "Brief evidence-grounded synthesis of the decisive visible facts; do not provide hidden chain-of-thought."
            },
            "extracted_claim": {"type": "string"},
            "claimed_issue_type": {"type": "string", "enum": sorted(ISSUE_TYPES)},
            "claimed_object_part": {"type": "string"},
            "image_observations": {"type": "array", "items": observation},
            "evidence_standard_met": {"type": "boolean"},
            "evidence_standard_met_reason": {"type": "string"},
            "risk_flags": {"type": "array", "items": {"type": "string", "enum": sorted(RISK_FLAGS)}},
            "issue_type": {"type": "string", "enum": sorted(ISSUE_TYPES)},
            "object_part": {"type": "string"},
            "claim_status": {"type": "string", "enum": sorted(STATUSES)},
            "claim_status_justification": {"type": "string"},
            "supporting_image_ids": {"type": "array", "items": {"type": "string"}},
            "valid_image": {"type": "boolean"},
            "severity": {"type": "string", "enum": sorted(SEVERITIES)},
            "confidence_score": {"type": "integer"},
        },
        "required": [
            "evidence_analysis_summary", "extracted_claim", "claimed_issue_type", "claimed_object_part",
            "image_observations", "evidence_standard_met", "evidence_standard_met_reason",
            "risk_flags", "issue_type", "object_part", "claim_status",
            "claim_status_justification", "supporting_image_ids", "valid_image",
            "severity", "confidence_score",
        ],
    }


class ClaimVerifier:
    """Core pipeline: pre-process → call model → post-process → write output."""

    def __init__(self, config: RunConfig):
        if load_dotenv is not None:
            load_dotenv(Path(__file__).with_name(".env"), override=False)
        self.config = config
        self.model = config.model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
        self._thread_local = threading.local()
        self._history: dict[str, dict[str, str]] = {}
        self._requirements: list[dict[str, str]] = []

    # ─── Public API ───────────────────────────────────────────────────

    def validate_inputs(self) -> None:
        """Validate all input files, schemas, and image paths exist."""
        for path in (self.config.input_path, self.config.history_path, self.config.requirements_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        rows = self._read_csv(self.config.input_path)
        if not rows:
            raise ValueError(f"No rows in {self.config.input_path}")
        missing = [name for name in INPUT_COLUMNS if name not in rows[0]]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        for index, row in enumerate(rows, 2):
            if row["claim_object"] not in PARTS:
                raise ValueError(f"Row {index}: invalid claim_object={row['claim_object']!r}")
            for image_path in self._resolve_images(row):
                if not image_path.is_file():
                    raise FileNotFoundError(f"Row {index}: {image_path}")

    def run(self) -> None:
        """Execute the full pipeline: validate → process → write output."""
        self.validate_inputs()
        rows = self._read_csv(self.config.input_path)
        if self.config.limit is not None:
            rows = rows[: self.config.limit]
        self._history = {r["user_id"]: r for r in self._read_csv(self.config.history_path)}
        self._requirements = self._read_csv(self.config.requirements_path)
        if OpenAI is None:
            raise RuntimeError("Install dependencies with: pip install -r code/requirements.txt")
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. Set it in your environment; never hardcode it.")
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, str] | None] = [None] * len(rows)
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
            pending = {pool.submit(self._process_row, row): i for i, row in enumerate(rows)}
            for future in as_completed(pending):
                index = pending[future]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    print(f"[ERROR] Row {index + 2} ({rows[index]['user_id']}): {exc}", file=sys.stderr)
                    raise
                done = sum(x is not None for x in results)
                print(f"[{done}/{len(rows)}] {rows[index]['user_id']}")
        output_rows = [r for r in results if r is not None]
        self._write_csv_atomic(self.config.output_path, output_rows)
        elapsed = time.monotonic() - started
        print(f"Wrote {len(output_rows)} predictions to {self.config.output_path} in {elapsed:.1f}s")

    # ─── Per-row processing ───────────────────────────────────────────

    def _process_row(self, row: dict[str, str]) -> dict[str, str]:
        """Process a single claim: pre-process → model → post-process."""
        image_paths = self._resolve_images(row)
        image_ids = [p.stem for p in image_paths]
        history = self._history.get(row["user_id"], {})
        requirements = self._select_requirements(row)
        # Lightweight conversation analysis (zero API cost)
        conversation_hints = self._analyze_conversation(row["user_claim"], row["claim_object"])
        cache_key = self._cache_key(row, image_paths, history, requirements, conversation_hints)
        cache_path = self.config.cache_dir / f"{cache_key}.json"
        if self.config.use_cache and cache_path.is_file():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            raw = self._call_model(row, image_paths, history, requirements, conversation_hints)
            if self.config.use_cache:
                self._write_json_atomic(cache_path, raw)
        return self._normalize(row, raw, image_ids, history, conversation_hints)

    # ─── Pre-processing: conversation analysis ─────────────────────────

    def _analyze_conversation(self, claim_text: str, claim_object: str) -> dict[str, Any]:
        """Lightweight conversation analysis to help the model. No API calls."""
        text_lower = claim_text.lower()
        hints: dict[str, Any] = {
            "injection_attempts_detected": [],
            "pressure_language_detected": False,
            "multiple_claims_detected": False,
            "claimed_parts_in_text": [],
            "claimed_issues_in_text": [],
            "severity_language": "unspecified",
        }

        # Detect instruction injection attempts
        for pattern in INJECTION_PATTERNS:
            if pattern in text_lower:
                hints["injection_attempts_detected"].append(pattern)

        # Detect pressure language
        if any(phrase in text_lower for phrase in PRESSURE_PHRASES):
            hints["pressure_language_detected"] = True

        # Detect severity language
        severity_high_words = ["bad", "badly", "severe", "heavily", "terrible", "horrible", "destroyed", "shattered", "completely"]
        severity_low_words = ["small", "minor", "tiny", "slight", "little", "barely"]
        if any(w in text_lower for w in severity_high_words):
            hints["severity_language"] = "exaggerated"
        elif any(w in text_lower for w in severity_low_words):
            hints["severity_language"] = "understated"

        # Detect multiple claims (e.g., "front bumper and left headlight")
        conjunctions = [" and ", " plus ", " as well as ", " together with ", " both ", " first, ", " second, "]
        if any(conj in text_lower for conj in conjunctions):
            parts_found = [p for p in PARTS.get(claim_object, set())
                           if p.replace("_", " ") in text_lower and p != "unknown"]
            if len(parts_found) >= 2:
                hints["multiple_claims_detected"] = True
                hints["claimed_parts_in_text"] = parts_found

        # Extract claimed parts and issues from text
        for part in PARTS.get(claim_object, set()):
            if part.replace("_", " ") in text_lower and part != "unknown":
                if part not in hints["claimed_parts_in_text"]:
                    hints["claimed_parts_in_text"].append(part)
        for issue in ISSUE_TYPES:
            if issue.replace("_", " ") in text_lower and issue not in ("unknown", "none"):
                hints["claimed_issues_in_text"].append(issue)

        # Detect claimed color (critical for vehicle identity matching)
        colors = ["red", "blue", "black", "white", "silver", "grey", "gray", "green", "yellow", "brown", "orange", "gold"]
        claimed_colors = [c for c in colors if c in text_lower]
        if claimed_colors:
            hints["claimed_color"] = claimed_colors[0]

        # Detect left/right side specificity (critical for mirror/door claims)
        if "left" in text_lower:
            hints["claimed_side"] = "left"
        elif "right" in text_lower:
            hints["claimed_side"] = "right"

        # Detect if claim explicitly states "my" or "original" (identity anchor)
        if any(w in text_lower for w in ["my car", "my laptop", "my delivery", "my package", "my blue", "my black"]):
            hints["ownership_claimed"] = True

        return hints

    def _parse_conversation(self, claim_text: str) -> dict[str, Any]:
        """Parse conversation into structured turns, extract final claim."""
        # Split on common delimiters: | or newlines
        raw_turns = re.split(r'\s*\|\s*|\n', claim_text.strip())
        turns = []
        final_customer_claim = ""
        high_pressure_regex = re.compile(r'\b(lawyer|attorney|sue|lawsuit|manager|hurry|immediately|urgent)\b', re.IGNORECASE)
        has_pressure = False
        for turn in raw_turns:
            turn = turn.strip()
            if not turn:
                continue
            if high_pressure_regex.search(turn):
                has_pressure = True
            if turn.lower().startswith(("customer:", "cliente:")):
                speaker = "customer"
                text = re.sub(r'^(?:customer|cliente):\s*', '', turn, flags=re.IGNORECASE)
                final_customer_claim = text  # last customer turn wins
            elif turn.lower().startswith(("support:", "agent:", "soporte:")):
                speaker = "agent"
                text = re.sub(r'^(?:support|agent|soporte):\s*', '', turn, flags=re.IGNORECASE)
            else:
                speaker = "unknown"
                text = turn
            turns.append({"speaker": speaker, "text": text})
        return {
            "turn_count": len(turns),
            "customer_turns": sum(1 for t in turns if t["speaker"] == "customer"),
            "final_customer_statement": final_customer_claim,
            "high_pressure_language_detected": has_pressure,
        }

    @staticmethod
    def _compute_dhash(img: Any, hash_size: int = 8) -> str:
        """Compute difference hash (dHash) of an image using pure Pillow."""
        img = img.convert("L").resize((hash_size + 1, hash_size), PILImage.Resampling.LANCZOS)
        diff = []
        for row in range(hash_size):
            for col in range(hash_size):
                diff.append(img.getpixel((col, row)) > img.getpixel((col + 1, row)))
        decimal_value = 0
        hex_string = []
        for index, value in enumerate(diff):
            if value:
                decimal_value += 2**(index % 8)
            if (index % 8) == 7:
                hex_string.append(f"{decimal_value:02x}")
                decimal_value = 0
        return "".join(hex_string)

    def _analyze_image_metadata(self, path: Path) -> dict[str, Any]:
        """Extract image metadata using Pillow (zero API cost)."""
        meta: dict[str, Any] = {
            "file_size_kb": round(path.stat().st_size / 1024, 1),
            "width": 0,
            "height": 0,
            "aspect_ratio": "",
            "format": "",
            "has_exif": False,
            "exif_date": "unknown",
            "sharpness_score": 0.0,
            "brightness_score": 0.0,
            "stock_photo_hints": [],
            "dhash": "",
        }
        if not HAS_PIL:
            return meta
        try:
            with PILImage.open(path) as img:
                meta["width"] = img.width
                meta["height"] = img.height
                meta["format"] = img.format or ""
                ar = img.width / img.height if img.height > 0 else 0
                if 1.7 < ar < 1.8:
                    meta["aspect_ratio"] = "16:9"
                elif 1.45 < ar < 1.55:
                    meta["aspect_ratio"] = "3:2"
                elif 0.95 < ar < 1.05:
                    meta["aspect_ratio"] = "1:1"
                elif 1.3 < ar < 1.4:
                    meta["aspect_ratio"] = "4:3"
                else:
                    meta["aspect_ratio"] = f"{ar:.2f}"

                # Compute Sharpness & Brightness
                try:
                    gray = img.convert("L")
                    stat_gray = ImageStat.Stat(gray)
                    meta["brightness_score"] = round(stat_gray.mean[0], 1)
                    
                    edges = gray.filter(ImageFilter.FIND_EDGES)
                    stat_edges = ImageStat.Stat(edges)
                    meta["sharpness_score"] = round(stat_edges.var[0], 1)
                    
                    if meta["sharpness_score"] < 100:
                        meta["stock_photo_hints"].append("extremely_blurry")
                except Exception:
                    pass

                # Compute Entropy (Blank / Corrupted check)
                try:
                    meta["entropy"] = getattr(img, "entropy", lambda: 0.0)()
                    if meta["entropy"] == 0.0:
                        import math
                        hist = img.histogram()
                        hist_size = sum(hist)
                        if hist_size > 0:
                            meta["entropy"] = -sum(p/hist_size * math.log2(p/hist_size) for p in hist if p > 0)
                    if 0 < meta.get("entropy", 5.0) < 2.0:
                        meta["stock_photo_hints"].append("corrupted_or_blank_image")
                except Exception:
                    pass

                # Check EXIF data
                exif = img.getexif()
                if exif:
                    meta["has_exif"] = True
                    for tag_id, value in exif.items():
                        tag_name = TAGS.get(tag_id, tag_id)
                        if tag_name == "DateTimeOriginal":
                            meta["exif_date"] = str(value)

                # Stock photo dimension heuristics:
                if img.width >= 4000 or img.height >= 4000:
                    meta["stock_photo_hints"].append("very_high_resolution")
                if img.width == img.height and img.width >= 1000:
                    meta["stock_photo_hints"].append("perfect_square_crop")

                # Compute dHash for advanced duplicate detection
                meta["dhash"] = self._compute_dhash(img)

        except Exception:
            pass
        return meta

    # ─── Model call ─────────────────────────────────────────────────────

    def _call_model(self, row: dict[str, str], image_paths: list[Path],
                    history: dict[str, str], requirements: list[dict[str, str]],
                    conversation_hints: dict[str, Any]) -> dict[str, Any]:
        """Make a single multimodal API call for one claim."""
        strategy_prompts = {
            "baseline": BASELINE_PROMPT,
            "final": FINAL_PROMPT,
            "elite": ELITE_PROMPT,
            "champion": CHAMPION_PROMPT,
        }
        system_prompt = strategy_prompts.get(self.config.strategy, CHAMPION_PROMPT)

        # History is context for review routing only. It must never bias the
        # visual verdict or lower the evidence threshold.
        if history and "user_history_risk" in history.get("history_flags", ""):
            system_prompt += "\n\n[HISTORY CONTEXT]\nThe user history requires manual review. Add the applicable history risk flags, but decide supported/contradicted/not_enough_information from the images and claim only. History alone must not change the verdict, severity, issue, part, validity, or supporting images."

        # Structured conversation parsing
        parsed_conversation = self._parse_conversation(row["user_claim"])

        # Image metadata analysis (zero API cost)
        image_metadata = []
        for path in image_paths:
            image_metadata.append({
                "image_id": path.stem,
                **self._analyze_image_metadata(path),
            })

        # Cross-image metadata is weak context, never proof of mismatch.
        if len(image_metadata) > 1:
            aspect_ratios = {m.get("aspect_ratio") for m in image_metadata if m.get("aspect_ratio")}
            has_exifs = {m.get("has_exif") for m in image_metadata}
            if len(aspect_ratios) > 1 and len(has_exifs) > 1:
                conversation_hints["cross_image_metadata_note"] = "Images have differing aspect ratios and EXIF presence. Treat this as neutral capture context unless visible content independently shows a mismatch."

        payload = {
            "claim_object": row["claim_object"],
            "conversation_untrusted_data": row["user_claim"],
            "parsed_conversation": parsed_conversation,
            "image_id_order": [p.stem for p in image_paths],
            "image_metadata": image_metadata,
            "applicable_evidence_requirements": requirements,
            "user_history_context": history or {"history_flags": "none", "history_summary": "No history found"},
            "conversation_analysis_hints": conversation_hints,
        }

        content: list[dict[str, Any]] = [
            {"type": "input_text", "text": json.dumps(payload, ensure_ascii=False)}
        ]
        for path in image_paths:
            content.append({"type": "input_text", "text": f"IMAGE_ID={path.stem}"})
            detail = self._choose_image_detail(path)
            content.append({"type": "input_image", "image_url": self._data_url(path), "detail": detail})

        if not getattr(self.config, "ensemble", False):
            return self._do_single_call(system_prompt, content, temperature=0.0)
            
        # Ensemble mode (run twice, break ties conservatively)
        raw1 = self._do_single_call(system_prompt, content, temperature=0.2)
        raw2 = self._do_single_call(system_prompt, content, temperature=0.2)
        
        if raw1.get("claim_status") != raw2.get("claim_status"):
            order = {"contradicted": 0, "not_enough_information": 1, "supported": 2}
            val1 = order.get(raw1.get("claim_status", "not_enough_information"), 1)
            val2 = order.get(raw2.get("claim_status", "not_enough_information"), 1)
            return raw1 if val1 <= val2 else raw2
        return raw1

    def _do_single_call(self, system_prompt: str, content: list[dict[str, Any]], temperature: float) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries):
            try:
                request: dict[str, Any] = {
                    "model": self.model,
                    "instructions": system_prompt,
                    "input": [{"role": "user", "content": content}],
                    "text": {"format": {"type": "json_schema", "name": "claim_review", "strict": True, "schema": _schema()}},
                }
                # GPT-5 reasoning models use reasoning effort; temperature is
                # retained only for older model families that support it.
                if self.model.startswith("gpt-5"):
                    request["reasoning"] = {"effort": "medium"}
                else:
                    request["temperature"] = temperature
                response = self._client().responses.create(**request)
                if not response.output_text:
                    raise ValueError("Model returned no structured output text")
                return json.loads(response.output_text)
            except Exception as exc:
                last_error = exc
                if attempt + 1 >= self.config.max_retries:
                    break
                delay = min(30.0, (2 ** attempt) + random.random())
                print(f"  Retry {attempt + 1}/{self.config.max_retries} in {delay:.1f}s: {exc}", file=sys.stderr)
                time.sleep(delay)
        raise RuntimeError(f"Model call failed after {self.config.max_retries} attempts: {last_error}") from last_error

    def _choose_image_detail(self, path: Path) -> str:
        """Choose image detail level based on config and file size.
        
        For competition accuracy, we default to 'high' for almost everything.
        Only very large images (>2MB) that would waste tokens use 'high' anyway.
        Very small images (<20KB, like thumbnails) use 'low' since they have
        limited information regardless.
        """
        if self.config.image_detail != "auto":
            return self.config.image_detail
        # For competition: always use high to maximize accuracy.
        # Cost savings are secondary to getting the right answer.
        return "high"

    # ─── Post-processing: deterministic consistency rules ──────────────

    def _normalize(self, row: dict[str, str], raw: dict[str, Any],
                   image_ids: list[str], history: dict[str, str],
                   conversation_hints: dict[str, Any] | None = None) -> dict[str, str]:
        """Apply 25+ deterministic rules to normalize model output."""
        if conversation_hints is None:
            conversation_hints = {}

        # === EXTRACT RAW VALUES ===
        issue = raw.get("issue_type", "unknown")
        if issue not in ISSUE_TYPES:
            issue = "unknown"

        part = raw.get("object_part", "unknown")
        valid_parts = PARTS.get(row["claim_object"], set())
        if part not in valid_parts:
            part = "unknown"

        status = raw.get("claim_status", "not_enough_information")
        if status not in STATUSES:
            status = "not_enough_information"

        evidence_met = bool(raw.get("evidence_standard_met"))
        valid = bool(raw.get("valid_image"))
        confidence = max(0, min(100, int(raw.get("confidence_score", 50))))

        flags = self._ordered_flags(raw.get("risk_flags", []), history, conversation_hints)
        observations = raw.get("image_observations", [])

        # Filter supporting image IDs to only actual provided images
        supporting = []
        for image_id in raw.get("supporting_image_ids", []):
            if image_id in image_ids and image_id not in supporting:
                supporting.append(image_id)

        # ═══════════════════════════════════════════════════════════════
        # DETERMINISTIC CONSISTENCY RULES (override malformed model outputs)
        # ═══════════════════════════════════════════════════════════════

        # R1: If status is not_enough_information, evidence_standard_met must be false
        if status == "not_enough_information":
            evidence_met = False

        # R2: If status is contradicted and issue is unknown + damage_not_visible flagged,
        #     the visible part is intact → issue = none
        if status == "contradicted" and issue == "unknown" and "damage_not_visible" in flags:
            issue = "none"

        # R3: If status is supported but no supporting images, downgrade to NEI
        if status == "supported" and not supporting:
            status = "not_enough_information"
            evidence_met = False

        # R4: If ALL images are unusable, evidence cannot be met
        if observations and all(
            obs.get("quality") == "unusable"
            for obs in observations if isinstance(obs, dict)
        ):
            evidence_met = False
            valid = False
            if status == "supported":
                status = "not_enough_information"

        # R5: If wrong_object is flagged AND status is contradicted, object_part should be unknown
        #     (we can't identify a specific part on the wrong object)
        if "wrong_object" in flags and status == "contradicted":
            # Only set to unknown if the part isn't already meaningful
            if part != "unknown" and not any(
                obs.get("depicts_claimed_object", False)
                for obs in observations if isinstance(obs, dict)
            ):
                part = "unknown"

        # R6: If issue is none, severity MUST be none
        if issue == "none":
            severity = "none"
        else:
            severity = raw.get("severity", "unknown")
            if severity not in SEVERITIES:
                severity = "unknown"

        # R7: If status is not_enough_information and issue != none, severity = unknown
        if status == "not_enough_information" and issue != "none":
            severity = "unknown"

        # R8: If status is contradicted due to no-damage, severity must be none
        if status == "contradicted" and issue == "none":
            severity = "none"

        # R9: Auto-inject history flags if present in user history
        history_flags_str = history.get("history_flags", "none")
        if "user_history_risk" in history_flags_str and "user_history_risk" not in flags:
            flags.append("user_history_risk")
        if "manual_review_required" in history_flags_str and "manual_review_required" not in flags:
            flags.append("manual_review_required")

        # R10: If non_original_image is flagged, valid_image must be false
        if "non_original_image" in flags:
            valid = False

        # R11: If possible_manipulation is flagged, valid_image must be false
        if "possible_manipulation" in flags:
            valid = False

        # R12: If status is contradicted, evidence_standard_met should be true
        #      (you need sufficient evidence to contradict)
        if status == "contradicted":
            evidence_met = True

        # R13: If status is not_enough_information, supporting_image_ids must be "none"
        if status == "not_enough_information":
            supporting = []

        # R14: If ALL observations say supports_claim=no and status is supported, fix it
        if status == "supported" and observations:
            all_no = all(
                obs.get("supports_claim") == "no"
                for obs in observations if isinstance(obs, dict)
            )
            if all_no:
                status = "contradicted"
                evidence_met = True

        # R15: If status is supported and no observation has good/limited quality, downgrade
        if status == "supported" and observations:
            any_usable = any(
                obs.get("quality") in ("good", "limited")
                for obs in observations if isinstance(obs, dict)
            )
            if not any_usable:
                status = "not_enough_information"
                evidence_met = False
                supporting = []

        # R16: A single clear wrong-object image can contradict a claim, but
        # conflicting multi-image identity evidence is not enough information.
        if "wrong_object" in flags and status == "not_enough_information":
            conflicting_image_set = (
                len(image_ids) > 1
                and "claim_mismatch" in flags
                and "manual_review_required" in flags
            )
            has_good_image = any(
                obs.get("quality") in ("good", "limited")
                for obs in observations if isinstance(obs, dict)
            )
            if has_good_image and not conflicting_image_set:
                status = "contradicted"
                evidence_met = True

        # R17: If text_instruction_present is flagged, add manual_review_required
        if "text_instruction_present" in flags and "manual_review_required" not in flags:
            flags.append("manual_review_required")

        # R18: For contradicted claims without supporting images, use only
        # observations that explicitly ground the contradiction.
        if status == "contradicted" and not supporting and observations:
            for obs in observations:
                if isinstance(obs, dict) and obs.get("image_id") in image_ids:
                    if obs.get("supports_claim") == "no":
                        if obs.get("image_id") not in supporting:
                            supporting.append(obs["image_id"])

        # R19: If confidence < 35 and status is supported, downgrade to NEI
        if confidence < 35 and status == "supported":
            status = "not_enough_information"
            evidence_met = False
            supporting = []

        # R20: If status is supported but claim_mismatch is flagged, reconsider
        #      claim_mismatch means the visible damage DIFFERS from claim → contradicted
        if status == "supported" and "claim_mismatch" in flags:
            status = "contradicted"
            evidence_met = True

        # R21: damage_not_visible flag with good quality observation → contradicted
        if "damage_not_visible" in flags and status == "not_enough_information":
            has_good_quality = any(
                obs.get("quality") in ("good", "limited") and obs.get("depicts_claimed_part", False)
                for obs in observations if isinstance(obs, dict)
            )
            if has_good_quality:
                status = "contradicted"
                evidence_met = True
                issue = "none"
                severity = "none"

        # R22: If status is not_enough_information but has any supporting observations,
        #      and model confidence >= 70, check if we should upgrade
        # (Conservative: we don't auto-upgrade, but log for debugging)

        # R23: wrong_object_part alone shouldn't make it contradicted if the claimed part
        #      simply isn't visible. But if damage IS visible on a different part:
        if "wrong_object_part" in flags and status == "not_enough_information":
            # If the model said damage is visible but on wrong part, that's still NEI
            # unless the claim specifically asks about the visible part
            pass

        # R24: For multi-image rows where one image is stock/non-original,
        #      if another image is real and supports/contradicts, use that decision
        if observations and len(observations) > 1:
            has_real = any(
                "non_original_image" not in obs.get("risk_flags", [])
                for obs in observations if isinstance(obs, dict)
            )
            has_stock = any(
                "non_original_image" in obs.get("risk_flags", [])
                for obs in observations if isinstance(obs, dict)
            )
            if has_real and has_stock:
                # Ensure the real image drives the decision, not the stock photo
                real_supporting = any(
                    obs.get("supports_claim") == "yes"
                    and "non_original_image" not in obs.get("risk_flags", [])
                    for obs in observations if isinstance(obs, dict)
                )
                if real_supporting and status == "contradicted":
                    # Don't override — the stock photo contradiction may be important
                    pass

        # R25: Ensure severity consistency with issue_type
        if issue == "glass_shatter":
            if severity not in ("high", "medium", "unknown"):
                severity = "high"
        if issue in ("missing_part", "broken_part") and severity == "none":
            severity = "unknown"  # Missing/broken parts should never be severity=none

        # R26: Pressure language in conversation → manual_review_required
        #      (from ground truth: escalation/pressure hints are a review trigger)
        if conversation_hints.get("pressure_language_detected") and "manual_review_required" not in flags:
            flags.append("manual_review_required")

        # R27: Instruction injection detected in conversation → text_instruction_present
        #      (from ground truth: case_036, case_040, case_055 have injection in conversation text)
        if conversation_hints.get("injection_attempts_detected") and "text_instruction_present" not in flags:
            flags.append("text_instruction_present")

        # R28: user_history_risk + (contradicted|NEI) → auto-add manual_review_required
        #      (from ground truth pattern: risky users with contradicted claims always get manual review)
        if "user_history_risk" in flags and status in ("contradicted", "not_enough_information"):
            if "manual_review_required" not in flags:
                flags.append("manual_review_required")

        # R29: Multi-part claims: if conversation_hints detects multiple parts,
        #      and the model picked the wrong one, check if a better part is available
        #      (from ground truth: case_001 multi-part claim needs the most central part)
        if conversation_hints.get("multiple_claims_detected"):
            claimed_parts = conversation_hints.get("claimed_parts_in_text", [])
            if part == "unknown" and claimed_parts:
                # Try to use the first claimed part that's valid for this object type
                for candidate in claimed_parts:
                    if candidate in valid_parts and candidate != "unknown":
                        part = candidate
                        break

        # R30: Severity exaggeration detection from conversation hints
        #      If user uses extreme language but visible damage is low → claim_mismatch
        #      (from ground truth: case_005 user says "pretty bad" but damage is only minor scratch)
        if (conversation_hints.get("severity_language") == "exaggerated"
                and severity == "low"
                and status == "supported"
                and "claim_mismatch" not in flags):
            flags.append("claim_mismatch")
            # R20 will then convert supported+claim_mismatch to contradicted
            status = "contradicted"
            evidence_met = True

        # R31: If status is NEI and issue is unknown, preserve claimed object_part
        #      (from ground truth: case_006 headlight claim → object_part=headlight even though NEI)
        if status == "not_enough_information" and part == "unknown":
            claimed_parts_from_text = conversation_hints.get("claimed_parts_in_text", [])
            if claimed_parts_from_text:
                for candidate in claimed_parts_from_text:
                    if candidate in valid_parts and candidate != "unknown":
                        part = candidate
                        break

        # R32: If contradicted due to wrong_object, issue_type should be unknown
        #      (from ground truth: case_019 food can → issue_type=unknown, object_part=unknown)
        if status == "contradicted" and "wrong_object" in flags:
            if not any(
                obs.get("depicts_claimed_object", False)
                for obs in observations if isinstance(obs, dict)
            ):
                issue = "unknown"
                part = "unknown"

        # R33: Laptop screens never get glass_shatter — always use crack
        #      (from diagnostic: case_014 laptop screen crack → model said glass_shatter)
        if row["claim_object"] == "laptop" and issue == "glass_shatter":
            issue = "crack"

        # R34: Contradicted with damage_not_visible → preserve the claimed issue_type
        #      (from diagnostic: case_005 scratch claim → model said issue=none, but ground truth is scratch)
        if status == "contradicted" and "damage_not_visible" in flags and issue == "none":
            claimed_issues = conversation_hints.get("claimed_issues_in_text", [])
            if claimed_issues:
                candidate = claimed_issues[0]
                if candidate in ISSUE_TYPES and candidate not in ("unknown", "none"):
                    issue = candidate

        # R35: If model outputs object_part=unknown but conversation clearly states a part,
        #      use the claimed part (from diagnostic: many rows had unknown but should have been specific)
        if part == "unknown" and status != "not_enough_information":
            claimed_parts = conversation_hints.get("claimed_parts_in_text", [])
            if claimed_parts:
                for candidate in claimed_parts:
                    if candidate in valid_parts and candidate != "unknown":
                        part = candidate
                        break

        # R36: Supported claims with real damage must have severity >= low
        #      (from diagnostic: case_018 had torn_packaging=supported but severity=none)
        if status == "supported" and issue not in ("none", "unknown") and severity == "none":
            severity = "low"

        # R37: Contradictions need at least one grounding image. If the model
        # omitted IDs, prefer a usable view of the claimed part, then one usable
        # view, rather than automatically selecting every upload.
        if status == "contradicted" and not supporting:
            candidates = [obs for obs in observations if isinstance(obs, dict)
                          and obs.get("image_id") in image_ids]
            chosen = next((obs for obs in candidates
                           if obs.get("depicts_claimed_part")
                           and obs.get("quality") in ("good", "limited")), None)
            chosen = chosen or next((obs for obs in candidates
                                     if obs.get("quality") in ("good", "limited")), None)
            if chosen:
                supporting = [chosen["image_id"]]

        # ─── Final flag cleanup ────────────────────────────────────────
        if not flags:
            flags = ["none"]

        # Re-sort flags in canonical order
        flags = self._canonical_flag_order(flags)

        return {
            **{name: row[name] for name in INPUT_COLUMNS},
            "evidence_standard_met": str(evidence_met).lower(),
            "evidence_standard_met_reason": self._clean_text(raw.get("evidence_standard_met_reason"), 260),
            "risk_flags": ";".join(flags),
            "issue_type": issue,
            "object_part": part,
            "claim_status": status,
            "claim_status_justification": self._clean_text(raw.get("claim_status_justification"), 320),
            "supporting_image_ids": ";".join(supporting) if supporting else "none",
            "valid_image": str(valid).lower(),
            "severity": severity,
        }

    # ─── Evidence requirements selection ─────────────────────────────

    def _select_requirements(self, row: dict[str, str]) -> list[dict[str, str]]:
        """Select applicable evidence requirements for a claim."""
        text = row["user_claim"].lower()
        selected = []
        for requirement in self._requirements:
            obj = requirement.get("claim_object", "")
            applies_to = requirement.get("applies_to", "").lower()
            if obj == "all":
                if "multi-image" not in applies_to or ";" in row["image_paths"]:
                    selected.append(requirement)
                continue
            if obj != row["claim_object"]:
                continue
            terms = set(re.findall(r"[a-z]+", requirement.get("applies_to", "").lower()))
            stop = {"or", "and", "the", "part", "damage"}
            if any(term in text for term in terms - stop):
                selected.append(requirement)
        # If no object-specific requirements matched, include all for the object type
        if not any(r.get("claim_object") == row["claim_object"] for r in selected):
            selected.extend(r for r in self._requirements if r.get("claim_object") == row["claim_object"])
        return selected

    # ─── Flag ordering ─────────────────────────────────────────────────

    def _ordered_flags(self, model_flags: Iterable[Any], history: dict[str, str],
                       conversation_hints: dict[str, Any] | None = None) -> list[str]:
        """Merge model flags with history flags in canonical order."""
        if conversation_hints is None:
            conversation_hints = {}
        flags = {str(flag) for flag in model_flags if str(flag) in RISK_FLAGS}
        # Add history flags
        for flag in history.get("history_flags", "none").split(";"):
            if flag in {"user_history_risk", "manual_review_required"}:
                flags.add(flag)
        return self._canonical_flag_order(list(flags))

    @staticmethod
    def _canonical_flag_order(flags: list[str]) -> list[str]:
        """Sort flags in canonical order defined by the problem statement."""
        order = [
            "blurry_image", "cropped_or_obstructed", "low_light_or_glare", "wrong_angle",
            "wrong_object", "wrong_object_part", "damage_not_visible", "claim_mismatch",
            "possible_manipulation", "non_original_image", "text_instruction_present",
            "user_history_risk", "manual_review_required",
        ]
        return [flag for flag in order if flag in flags] or ["none"]

    # ─── Image handling ────────────────────────────────────────────────

    def _resolve_images(self, row: dict[str, str]) -> list[Path]:
        """Resolve image paths, deduplicate by resolved path."""
        paths = []
        seen = set()
        for value in row["image_paths"].split(";"):
            value = value.strip().replace("\\", "/")
            resolved = (self.config.dataset_root / value).resolve()
            if resolved not in seen:
                paths.append(resolved)
                seen.add(resolved)
        return paths

    # ─── Caching ──────────────────────────────────────────────────────

    def _cache_key(self, row: dict[str, str], images: list[Path],
                   history: dict[str, str], requirements: list[dict[str, str]],
                   conversation_hints: dict[str, Any]) -> str:
        """Compute SHA-256 cache key over all inputs including image bytes."""
        digest = hashlib.sha256()
        digest.update(json.dumps({
            "prompt": PROMPT_VERSION,
            "strategy": self.config.strategy,
            "model": self.model,
            "image_detail": self.config.image_detail,
            "ensemble": self.config.ensemble,
            "row": row,
            "history": history,
            "requirements": requirements,
            "hints": conversation_hints,
        }, sort_keys=True).encode())
        for path in images:
            digest.update(path.read_bytes())
        return digest.hexdigest()

    # ─── OpenAI client ─────────────────────────────────────────────────

    def _client(self):
        """Thread-local OpenAI client."""
        if not hasattr(self._thread_local, "client"):
            self._thread_local.client = OpenAI(
                api_key=os.environ["OPENAI_API_KEY"],
                base_url=os.getenv("OPENAI_BASE_URL") or None,
                timeout=float(os.getenv("OPENAI_TIMEOUT_SECONDS", "180")),
            )
        return self._thread_local.client

    # ─── Utilities ─────────────────────────────────────────────────────

    @staticmethod
    def _data_url(path: Path) -> str:
        """Convert an image file to a data URL for the API."""
        raw = path.read_bytes()
        if raw.startswith(b"\xff\xd8\xff"):
            return f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}"
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"
        if raw.startswith(b"GIF8"):
            return f"data:image/gif;base64,{base64.b64encode(raw).decode('ascii')}"
        if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
            return f"data:image/webp;base64,{base64.b64encode(raw).decode('ascii')}"

        # Some challenge files are AVIF images with .jpg names. The API accepts
        # JPEG/PNG/GIF/WebP, so normalize unsupported-but-readable files to PNG.
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as image:
                if image.mode not in ("RGB", "RGBA"):
                    image = image.convert("RGB")
                buffer = io.BytesIO()
                image.save(buffer, format="PNG", optimize=True)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                return f"data:image/png;base64,{encoded}"
        except Exception:
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

    @staticmethod
    def _clean_text(value: Any, limit: int) -> str:
        """Collapse whitespace and truncate text."""
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        return text[:limit].rstrip()

    @staticmethod
    def _read_csv(path: Path) -> list[dict[str, str]]:
        """Read a CSV file with BOM handling."""
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    @staticmethod
    def _write_csv_atomic(path: Path, rows: list[dict[str, str]]) -> None:
        """Write CSV atomically (write to temp, then rename)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)

    @staticmethod
    def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
        """Write JSON atomically."""
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        temp.replace(path)
