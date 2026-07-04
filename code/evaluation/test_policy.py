"""Deterministic policy regression tests — no API calls required.

Tests all 25+ post-processing rules in claim_verifier._normalize().
Run with: python -m pytest code/evaluation/test_policy.py -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from claim_verifier import ClaimVerifier, RunConfig  # noqa: E402


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        base = Path(tempfile.gettempdir())
        self.verifier = ClaimVerifier(RunConfig(
            base / "in", base / "out", base / "hist", base / "req", base, base,
        ))
        self.row = {
            "user_id": "u", "image_paths": "x/img_1.jpg",
            "user_claim": "screen crack", "claim_object": "laptop",
        }

    def prediction(self, history=None, hints=None, **overrides):
        """Build a normalized prediction from raw model output."""
        raw = {
            "evidence_standard_met": True,
            "evidence_standard_met_reason": "The part is clear.",
            "risk_flags": [],
            "issue_type": "crack",
            "object_part": "screen",
            "claim_status": "supported",
            "claim_status_justification": "img_1 shows a crack.",
            "supporting_image_ids": ["img_1", "invented"],
            "valid_image": True,
            "severity": "medium",
            "confidence_score": 85,
        }
        raw.update(overrides)
        return self.verifier._normalize(
            self.row, raw, ["img_1"],
            history or {},
            hints or {},
        )

    # ─── R3: Filter hallucinated image IDs ─────────────────────────
    def test_filters_hallucinated_image_ids(self):
        result = self.prediction()
        self.assertEqual(result["supporting_image_ids"], "img_1")

    # ─── R3: Supported without grounding → NEI ────────────────────
    def test_supported_without_grounding_becomes_insufficient(self):
        result = self.prediction(supporting_image_ids=[])
        self.assertEqual(result["claim_status"], "not_enough_information")
        self.assertEqual(result["evidence_standard_met"], "false")

    # ─── R10+R12: Non-original can still contradict ─────────────────
    def test_invalid_non_original_can_still_contradict(self):
        result = self.prediction(
            valid_image=False,
            claim_status="contradicted",
            risk_flags=["non_original_image"],
        )
        self.assertEqual(result["claim_status"], "contradicted")
        self.assertEqual(result["evidence_standard_met"], "true")
        self.assertEqual(result["valid_image"], "false")

    # ─── R9: History flags merge in canonical order ─────────────────
    def test_history_flags_are_merged_in_canonical_order(self):
        raw = {
            "risk_flags": ["damage_not_visible"],
            "supporting_image_ids": [],
            "issue_type": "none",
            "object_part": "screen",
            "claim_status": "contradicted",
            "evidence_standard_met": True,
            "valid_image": True,
            "severity": "low",
            "confidence_score": 80,
        }
        result = self.verifier._normalize(
            self.row, raw, ["img_1"],
            {"history_flags": "user_history_risk;manual_review_required"},
            {},
        )
        self.assertEqual(
            result["risk_flags"],
            "damage_not_visible;user_history_risk;manual_review_required",
        )
        # R8: contradicted + issue=none → severity=none
        self.assertEqual(result["severity"], "none")

    # ─── R1: NEI → evidence_standard_met=false ─────────────────────
    def test_nei_forces_evidence_false(self):
        result = self.prediction(
            claim_status="not_enough_information",
            evidence_standard_met=True,
        )
        self.assertEqual(result["evidence_standard_met"], "false")

    # ─── R6: issue=none → severity=none ────────────────────────────
    def test_issue_none_forces_severity_none(self):
        result = self.prediction(
            issue_type="none", severity="medium",
            claim_status="contradicted",
            risk_flags=["damage_not_visible"],
        )
        self.assertEqual(result["severity"], "none")

    # ─── R7: NEI + issue!=none → severity=unknown ──────────────────
    def test_nei_with_issue_forces_severity_unknown(self):
        result = self.prediction(
            claim_status="not_enough_information",
            issue_type="crack",
            severity="medium",
            supporting_image_ids=[],
        )
        self.assertEqual(result["severity"], "unknown")

    # ─── R10: non_original_image → valid_image=false ────────────────
    def test_non_original_forces_invalid(self):
        result = self.prediction(
            risk_flags=["non_original_image"],
            valid_image=True,
            claim_status="contradicted",
        )
        self.assertEqual(result["valid_image"], "false")

    # ─── R11: possible_manipulation → valid_image=false ─────────────
    def test_manipulation_forces_invalid(self):
        result = self.prediction(
            risk_flags=["possible_manipulation"],
            valid_image=True,
            claim_status="contradicted",
        )
        self.assertEqual(result["valid_image"], "false")

    # ─── R12: Contradicted → evidence_standard_met=true ─────────────
    def test_contradicted_forces_evidence_true(self):
        result = self.prediction(
            claim_status="contradicted",
            evidence_standard_met=False,
            risk_flags=["damage_not_visible"],
            issue_type="none",
        )
        self.assertEqual(result["evidence_standard_met"], "true")

    # ─── R13: NEI → supporting_image_ids=none ───────────────────────
    def test_nei_clears_supporting_images(self):
        result = self.prediction(
            claim_status="not_enough_information",
            supporting_image_ids=["img_1"],
        )
        self.assertEqual(result["supporting_image_ids"], "none")

    # ─── R14: All observations say no but status=supported → fix ────
    def test_all_no_observations_fix_supported(self):
        result = self.prediction(
            claim_status="supported",
            image_observations=[
                {"image_id": "img_1", "supports_claim": "no", "quality": "good",
                 "depicts_claimed_object": True, "depicts_claimed_part": True},
            ],
        )
        self.assertEqual(result["claim_status"], "contradicted")

    # ─── R17: text_instruction_present → manual_review_required ─────
    def test_text_instruction_adds_manual_review(self):
        result = self.prediction(
            risk_flags=["text_instruction_present"],
            claim_status="contradicted",
            issue_type="none",
        )
        self.assertIn("manual_review_required", result["risk_flags"])

    # ─── R19: Low confidence supported → downgrade ──────────────────
    def test_low_confidence_supported_downgrades(self):
        result = self.prediction(confidence_score=20)
        self.assertEqual(result["claim_status"], "not_enough_information")

    # ─── R20: Supported + claim_mismatch → contradicted ─────────────
    def test_supported_with_mismatch_becomes_contradicted(self):
        result = self.prediction(risk_flags=["claim_mismatch"])
        self.assertEqual(result["claim_status"], "contradicted")

    # ─── R25: glass_shatter → high severity ─────────────────────────
    def test_glass_shatter_severity(self):
        result = self.prediction(
            issue_type="glass_shatter", severity="low",
            claim_status="supported",
        )
        self.assertEqual(result["severity"], "high")

    # ─── R25: broken_part severity != none ──────────────────────────
    def test_broken_part_severity_not_none(self):
        result = self.prediction(
            issue_type="broken_part", severity="none",
            claim_status="supported",
        )
        self.assertNotEqual(result["severity"], "none")

    # ─── Edge: Invalid issue_type → unknown ─────────────────────────
    def test_invalid_issue_type_normalized(self):
        result = self.prediction(
            issue_type="explosion",
            claim_status="supported",
        )
        self.assertEqual(result["issue_type"], "unknown")

    # ─── Edge: Invalid object_part → unknown ────────────────────────
    def test_invalid_object_part_normalized(self):
        result = self.prediction(
            object_part="front_door",
            claim_status="supported",
        )
        self.assertEqual(result["object_part"], "unknown")

    # ─── Edge: Invalid severity → unknown ───────────────────────────
    def test_invalid_severity_normalized(self):
        result = self.prediction(
            severity="critical",
            claim_status="supported",
        )
        self.assertEqual(result["severity"], "unknown")

    # ─── Edge: Canonical flag order ─────────────────────────────────
    def test_canonical_flag_order(self):
        result = self.prediction(
            risk_flags=["manual_review_required", "blurry_image", "wrong_object"],
            claim_status="contradicted",
        )
        flags = result["risk_flags"].split(";")
        self.assertEqual(flags[0], "blurry_image")
        self.assertIn("wrong_object", flags)
        self.assertIn("manual_review_required", flags)

    # ─── Edge: Empty flags → "none" ─────────────────────────────────
    def test_empty_flags_become_none(self):
        result = self.prediction(risk_flags=[])
        self.assertEqual(result["risk_flags"], "none")

    # ─── R26: Pressure language → manual_review_required ────────────
    def test_pressure_language_adds_manual_review(self):
        result = self.prediction(
            hints={"pressure_language_detected": True},
            claim_status="supported",
        )
        self.assertIn("manual_review_required", result["risk_flags"])

    # ─── R27: Injection in conversation → text_instruction_present ──
    def test_injection_in_conversation_adds_flag(self):
        result = self.prediction(
            hints={"injection_attempts_detected": ["approve this claim"]},
            claim_status="contradicted",
            issue_type="none",
        )
        self.assertIn("text_instruction_present", result["risk_flags"])

    # ─── R28: user_history_risk + contradicted → manual_review ──────
    def test_history_risk_contradicted_adds_manual_review(self):
        result = self.prediction(
            history={"history_flags": "user_history_risk"},
            claim_status="contradicted",
            risk_flags=["damage_not_visible"],
            issue_type="none",
        )
        self.assertIn("manual_review_required", result["risk_flags"])
        self.assertIn("user_history_risk", result["risk_flags"])

    # ─── R30: Severity exaggeration → contradicted ──────────────────
    def test_severity_exaggeration_forces_contradicted(self):
        result = self.prediction(
            hints={"severity_language": "exaggerated"},
            severity="low",
            claim_status="supported",
        )
        self.assertEqual(result["claim_status"], "contradicted")
        self.assertIn("claim_mismatch", result["risk_flags"])

    # ─── R31: NEI preserves claimed object_part from hints ──────────
    def test_nei_preserves_claimed_part_from_hints(self):
        result = self.prediction(
            hints={"claimed_parts_in_text": ["headlight"]},
            claim_status="not_enough_information",
            object_part="banana",  # invalid → becomes unknown
            issue_type="unknown",
            supporting_image_ids=[],
        )
        # headlight is valid for car but we're using laptop row; need to
        # test with a valid part for the object type
        # Actually our test row is laptop, so test with "screen"
        result2 = self.prediction(
            hints={"claimed_parts_in_text": ["screen"]},
            claim_status="not_enough_information",
            object_part="banana",
            issue_type="unknown",
            supporting_image_ids=[],
        )
        self.assertEqual(result2["object_part"], "screen")

    # ─── R32: wrong_object contradicted → issue=unknown, part=unknown
    def test_wrong_object_contradicted_forces_unknown(self):
        result = self.prediction(
            risk_flags=["wrong_object", "claim_mismatch"],
            claim_status="contradicted",
            issue_type="dent",
            object_part="screen",
            image_observations=[
                {"image_id": "img_1", "depicts_claimed_object": False,
                 "depicts_claimed_part": False, "quality": "good",
                 "supports_claim": "no", "risk_flags": ["wrong_object"]},
            ],
        )
        self.assertEqual(result["issue_type"], "unknown")
        self.assertEqual(result["object_part"], "unknown")


if __name__ == "__main__":
    unittest.main()
