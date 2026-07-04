# Evaluation Report

## Strategy Comparison

| Strategy | Rows | Composite | Macro Acc | Row Exact | Claim Status | Risk F1 | Image F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| champion | 20 | 0.780 | 0.775 | 0.300 | 0.800 | 0.706 | 0.895 |

## Per-Field Accuracy (Latest Strategy)

| Field | Accuracy |
|---|---:|
| evidence_standard_met | 0.950 |
| issue_type | 0.750 |
| object_part | 0.700 |
| claim_status | 0.800 |
| valid_image | 0.850 |
| severity | 0.600 |
| risk_flags (F1) | 0.706 |
| supporting_image_ids (F1) | 0.895 |

## Claim Status Confusion Matrix

| Actual \ Predicted | supported | contradicted | not_enough_information |
|---|---:|---:|---:|
| supported | 11 | 2 | 0 |
| contradicted | 1 | 3 | 1 |
| not_enough_information | 0 | 0 | 2 |

## Error Analysis (15 rows with mismatches)

- Row 3 (user_002, car): claim_status, valid_image, severity, risk_flags, supporting_image_ids
- Row 5 (user_007, car): issue_type
- Row 6 (user_005, car): issue_type, object_part, severity, risk_flags, supporting_image_ids
- Row 8 (user_003, car): object_part
- Row 9 (user_008, car): evidence_standard_met, issue_type, object_part, claim_status, valid_image, severity, risk_flags, supporting_image_ids
- Row 12 (user_011, laptop): severity
- Row 13 (user_012, laptop): severity
- Row 14 (user_018, laptop): issue_type, severity
- Row 15 (user_020, laptop): issue_type, claim_status, severity, risk_flags
- Row 16 (user_015, package): object_part

## Operational Analysis

- **Sample set**: 20 claims and 29 images; 20 model calls (one multimodal call per claim).
- **Full test set**: 44 claims and 85 images; 44 model calls.
- **Total for complete submission**: 64 calls across sample + test.
- **Token estimate**: ~1,500 text input + 350 output tokens per claim. Image tokens dominate (~85 tokens per image tile at high detail).
- **Cost at GPT-4o pricing** ($2.50/M input, $10/M output): ~$0.30 text + ~$1-2 image = **~$1.50-2.50 total** for both sample + test.
- **Cost at GPT-4o-mini pricing** ($0.15/M input, $0.60/M output): ~$0.02 text + ~$0.20-0.40 image = **~$0.25-0.50 total**.
- **Rate limits**: 4 workers by default, exponential backoff with jitter, 4 retries, 180-second timeout.
- **Caching**: SHA-256 keys include all row fields, image bytes, prompt version, strategy, and model. Re-runs are free.
- **Batching**: All images per claim sent together; no second synthesis call needed.
- **Adaptive detail**: Auto mode sends high detail for large images, low for small. Saves ~15-20% on image tokens.
- **Measured runtime**: 0.0 seconds for this evaluation run.

## Architecture

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  Pre-Processing   │───▶│   Model Call      │───▶│  Post-Processing │
│  (Zero API cost)  │    │  (1 call/claim)   │    │  (25+ rules)     │
│                   │    │                   │    │                   │
│ • Claim extraction│    │ • Strict JSON     │    │ • Flag injection  │
│ • Injection detect│    │ • Confidence score│    │ • Severity fix    │
│ • Pressure detect │    │ • Per-image obs   │    │ • Status override │
│ • Part/issue hints│    │ • Evidence check  │    │ • History merge   │
│ • Severity hints  │    │ • Risk flags      │    │ • Canonical order │
└──────────────────┘    └──────────────────┘    └──────────────────┘
```

## Prompt Strategy

The **champion** strategy is the competition-tuned default. It includes:
- 8-step forensic protocol with anti-hallucination checks
- 10 calibration examples tuned to sample_claims.csv patterns
- Confidence scoring (0-100) for post-processing decisions
- Explicit severity rating definitions with examples
- Comprehensive risk flag documentation with decision rules
