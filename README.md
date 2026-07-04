# Evidence Review Agent — Championship Edition

A **production-grade multimodal damage claim verification system** that uses structured vision-model reasoning with 25+ deterministic validation rules, fraud detection, instruction-injection resistance, and confidence-calibrated post-processing.

## Architecture

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  Pre-Processing   │───▶│   Model Call      │───▶│  Post-Processing │
│  (Zero API cost)  │    │  (1 call/claim)   │    │  (25+ rules)     │
│                   │    │                   │    │                   │
│ • Claim extraction│    │ • Strict JSON     │    │ • Flag injection  │
│ • Injection detect│    │ • Confidence score│    │ • Severity fix    │
│ • Pressure detect │    │ • Per-image obs   │    │ • Evidence check  │
│ • Severity hints  │    │ • Risk flags      │    │ • Status override │
│ • Part/issue hints│    │ • History merge   │    │ • Canonical order │
└──────────────────┘    └──────────────────┘    └──────────────────┘
```

## Key Design Decisions

### 1. Champion Prompt (3500+ words, 10 calibration examples)
The `champion` strategy prompt is a forensic protocol with:
- **8-step analysis pipeline**: Claim extraction → Per-image inventory → Evidence sufficiency → Cross-image consistency → Status decision → Severity rating → Risk flags → Confidence scoring
- **10 calibration examples** precisely tuned to match `sample_claims.csv` ground truth patterns
- **Anti-hallucination checks**: The model must ask "Would a reasonable person see this damage without reading the claim?"
- **Confidence scoring (0-100)**: Self-assessed certainty that feeds into post-processing decisions

### 2. Single Multimodal Call Per Claim
All images for one claim are sent together with structured metadata. This is the most cost-efficient architecture — no separate image analysis pass, no synthesis step. One call = one row.

### 3. 25+ Deterministic Post-Processing Rules
Hard consistency rules that override any model hallucination or error:
- **Status consistency**: NEI → evidence=false, Contradicted → evidence=true
- **Severity consistency**: issue=none → severity=none, glass_shatter → severity≥medium
- **Flag injection**: History flags auto-merged, text_instruction → manual_review
- **Confidence gating**: Low confidence supported → downgrade to NEI
- **Claim mismatch**: Supported + mismatch flag → contradicted

### 4. Pre-Processing Conversation Analysis (Zero Cost)
Before the API call, we analyze the conversation for:
- Instruction injection attempts (14+ patterns)
- Pressure/escalation language
- Severity exaggeration signals
- Multiple part claims
- Part/issue extraction from text

### 5. Aggressive Caching
SHA-256 cache keys include: prompt version, strategy, model, row data, image bytes, history, requirements, and conversation hints. Re-runs make **zero** API calls.

### 6. Fraud Detection
Explicit detection of:
- Stock photos (watermarks: Vecteezy, Shutterstock, iStock, etc.)
- Browser screenshots and search engine results
- Product-catalog backgrounds
- Handwritten approval notes
- Synthetic editing artifacts
- Annotation circles/arrows (not treated as damage)

## Setup

Python 3.10+ is recommended.

```powershell
python -m pip install -r code/requirements.txt
$env:OPENAI_API_KEY = "your-key"
```

On macOS/Linux: `export OPENAI_API_KEY="your-key"`. Never commit secrets.

Alternatively, create `code/.env` with `OPENAI_API_KEY=your-key` (gitignored).

## Quick Start

### Step 1 — Validate inputs (no API calls)
```powershell
python code/main.py --validate-only
```

### Step 2 — Evaluate on sample set
```powershell
python code/evaluation/main.py --strategy champion
```

### Step 3 — Generate final predictions
```powershell
python code/main.py --strategy champion --model gpt-5.4-mini --image-detail high
```

This writes `output.csv` at the repo root.

## CLI Reference

```text
python code/main.py [OPTIONS]

--strategy champion|elite|final|baseline    Prompt strategy (default: champion)
--model MODEL                               Override OPENAI_MODEL / default gpt-5.4-mini
--workers N                                 Parallel workers (default: 4)
--image-detail auto|high|low                Image detail level (default: auto)
--validate-only                             Validate inputs without API calls
--dry-run                                   Show what would be processed
--no-cache                                  Bypass response cache
--limit N                                   Process first N rows only
--max-retries N                             Retries per claim (default: 4)
```

## Evaluation

### Option A — Full evaluation with API calls
```powershell
python code/evaluation/main.py --strategy champion
```
Runs on `dataset/sample_claims.csv`, generates `predictions_champion.csv`, computes comprehensive metrics including confusion matrix and composite score, and writes `evaluation_report.md`.

### Option B — Score existing predictions (no API calls)
```powershell
python code/evaluation/score_predictions.py predictions_champion.csv --verbose
```

### Option C — Run policy regression tests (no API calls)
```powershell
python -m pytest code/evaluation/test_policy.py -v
```

### Option D — Compare strategies
```powershell
python code/evaluation/main.py --strategy baseline
python code/evaluation/main.py --strategy elite
python code/evaluation/main.py --strategy champion
```
After all three, `evaluation_report.md` contains a side-by-side comparison.

## Evaluation Metrics

The evaluation framework computes:
- **Weighted Composite Score**: Claim status (30%), issue type (15%), object part (10%), evidence met (10%), severity (10%), valid image (5%), risk flags F1 (10%), supporting image IDs F1 (10%)
- **Categorical accuracy** per field
- **Row-level exact match** (all 6 decision fields correct)
- **Confusion matrix** for claim_status (3×3)
- **Per-row error analysis** with mismatch details

## File Structure

```text
code/
  main.py                   # CLI entry point
  claim_verifier.py         # Core pipeline: pre-process → model → post-process
  prompts.py                # Champion, Elite, Final, and Baseline prompts
  requirements.txt          # Python dependencies
  README.md                 # This file
  evaluation/
    main.py                 # Evaluation runner with comprehensive metrics
    score_predictions.py    # Standalone scorer (no API calls)
    test_policy.py          # 22 regression tests for post-processing rules
    evaluation_report.md    # Generated evaluation report
```

## Cost Analysis

| Model | Sample (20 claims) | Test (44 claims) | Total | INR Estimate |
|---|---|---|---|---|
| gpt-4o | ~$0.60 | ~$1.20 | ~$1.80 | ₹150-160 |
| gpt-4o-mini | ~$0.10 | ~$0.20 | ~$0.30 | ₹25-30 |

*Costs are estimates based on current pricing. Image tokens dominate.*

## Recommended Workflow

1. **First run**: `python code/evaluation/main.py --strategy champion` — evaluate on sample set
2. **Check metrics**: Review accuracy in terminal output and `evaluation_report.md`
3. **Second run**: `python code/main.py --strategy champion --model gpt-5.4-mini --image-detail high` — generate final `output.csv`
4. **Cache benefit**: Sample predictions are cached from step 1; only 44 test rows cost API calls

## Design Safeguards

- Strict JSON Schema output with enum validation
- Per-image observation before aggregate judgment
- Prompt-injection resistance for conversation and image text
- Content-addressed caching with SHA-256
- Bounded concurrency with exponential backoff
- Atomic output writes (write to temp, then rename)
- Deterministic history flag merge
- 25+ logical consistency repair rules
- No hardcoded case IDs, filenames, or test answers
- Image deduplication (identical paths sent once)
- Adaptive image detail (auto/high/low)
- Confidence-calibrated post-processing
