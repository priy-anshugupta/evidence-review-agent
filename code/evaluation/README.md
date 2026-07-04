# Evaluation

`main.py` runs the same production pipeline on `dataset/sample_claims.csv`, preserves row order, and compares predictions with labels. It reports exact accuracy for categorical fields, set precision/recall/F1 for risk flags and supporting image IDs, and strict all-decision-field row accuracy.

To score an already generated CSV without API access:

```powershell
python code/evaluation/main.py --strategy final --predictions path/to/predictions.csv
```
