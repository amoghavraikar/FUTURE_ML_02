# FUTURE_ML_02 — Support Ticket Classification

## Overview
Built an NLP ticket classification and priority-tagging pipeline using `all_tickets_processed_improved_v3.csv` (47,837 IT support tickets across 8 `Topic_group` categories).

## Approach
- Validated text and topic labels, filtered to valid records, and deduplicated exact `(clean_text, Topic_group)` pairs (`47,837` rows retained).
- Split chronologically/stratified **80/20** (`9,568` test tickets) and trained a `TfidfVectorizer` (1–2 n-grams, `max_features=20000`, `sublinear_tf=True`) + `LinearSVC` (`class_weight="balanced"`) classifier.
- Assigned `Predicted_Priority` (`Medium`: 26,976, `Low`: 13,376, `High`: 7,485) using deterministic keyword and topic escalation rules because the dataset does not include ground-truth priority labels.

## Results (Test Set)
- **Accuracy:** 85.47% (8,178 / 9,568)
- **Macro F1:** 0.8583
- **Strongest F1 classes:** Purchase (0.91), Access (0.90), Storage (0.90)

![IT Support Ticket Classification Confusion Matrix](task2_confusion_matrix.png)

## Key Takeaways & Limitations
- Main confusions occur between `HR Support`, `Hardware`, and `Miscellaneous` because tickets often combine account/user context with device terms.
- `Predicted_Priority` is rule-derived rather than ML-trained on human priority labels.

## Files
- `Task2.ipynb` — Executed preprocessing, training, evaluation, and export notebook
- `task2_ticket_predictions.csv` — Predicted categories and rule-based priorities
- `task2_confusion_matrix.png` — Test-set confusion matrix
