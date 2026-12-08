"""Separate binary, conditional multilabel and gated pipeline evaluation."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                            f1_score, roc_auc_score, average_precision_score, confusion_matrix)


def binary_metrics(targets, probabilities):
    predictions = probabilities >= 0.5
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=[0, 1], zero_division=0)
    both = len(np.unique(targets)) == 2
    return {
        'accuracy': float(accuracy_score(targets, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(targets, predictions)),
        'macro_f1': float(f1.mean()), 'positive_f1': float(f1[1]),
        'positive_precision': float(precision[1]), 'positive_recall': float(recall[1]),
        'roc_auc': float(roc_auc_score(targets, probabilities)) if both else None,
        'pr_auc_average_precision': float(average_precision_score(targets, probabilities)) if both else None,
        'confusion_matrix': confusion_matrix(targets, predictions, labels=[0, 1]).tolist(),
        'per_class': [{'label': k, 'precision': float(precision[k]), 'recall': float(recall[k]),
                       'f1': float(f1[k]), 'support': int(support[k])} for k in [0, 1]],
    }


def multilabel_metrics(targets, probabilities, classes, predictions=None, binary_gate=None):
    """Ranking uses true misleading images; an optional gate counts binary misses as failures."""
    targets = np.asarray(targets, dtype=np.int8)
    if predictions is None:
        predictions = probabilities >= 0.5
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, average=None, zero_division=0)
    rows = []
    for k, label in enumerate(classes):
        available = len(np.unique(targets[:, k])) == 2
        rows.append({'category': label, 'precision': float(precision[k]), 'recall': float(recall[k]),
                     'f1': float(f1[k]), 'support': int(support[k]),
                     'predicted_positives': int(predictions[:, k].sum()),
                     'roc_auc': float(roc_auc_score(targets[:, k], probabilities[:, k])) if available else None,
                     'average_precision': float(average_precision_score(targets[:, k], probabilities[:, k])) if available else None})
    counts = targets.sum(axis=1)
    positive = counts > 0
    # Ranking all 12 labels does not let predicting many labels inflate Hit@1.
    ranked = np.argsort(-probabilities, axis=1, kind='stable')[:, :2]
    ranked_truth = np.take_along_axis(targets, ranked, axis=1)
    gate = np.ones(len(targets), dtype=bool) if binary_gate is None else np.asarray(binary_gate, dtype=bool)
    def mean_on(values, mask):
        return float(np.mean(values[mask])) if mask.any() else None
    result = {
        'macro_f1_all_12': float(f1.mean()),
        'macro_precision_all_12': float(precision.mean()), 'macro_recall_all_12': float(recall.mean()),
        'micro_f1': float(f1_score(targets, predictions, average='micro', zero_division=0)),
        'subset_accuracy_exact_match': float(accuracy_score(targets, predictions)),
        'per_label_accuracy': float(np.mean(targets == predictions)),
        'hit_at_1': mean_on((ranked_truth[:, 0] > 0) & gate, positive),
        'hit_at_1_on_single_label': mean_on((ranked_truth[:, 0] > 0) & gate, counts == 1),
        'hit_at_1_on_exactly_two_labels': mean_on((ranked_truth[:, 0] > 0) & gate, counts == 2),
        'hit_at_2_any_on_exactly_two_labels': mean_on((ranked_truth.sum(axis=1) > 0) & gate, counts == 2),
        'hit_at_2_any_on_at_least_two_labels': mean_on((ranked_truth.sum(axis=1) > 0) & gate, counts >= 2),
        'both_correct_at_2_on_exactly_two_labels': mean_on((ranked_truth.sum(axis=1) == 2) & gate, counts == 2),
        'recall_at_2_on_at_least_two_labels': mean_on(ranked_truth.sum(axis=1) / np.maximum(counts, 1) * gate, counts >= 2),
        'misleading_images': int(positive.sum()), 'images_with_at_least_two_labels': int((counts >= 2).sum()),
        'images_with_exactly_two_labels': int((counts == 2).sum()), 'per_category': rows,
    }
    valid_auc = [r['roc_auc'] for r in rows if r['roc_auc'] is not None]
    result['macro_roc_auc_available_categories'] = float(np.mean(valid_auc)) if valid_auc else None
    result['roc_auc_categories_available'] = len(valid_auc)
    return result


def evaluate(targets, logits_probabilities, classes):
    binary = targets[:, 0].astype(int)
    categories = targets[:, 1:].astype(int)
    p_binary, p_categories = logits_probabilities[:, 0], logits_probabilities[:, 1:]
    positive = binary == 1
    gated = (p_categories >= 0.5) & (p_binary[:, None] >= 0.5)
    return {
        'binary': binary_metrics(binary, p_binary),
        'categories_on_true_misleading': multilabel_metrics(categories[positive], p_categories[positive], classes),
        'whole_pipeline': multilabel_metrics(categories, p_categories * p_binary[:, None], classes, predictions=gated, binary_gate=p_binary >= 0.5),
    }
