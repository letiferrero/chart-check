
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    hamming_loss,
    matthews_corrcoef,
    brier_score_loss
)

def evaluate_frozen_predictions(
    targets,
    probabilities,
    categories,
    threshold=0.5
):
    """
    Evaluation definitions adapted from the original
    Sequential evaluation addendum.

    No model inference or threshold optimization.
    """

    targets = np.asarray(targets)
    scores = np.asarray(probabilities)

    n = len(targets)

    assert targets.shape == scores.shape == (n, 13)
    assert len(categories) == 12
    assert threshold == 0.5

    assert np.isin(targets, [0, 1]).all()
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()

    truth = targets[:, 1:].astype(bool)
    pos = targets[:, 0] == 1

    bp = scores[:, 0] >= threshold
    cp = scores[:, 1:] >= threshold

    pipe = cp & bp[:, None]

    assert np.array_equal(
        pos,
        truth.any(axis=1)
    )

    # Binary metrics

    pr, re, ff, _ = precision_recall_fscore_support(
        pos,
        bp,
        labels=[0, 1],
        zero_division=0
    )

    binary = {
        "images": int(n),
        "misleading_images": int(pos.sum()),
        "clean_images": int((~pos).sum()),

        "accuracy": float(
            accuracy_score(pos, bp)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(pos, bp)
        ),

        "precision": float(pr[1]),
        "recall": float(re[1]),
        "specificity": float(re[0]),

        "positive_f1": float(ff[1]),
        "negative_f1": float(ff[0]),

        "macro_f1": float(ff.mean()),
        "macro_precision": float(pr.mean()),
        "macro_recall": float(re.mean()),

        "roc_auc": (
            float(roc_auc_score(pos, scores[:, 0]))
            if 0 < pos.sum() < n else None
        ),

        "average_precision": (
            float(
                average_precision_score(
                    pos, scores[:, 0]
                )
            )
            if pos.sum() > 0 else None
        ),

        "matthews_correlation_coefficient": float(
            matthews_corrcoef(pos, bp)
        ),

        "brier_score": float(
            brier_score_loss(pos, scores[:, 0])
        ),

        "confusion_matrix": confusion_matrix(
            pos,
            bp,
            labels=[0, 1]
        ).tolist()
    }

    views = {}
    per_category = []

    # Conditional and pipeline views

    for name, yt, yp, sc in [

        (
            "conditional",
            truth[pos],
            cp[pos],
            scores[pos, 1:]
        ),

        (
            "pipeline",
            truth,
            pipe,
            scores[:, 1:] * bp[:, None]
        )
    ]:

        assert len(yt) > 0

        g = {"images": int(len(yt))}

        for avg in [
            "macro",
            "micro",
            "weighted",
            "samples"
        ]:

            pp, rr, f, _ = (
                precision_recall_fscore_support(
                    yt,
                    yp,
                    average=avg,
                    zero_division=0
                )
            )

            g.update({
                avg + "_precision": float(pp),
                avg + "_recall": float(rr),
                avg + "_f1": float(f)
            })

        g.update({

            "exact_match_accuracy": float(
                accuracy_score(yt, yp)
            ),

            "hamming_loss": float(
                hamming_loss(yt, yp)
            ),

            "true_positive_labels": int(
                yt.sum()
            ),

            "predicted_positive_labels": int(
                yp.sum()
            ),

            "empty_prediction_count": int(
                (yp.sum(axis=1) == 0).sum()
            ),

            "empty_prediction_rate": float(
                (yp.sum(axis=1) == 0).mean()
            )
        })

        pp, rr, f, support = (
            precision_recall_fscore_support(
                yt,
                yp,
                average=None,
                zero_division=0
            )
        )

        aps = []
        aucs = []

        for j, category in enumerate(categories):

            ap = (

                float(
                    average_precision_score(
                        yt[:, j],
                        sc[:, j]
                    )
                )

                if support[j] > 0 else None
            )

            auc = (

                float(
                    roc_auc_score(
                        yt[:, j],
                        sc[:, j]
                    )
                )

                if 0 < support[j] < len(yt)
                else None
            )

            aps.append(ap)
            aucs.append(auc)

            per_category.append({

                "view": name,
                "category_index": j,
                "category": str(category),

                "support": int(support[j]),

                "predicted_support": int(
                    yp[:, j].sum()
                ),

                "precision": float(pp[j]),
                "recall": float(rr[j]),
                "f1": float(f[j]),

                "AP": ap,
                "ROC_AUC": auc
            })

        for key, values in [
            ("AP", aps),
            ("ROC_AUC", aucs)
        ]:

            valid = [
                x for x in values
                if x is not None
            ]

            g["macro_" + key] = (
                float(np.mean(valid))
                if valid else None
            )

            g[key + "_evaluable_categories"] = (
                len(valid)
            )

        g["zero_f1_categories"] = int(
            (f == 0).sum()
        )

        g["categories_ever_predicted"] = int(
            (yp.sum(axis=0) > 0).sum()
        )

        views[name] = g

    # Ranking metrics: original addendum implementation

    rank = np.argsort(
        -scores[:, 1:],
        axis=1,
        kind="stable"
    )

    ranked = np.take_along_axis(
        truth,
        rank,
        axis=1
    )

    recovered = ranked[:, :2].sum(axis=1)

    two = pos & (truth.sum(axis=1) == 2)

    ranks = []

    for view, gate in [

        ("conditional", np.ones(n, bool)),

        ("pipeline", bp)
    ]:

        for metric, values, eligible, mult in [

            (
                "hit1",
                ranked[:, 0],
                pos,
                1
            ),

            (
                "hit2_any_two_labels",
                recovered > 0,
                two,
                1
            ),

            (
                "both_at2_two_labels",
                recovered == 2,
                two,
                1
            ),

            (
                "recall_at2_two_labels",
                recovered,
                two,
                2
            )
        ]:

            numerator = int(
                (values * gate)[eligible].sum()
            )

            count = int(eligible.sum())
            denominator = count * mult

            rate = (
                numerator / denominator
                if denominator else None
            )

            ranks.append({

                "view": view,
                "metric": metric,

                "numerator": numerator,
                "eligible_images": count,
                "denominator": denominator,
                "rate": rate
            })

    return {

        "binary": binary,

        "category_views": views,

        "per_category": per_category,

        "ranking": ranks
    }
