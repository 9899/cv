"""Обучение, оценка и запуск модели дефектов KolektorSDD."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
import torch

from .defect_data import SEED, SIZE, SPLITS, read_gray, read_split, validate_split
from .defect_models import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, DefectCNN, classical_scores, cnn_outputs,
    fit_classical, fit_cnn,
)

FPR_LIMIT = 0.10
MASK_THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)


def read_partition(root, rows, split):
    part = [row for row in rows if row["split"] == split]
    return (np.stack([read_gray(root / row["path"]) for row in part]),
            np.array([int(row["label"]) for row in part]),
            np.stack([read_gray(root / row["mask_path"]) > 0 for row in part]), part)


def validation_threshold(labels, scores):
    fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    candidates = np.flatnonzero(fpr <= FPR_LIMIT)
    i = max(candidates, key=lambda i: (recall[i], -fpr[i], thresholds[i]))
    threshold = thresholds[i] if np.isfinite(thresholds[i]) else np.nextafter(
        float(scores.max()), float("inf")
    )
    return {"threshold": float(threshold), "fpr": float(fpr[i]), "recall": float(recall[i])}


def classification_metrics(labels, scores, threshold):
    prediction = (scores >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(labels, prediction, labels=(0, 1)).ravel())
    recall = tp / (tp + fn)
    fpr = fp / (tn + fp)
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "recall": recall,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "fpr": fpr, "balanced_accuracy": (recall + 1 - fpr) / 2,
        "accuracy": float((prediction == labels).mean()),
        "ap": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def mask_metrics(prediction, truth):
    has_defect = truth.any(axis=(1, 2))
    overlap = (prediction & truth).sum(axis=(1, 2))
    union = (prediction | truth).sum(axis=(1, 2))
    return {
        "mean_iou_on_positive": float((overlap[has_defect] / union[has_defect]).mean()),
        "positive_images_with_mask_overlap": int((overlap[has_defect] > 0).sum()),
        "positive_images": int(has_defect.sum()),
        "mean_marked_fraction_on_negative": float(prediction[~has_defect].mean()),
    }


def save_predictions(path, rows, scores, threshold):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("path", "y_true", "y_pred", "score"))
        writer.writerows((row["path"], row["label"], int(score >= threshold), float(score))
                         for row, score in zip(rows, scores))


def latency_ms(images, inference):
    inference(images[:1])
    batches = []
    for _ in range(3):
        start = perf_counter()
        for image in images:
            inference(image[None])
        batches.append(1000 * (perf_counter() - start) / len(images))
    return float(np.median(batches))


def train_project(root):
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    output = root / "reports/defects"
    output.mkdir(parents=True, exist_ok=True)
    rows = read_split(root)
    counts = validate_split(root, rows)
    train, y_train, train_masks, _ = read_partition(root, rows, "train")
    validation, y_val, validation_masks, _ = read_partition(root, rows, "validation")

    classic, trials, classical_seconds = fit_classical(train, y_train, validation, y_val)
    cnn, checkpoint, history, cnn_seconds = fit_cnn(
        train, y_train, train_masks, validation, y_val, validation_masks, SEED
    )
    val_classic = classical_scores(validation, classic)
    val_cnn, val_maps = cnn_outputs(cnn, validation)
    operating = {"classic": validation_threshold(y_val, val_classic),
                 "cnn": validation_threshold(y_val, val_cnn)}
    segmentation = [
        {"threshold": threshold, **mask_metrics(
            (val_maps >= threshold) & (val_cnn >= operating["cnn"]["threshold"])[:, None, None],
            validation_masks
        )}
        for threshold in MASK_THRESHOLDS
    ]
    mask_threshold = max(segmentation, key=lambda row: (
        row["mean_iou_on_positive"], -row["mean_marked_fraction_on_negative"]
    ))["threshold"]
    np.savez_compressed(output / "linear_svm.npz", **classic, threshold=operating["classic"]["threshold"])
    checkpoint.update(threshold=operating["cnn"]["threshold"], mask_threshold=mask_threshold)
    torch.save(checkpoint, output / "defect_cnn.pt")

    # Метрики test вычисляются после фиксации эпохи, C и обоих порогов.
    test, y_test, masks, test_rows = read_partition(root, rows, "test")
    baseline = np.full(len(test), np.bincount(y_train).argmax(), dtype=float)
    scores_classic = classical_scores(test, classic)
    scores_cnn, maps = cnn_outputs(cnn, test)
    thresholds = {"majority": 0.5, "classic": operating["classic"]["threshold"],
                  "cnn": operating["cnn"]["threshold"]}
    test_score = {"majority": baseline, "classic": scores_classic, "cnn": scores_cnn}
    for model_key, scores in test_score.items():
        save_predictions(output / f"{model_key}_predictions.csv", test_rows, scores, thresholds[model_key])
    binary_maps = (maps >= mask_threshold) & (scores_cnn >= thresholds["cnn"])[:, None, None]
    np.savez_compressed(output / "test_localization.npz",
                        paths=np.array([row["path"] for row in test_rows]), masks=binary_maps)
    summary = {
        "data": counts,
        "configuration": {"seed": SEED, "size_wh": SIZE, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                          "learning_rate": LEARNING_RATE, "fpr_limit_on_validation": FPR_LIMIT,
                          "platform": f"{platform.system()} {platform.machine()}",
                          "python": platform.python_version(), "torch": str(torch.__version__),
                          "opencv": cv.__version__, "torch_threads": torch.get_num_threads()},
        "classical": {"best_C": classic["C"], "trials": trials, "fit_seconds": classical_seconds,
                      "latency_ms_per_image": latency_ms(test, lambda images: classical_scores(images, classic)),
                      "model_bytes": (output / "linear_svm.npz").stat().st_size},
        "cnn": {"best_epoch": checkpoint["epoch"], "history": history, "fit_seconds": cnn_seconds,
                "latency_ms_per_image": latency_ms(test, lambda images: cnn_outputs(cnn, images)),
                "model_bytes": (output / "defect_cnn.pt").stat().st_size,
                "parameters": sum(parameter.numel() for parameter in cnn.parameters())},
        "validation_operating_points": operating,
        "test": {key: classification_metrics(y_test, scores, thresholds[key])
                 for key, scores in test_score.items()},
        "segmentation": {"threshold": mask_threshold, "validation": segmentation,
                         "test": mask_metrics(binary_maps, masks)},
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key, result in summary["test"].items():
        print(f"{key}   найдено {result['tp']}   пропущено {result['fn']}   ложных тревог {result['fp']}")
    return summary


def inspect(root, image_path, destination):
    torch.set_num_threads(4)
    checkpoint = torch.load(root / "reports/defects/defect_cnn.pt", map_location="cpu", weights_only=True)
    model = DefectCNN().eval()
    model.load_state_dict(checkpoint["state_dict"])
    original = read_gray(image_path)
    image = cv.resize(original, SIZE, interpolation=cv.INTER_AREA)
    scores, maps = cnn_outputs(model, image[None])
    alert = bool(scores[0] >= checkpoint["threshold"])
    binary_mask = (maps[0] >= checkpoint["mask_threshold"]) & alert
    resized_mask = cv.resize(binary_mask.astype(np.uint8), original.shape[::-1],
                             interpolation=cv.INTER_NEAREST).astype(bool)
    overlay = np.repeat(original[:, :, None], 3, axis=2)
    overlay[resized_mask] = np.round(0.45 * overlay[resized_mask] + 0.55 * np.array([246, 75, 35]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay.astype(np.uint8)).save(destination)
    return {"review": alert, "model_score": float(scores[0]), "threshold": checkpoint["threshold"],
            "marked_pixel_fraction": float(binary_mask.mean()), "output": str(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    demo = commands.add_parser("inspect")
    demo.add_argument("image", type=Path)
    demo.add_argument("--out", type=Path, default=Path("reports/defects/inspection.png"))
    args = parser.parse_args()
    if args.command == "train":
        train_project(args.root)
    else:
        result = inspect(args.root, args.image, args.out)
        print(f"Оценка {result['model_score']:.3f}")
        print(f"Порог {result['threshold']:.3f}")
        print("Ручная проверка", "да" if result["review"] else "нет")
        print(result["output"])


if __name__ == "__main__":
    main()
