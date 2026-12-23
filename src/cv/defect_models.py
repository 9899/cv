"""Признаки OpenCV, линейный классификатор и компактная CNN для KolektorSDD."""
from copy import deepcopy
from time import perf_counter

import cv2 as cv
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .defect_data import SIZE

EPOCHS = 16
BATCH_SIZE = 8
LEARNING_RATE = 0.001
C_VALUES = (0.01, 0.05, 0.2, 1.0, 5.0)
HOG = cv.HOGDescriptor(SIZE, (16, 16), (8, 8), (8, 8), 9)


def hog_features(image):
    return HOG.compute(np.ascontiguousarray(image)).ravel()


def fit_classical(train, y_train, validation, y_validation):
    start = perf_counter()
    x_train = np.stack([hog_features(image) for image in train])
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_validation = scaler.transform(np.stack([hog_features(image) for image in validation]))
    best_ap = -1.0
    trials = []
    for c in C_VALUES:
        model = LinearSVC(C=c, class_weight="balanced", max_iter=5000, dual="auto", random_state=42)
        model.fit(x_train, y_train)
        ap = float(average_precision_score(y_validation, model.decision_function(x_validation)))
        trials.append({"C": c, "validation_ap": ap})
        if ap > best_ap:
            best_ap = ap
            best = {"C": c, "mean": scaler.mean_, "scale": scaler.scale_,
                    "weights": model.coef_[0], "bias": model.intercept_[0]}
    return best, trials, perf_counter() - start


def classical_scores(images, state):
    features = np.stack([hog_features(image) for image in images])
    return ((features - state["mean"]) / state["scale"]) @ state["weights"] + state["bias"]


class DefectCNN(nn.Module):
    """Общая карта признаков, оценка кадра и карта дефекта."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 12, 5, stride=2, padding=2), nn.BatchNorm2d(12), nn.ReLU()
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.mask = nn.Sequential(
            nn.Conv2d(44, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 1)
        )
        self.classifier = nn.Linear(64, 1)

    def forward(self, image):
        fine = self.stem(image)
        deep = self.encoder(fine)
        pooled = torch.cat((deep.mean((2, 3)), deep.amax((2, 3))), dim=1)
        classification = self.classifier(pooled).squeeze(1)
        up = F.interpolate(deep, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        mask = self.mask(torch.cat((fine, up), dim=1))
        return classification, F.interpolate(
            mask, size=image.shape[-2:], mode="bilinear", align_corners=False
        )


def loader(images, labels, masks, shuffle=False):
    data = TensorDataset(torch.from_numpy(images[:, None]), torch.from_numpy(labels),
                         torch.from_numpy(masks[:, None]))
    return DataLoader(data, batch_size=BATCH_SIZE, shuffle=shuffle)


def run_epoch(model, batches, class_weight, pixel_weight, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    collected_scores = []
    collected_labels = []
    with torch.set_grad_enabled(training):
        for image, label, mask in batches:
            image, label, mask = image.float() / 255, label.float(), mask.float()
            if training:
                if torch.rand(()) < 0.5:
                    image, mask = image.flip((-1,)), mask.flip((-1,))
                if torch.rand(()) < 0.5:
                    image, mask = image.flip((-2,)), mask.flip((-2,))
                image = (image + torch.empty((len(image), 1, 1, 1)).uniform_(-0.06, 0.06)).clamp(0, 1)
                optimizer.zero_grad(set_to_none=True)
            logits, mask_logits = model(image)
            classification = F.binary_cross_entropy_with_logits(logits, label, pos_weight=class_weight)
            pixels = F.binary_cross_entropy_with_logits(mask_logits, mask, pos_weight=pixel_weight)
            probability = mask_logits.sigmoid()
            dice_loss = 1 - (2 * (probability * mask).sum() + 1) / (probability.sum() + mask.sum() + 1)
            loss = classification + 0.7 * pixels + 0.5 * dice_loss
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(image)
            collected_scores.extend(logits.detach().sigmoid().tolist())
            collected_labels.extend(label.tolist())
    return float(total / len(batches.dataset)), float(average_precision_score(collected_labels, collected_scores))


def fit_cnn(train, y_train, mask_train, validation, y_validation, mask_validation, seed):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = DefectCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    class_weight = torch.tensor(float((y_train == 0).sum() / y_train.sum()))
    pixel_weight = torch.tensor(float(min(60, (mask_train.size - mask_train.sum()) / mask_train.sum())))
    training = loader(train, y_train, mask_train, shuffle=True)
    validating = loader(validation, y_validation, mask_validation)
    history = []
    best_ap = -1.0
    start = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_ap = run_epoch(model, training, class_weight, pixel_weight, optimizer)
        validation_loss, validation_ap = run_epoch(model, validating, class_weight, pixel_weight)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_ap=train_ap,
                            validation_loss=validation_loss, validation_ap=validation_ap))
        print(f"Эпоха {epoch:2d}   train loss {train_loss:.4f}   validation loss {validation_loss:.4f}   "
              f"train AP {train_ap:.3f}   validation AP {validation_ap:.3f}", flush=True)
        if validation_ap > best_ap:
            best_ap = validation_ap
            best = {"state_dict": deepcopy(model.state_dict()), "epoch": epoch}
    model.load_state_dict(best["state_dict"])
    return model.eval(), best, history, perf_counter() - start


@torch.inference_mode()
def cnn_outputs(model, images):
    scores = []
    maps = []
    for part in np.array_split(images, (len(images) + BATCH_SIZE - 1) // BATCH_SIZE):
        logits, mask_logits = model(torch.from_numpy(part[:, None]).float() / 255)
        scores.append(logits.sigmoid().numpy())
        maps.append(mask_logits[:, 0].sigmoid().numpy())
    return np.concatenate(scores), np.concatenate(maps)
