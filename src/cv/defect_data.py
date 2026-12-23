"""Подготовка кадров и проверка разбиения KolektorSDD."""
import argparse
import csv
import hashlib
from collections import Counter
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from PIL import Image

SOURCE_SHA256 = "65dc621693418585de9c4467d1340ea7958a6181816f0dc2883a1e8b61f9d4dc"
SIZE = (160, 400)  # width, height
SEED = 42
SPLITS = ("train", "validation", "test")
DUPLICATE_GROUPS = {"kos26": "kos01", "kos34": "kos27"}
FIELDS = ("path", "label", "group_id", "split", "mask_path")


def read_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def read_split(root):
    with (root / "data/split.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def jpeg_members(archive):
    for name in sorted(archive.namelist()):
        path = PurePosixPath(name)
        if (len(path.parts) == 2 and path.parent.name in {f"kos{i:02d}" for i in range(1, 51)}
                and path.name in {f"Part{i}.jpg" for i in range(8)}):
            yield path


def prepare(root, source):
    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("SHA-256 файла отличается от официального архива с точными масками.")
    groups = sorted({f"kos{i:02d}" for i in range(1, 51)} - DUPLICATE_GROUPS.keys())
    shuffled = np.random.default_rng(SEED).permutation(groups)
    assignments = {str(group): split for split, part in zip(
        SPLITS, np.split(shuffled, [30, 39])
    ) for group in part}

    rows = []
    with ZipFile(source) as archive:
        for path in jpeg_members(archive):
            canonical = DUPLICATE_GROUPS.get(path.parent.name)
            if canonical:
                if archive.read(path.as_posix()) != archive.read(f"{canonical}/{path.name}"):
                    raise ValueError(f"Файлы предполагаемого дубля различаются: {path}")
                continue
            with Image.open(BytesIO(archive.read(path.as_posix()))) as image:
                gray = np.asarray(image.convert("L"))
            mask_name = path.with_name(path.stem + "_label.bmp")
            with Image.open(BytesIO(archive.read(mask_name.as_posix()))) as image:
                mask = np.asarray(image.convert("L")) > 0
            if gray.shape != mask.shape:
                raise ValueError(f"Маска и снимок разного размера: {path}")

            photo = cv.resize(gray, SIZE, interpolation=cv.INTER_AREA)
            reduced_mask = cv.resize(mask.astype(np.float32), SIZE, interpolation=cv.INTER_AREA) > 0
            image_path = Path("data/raw/kolektor") / path.with_suffix(".png")
            mask_path = Path("data/labels/kolektor") / image_path.relative_to("data/raw/kolektor")
            for destination, array in ((image_path, photo), (mask_path, reduced_mask.astype(np.uint8) * 255)):
                target = root / destination
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(array).save(target)
            rows.append(dict(path=image_path.as_posix(), label=int(mask.any()), group_id=path.parent.name,
                             split=assignments[path.parent.name], mask_path=mask_path.as_posix()))

    validate_split(root, rows)
    with (root / "data/split.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def validate_split(root, rows):
    counts = Counter()
    groups = {}
    paths = set()
    hashes = {}
    for row in rows:
        photo_path = root / row["path"]
        mask_path = root / row["mask_path"]
        group, split, label = row["group_id"], row["split"], int(row["label"])
        if photo_path in paths or split not in SPLITS or label not in (0, 1):
            raise ValueError(f"Повтор пути или некорректная запись: {row}")
        paths.add(photo_path)
        if groups.setdefault(group, split) != split or photo_path.parent.name != group:
            raise ValueError(f"Нарушена принадлежность группы: {group}")
        digest = hashlib.sha256(photo_path.read_bytes()).digest()
        if hashes.setdefault(digest, split) != split:
            raise ValueError(f"Одинаковые изображения в разных частях: {photo_path}")
        with Image.open(photo_path) as image:
            if image.size != SIZE or image.getexif():
                raise ValueError(f"Неверный размер или остался EXIF: {photo_path}")
        if int(read_gray(mask_path).any()) != label:
            raise ValueError(f"Метка не совпадает с маской: {mask_path}")
        counts[split, label] += 1
    if len(rows) != 383 or len(groups) != 48 or sum(counts[split, 1] for split in SPLITS) != 50:
        raise ValueError("После удаления дублей ожидаются 383 кадра, 48 групп и 50 кадров с дефектом.")
    if any(not counts[split, label] for split in SPLITS for label in (0, 1)):
        raise ValueError("Каждая часть должна содержать оба класса.")
    return {
        split: {
            "images": counts[split, 0] + counts[split, 1],
            "groups": sum(part == split for part in groups.values()),
            "no_visible_defect": counts[split, 0],
            "defect": counts[split, 1],
        }
        for split in SPLITS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Официальный ZIP с точными масками")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    rows = prepare(args.root, args.archive) if args.archive else read_split(args.root)
    stats = validate_split(args.root, rows)
    for split, values in stats.items():
        print(f"{split}   групп {values['groups']}   кадров {values['images']}   с дефектом {values['defect']}")


if __name__ == "__main__":
    main()
