"""Подготовить локальные входы для ноутбуков курса."""

import argparse
import csv
from hashlib import sha256
import shutil
import stat
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

text_archive = partial(hf_hub_download, "Monyzik/framework-coursework-text", repo_type="dataset",
                       revision="450c1d6ab01dc0074b5f82eacee944fcb1f2fb58", token=False)
FASHION_REPO = "Monyzik/fashion-dataset"
FASHION_REVISION = "training-ready-2026-12-13"


def save(source, target, refresh=False):
    if not refresh and target.is_file() and target.stat().st_size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        with temporary.open("wb") as output:
            shutil.copyfileobj(source, output)
        temporary.replace(target)


def unpack(bundle, target, prefix="", required=None, refresh=False):
    target = target.resolve()
    with ZipFile(bundle) as archive:
        if required and required not in archive.namelist():
            raise ValueError(f"В архиве {Path(bundle).name} отсутствует {required}.")
        for entry in archive.infolist():
            if entry.is_dir() or not entry.filename.startswith(prefix):
                continue
            name = PurePosixPath(entry.filename)
            output = target / entry.filename.removeprefix(prefix)
            if (name.is_absolute() or ".." in name.parts or "\\" in str(name) or ":" in str(name)
                    or stat.S_ISLNK(entry.external_attr >> 16) or not output.resolve().is_relative_to(target)):
                raise ValueError(f"Недопустимый путь в архиве: {entry.filename}")
            with archive.open(entry) as source:
                save(source, output, refresh)


def import_images(table, folder, target):
    with table.open(encoding="utf-8-sig", newline="") as stream:
        ids = {row["ImageId"] for row in csv.DictReader(stream)}
    images = {path.stem: path for path in folder.rglob("*")
              if path.suffix.lower() in {".jpg", ".jpeg"} and path.is_file() and path.stem in ids}
    existing = {path.stem for path in target.rglob("*.jpg") if path.is_file() and path.stat().st_size}
    if missing := ids - images.keys() - existing:
        raise FileNotFoundError(f"В {folder} не найдено {len(missing)} нужных JPEG, например {min(missing)}.")
    for image in sorted(ids - existing):
        with images[image].open("rb") as source:
            save(source, target / f"{image}.jpg")


def import_annotations(source, release):
    with (release / "mask_index.csv").open(newline="") as stream:
        index = list(csv.DictReader(stream))
    wanted = {r["ImageId"] for r in index}
    csv.field_size_limit(32_000_000)
    selected = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        for row in reader:
            if row[0] in wanted:
                selected[sha256(chr(0).join(row).encode()).hexdigest()] = row
    with TemporaryDirectory(dir=release) as folder:
        result = Path(folder) / "annotations.csv"
        with result.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(selected[r["source_row_sha256"]] for r in index)
        result.replace(release / "annotations.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("text", "fashion"))
    parser.add_argument("--kaggle-train", type=Path, help="локальная папка JPEG из Kaggle train")
    parser.add_argument("--kaggle-annotations", type=Path, help="исходный train.csv, если он лежит отдельно от папки train")
    parser.add_argument("--manual-images", type=Path, help="локальная папка JPEG ручной коллекции")
    parser.add_argument("--synthetic-archive", type=Path, help="локальный ZIP с синтетикой Fashion")
    parser.add_argument("--from-hub", action="store_true", help="скачать синтетические сцены и фото H из учебного релиза")
    parser.add_argument("--fashion-revision", default=FASHION_REVISION,
                        help="ревизия Fashion на Hugging Face, по умолчанию %(default)s")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.dataset == "text":
        for name in ("text_annotation_submission_2026-11-18.zip", "text_coursework_datasets.zip"):
            unpack(text_archive(name), root / "data", "data/")
        print("Готово: data/ruspellgold/ и data/manual_habr/.")
        return

    fashion_file = partial(hf_hub_download, FASHION_REPO, repo_type="dataset",
                           revision=args.fashion_revision, token=False)
    release, fashion = root / "data/fashion-4.1.0", root / "data/fashion-people"
    unpack(fashion_file("training/real-index.zip"), release, refresh=True)
    source = args.kaggle_annotations or (args.kaggle_train.parent / "train.csv" if args.kaggle_train else None)
    if source:
        import_annotations(source, release)
    if args.synthetic_archive or args.from_hub:
        archive = args.synthetic_archive or fashion_file("training/fashion-people.zip")
        unpack(archive, fashion, required="quality/split_review.json", refresh=True)
    for name in ("pilot-final.csv", "agreement_by_image.csv", "corrections.json"):
        target = release / "manual" / name
        with Path(fashion_file(f"manual/pilot/{name}")).open("rb") as source:
            save(source, target, refresh=True)
    if args.kaggle_train:
        import_images(release / "image_manifest.csv", args.kaggle_train, release / "images")
    if args.manual_images:
        import_images(release / "manual/pilot-final.csv", args.manual_images, release / "manual/images")
    elif args.synthetic_archive or args.from_hub:
        with TemporaryDirectory() as directory:
            unpack(fashion_file("training/yolo26-seg.zip"), Path(directory), "images/H/")
            import_images(release / "manual/pilot-final.csv", Path(directory), release / "manual/images")
    print(f"Fashion {args.fashion_revision}: таблицы в data/fashion-4.1.0/, учебный набор в data/fashion-people/.")


if __name__ == "__main__":
    main()
