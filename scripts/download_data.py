import argparse
import json
import shutil
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

FASHION_REVISION = '4b3e23d4c0a7efe634b410bacbb44624871d314f'
FASHION_VERSION = '4.0.0'


def download_text(root: Path) -> Path:
    path = root / 'data/raw/ruspellgold/test.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0:
        print('RuSpellGold уже скачан.')
        return path

    downloaded = hf_hub_download(
        repo_id='RussianNLP/RuSpellGold',
        filename='data/complete_test/test.json',
        repo_type='dataset',
        revision='8b6694e45ac9222bc705ee4af9d6367ac083ff5c',
        local_dir=path.parent / '.hf',
        token=False,
    )
    temporary = path.with_suffix('.jsonl.tmp')
    try:
        shutil.copyfile(downloaded, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print('RuSpellGold скачан.')
    return path


def download_fashion(root: Path) -> None:
    import hashlib
    import re

    raw = root / 'data/raw/imaterialist'
    processed = root / 'data/processed'
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    metadata_files = {
        'label_descriptions.json': raw / 'label_descriptions.json',
        'annotations.csv': processed / 'selected_annotations.csv',
        'image_manifest.csv': processed / 'image_manifest.csv',
        'classes.json': processed / 'classes.json',
        'dataset_info.json': processed / 'dataset_info.json',
        'excluded_annotations.csv': processed / 'excluded_annotations.csv',
        'removed_images.csv': processed / 'removed_images.csv',
        'review_pending.csv': processed / 'review_pending.csv',
    }
    old_manifest = None
    if metadata_files['image_manifest.csv'].is_file():
        old_manifest = pd.read_csv(metadata_files['image_manifest.csv'], dtype={'ImageId': str})
    old_ids = set(old_manifest['ImageId']) if old_manifest is not None else set()
    images_ready = bool(old_ids) and old_manifest['ImageId'].is_unique and all(
        (raw / 'train' / f'{iid}.jpg').is_file()
        and (raw / 'train' / f'{iid}.jpg').stat().st_size > 0 for iid in old_ids
    )
    ready = images_ready and all(p.is_file() and p.stat().st_size for p in metadata_files.values())
    if ready:
        info = json.loads(metadata_files['dataset_info.json'].read_text())
        ready = info.get('version') == FASHION_VERSION and len(old_ids) == info.get('images')
    if ready:
        print('Очищенные фотографии и аннотации уже скачаны.')
        print('Готово фотографий:', len(old_ids))
        return

    def get_archive(filename: str):
        return hf_hub_download(
            repo_id='Monyzik/fashion-4000', filename=filename, repo_type='dataset',
            revision=FASHION_REVISION, local_dir=raw / '.hf', token=False,
        )

    archive_path = get_archive('fashion-4000-metadata.zip' if images_ready else 'fashion-4000.zip')
    with zipfile.ZipFile(archive_path) as archive:
        payloads = {name: archive.read('fashion-4000/' + name) for name in metadata_files}
        info = json.loads(payloads['dataset_info.json'])
        if info.get('version') != FASHION_VERSION:
            raise ValueError('В архиве найдена другая версия аннотаций. Данные не изменены.')
        manifest = pd.read_csv(BytesIO(payloads['image_manifest.csv']), dtype={'ImageId': str})
        if manifest.empty or len(manifest) != info['images'] or not manifest['ImageId'].is_unique:
            raise ValueError('Количество фото в манифесте не совпало с dataset_info.json.')
        new_ids = set(manifest['ImageId'])
        if not all(re.fullmatch(r'[0-9a-f]{32}', iid) for iid in new_ids | old_ids):
            raise ValueError('Некорректные идентификаторы фото.')
        checksums = {}
        if 'fashion-4000/SHA256SUMS.txt' in archive.namelist():
            for line in archive.read('fashion-4000/SHA256SUMS.txt').decode().splitlines():
                digest, name = line.split('  ', 1)
                checksums[name] = digest
            for name, payload in payloads.items():
                if name in checksums and hashlib.sha256(payload).hexdigest() != checksums[name]:
                    raise ValueError(f'Контрольная сумма метаданных не совпала: {name}')

    def file_hash(path: Path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    def image_ok(iid):
        path = raw / 'train' / f'{iid}.jpg'
        expected = checksums.get(f'images/{iid}.jpg')
        return path.is_file() and path.stat().st_size > 0 and (not expected or file_hash(path) == expected)

    missing = [iid for iid in new_ids if not image_ok(iid)]
    if missing:
        with zipfile.ZipFile(archive_path) as probe:
            has_images = f'fashion-4000/images/{missing[0]}.jpg' in probe.namelist()
        if not has_images:
            archive_path = get_archive('fashion-4000.zip')
        with zipfile.ZipFile(archive_path) as archive:
            for number, iid in enumerate(missing, 1):
                target = raw / 'train' / f'{iid}.jpg'
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = archive.read(f'fashion-4000/images/{iid}.jpg')
                expected = checksums.get(f'images/{iid}.jpg')
                if not payload or (expected and hashlib.sha256(payload).hexdigest() != expected):
                    raise ValueError(f'Контрольная сумма фото не совпала: {iid}')
                temporary = target.with_suffix('.jpg.tmp')
                temporary.write_bytes(payload)
                temporary.replace(target)
                if number % 1000 == 0:
                    print('Подготовлено фото:', number)
    # All downloads and checks complete before replacing active metadata or moving photographs.
    backup = processed / 'backups/before_no_sweatshirts'
    backup.mkdir(parents=True, exist_ok=True)
    for target in metadata_files.values():
        if target.is_file() and not (backup / target.name).exists():
            shutil.copy2(target, backup / target.name)
    removals = old_ids - new_ids
    for iid in removals:
        source = raw / 'train' / f'{iid}.jpg'
        target = backup / 'images' / source.name
        if source.exists() and target.exists():
            raise FileExistsError(f'Резервная копия фото уже существует: {target}')
    metadata_files['dataset_info.json'].unlink(missing_ok=True)
    for name, target in metadata_files.items():
        if name in {'image_manifest.csv', 'dataset_info.json'}:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + '.tmp')
        temporary.write_bytes(payloads[name])
        temporary.replace(target)
    manifest['file_name'] = 'train/' + manifest['ImageId'] + '.jpg'
    temporary = processed / 'image_manifest.csv.tmp'
    manifest.to_csv(temporary, index=False)
    temporary.replace(metadata_files['image_manifest.csv'])
    for iid in sorted(removals):
        source = raw / 'train' / f'{iid}.jpg'
        if source.is_file():
            target = backup / 'images' / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
    temporary = processed / 'dataset_info.json.tmp'
    temporary.write_bytes(payloads['dataset_info.json'])
    temporary.replace(metadata_files['dataset_info.json'])
    print('Готово фотографий:', len(manifest))
    print('Убрано из активной папки фото без целевых объектов:', len(removals))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['text', 'fashion'])
    parser.add_argument('--kaggle-train-csv', type=Path, help='Оригинальный train.csv конкурса iMaterialist 2020.')
    parser.add_argument('--kaggle-images-dir', type=Path, help='Каталог с оригинальными Kaggle JPG в подпапке train/.')
    parser.add_argument('--download-kaggle', action='store_true', help='Докачать отдельные JPG через настроенный Kaggle CLI.')
    parser.add_argument('--balance-cached-kaggle', action='store_true',
                        help='Собрать сбалансированную выборку из базы и готовых JPG без загрузки.')
    args = parser.parse_args()
    if (args.kaggle_images_dir or args.download_kaggle or args.balance_cached_kaggle) and not args.kaggle_train_csv:
        parser.error('Для Kaggle нужен --kaggle-train-csv.')
    if args.download_kaggle and args.balance_cached_kaggle:
        parser.error('Режим --balance-cached-kaggle работает только с локальными фото.')
    if args.kaggle_train_csv and args.dataset != 'fashion':
        parser.error('Параметры Kaggle поддерживаются только для fashion.')
    root = Path(__file__).resolve().parents[1]
    if args.dataset == 'text':
        download_text(root)
    else:
        download_fashion(root)
        if args.kaggle_train_csv:
            from enrich_fashion_kaggle import build

            images_dir = args.kaggle_images_dir or root / 'data/raw/imaterialist/.kaggle'
            print(build(root, args.kaggle_train_csv, images_dir, args.download_kaggle, args.balance_cached_kaggle))


if __name__ == '__main__':
    main()
