"""Дополняет очищенную выборку оригинальными фото и RLE из Kaggle iMaterialist 2020."""

import csv
import hashlib
import itertools
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image


COMPETITION = 'imaterialist-fashion-2020-fgvc7'
SOURCE = f'https://www.kaggle.com/competitions/{COMPETITION}/data'
VARIANT = 'fashion_kaggle_enriched'
CACHED_VARIANT = 'fashion_kaggle_cached_balanced'
TARGET_CLASSES = {'0', '1', '6', '10'}
TOP_TYPES = {'0', '1', '2', '4', '5', '8', '9', '10', '11', '13'}
CLEAR_TOP_TYPES = {'9', '10', '11', '13'}
SHIRT_COLLARS = {'162', '163', '165', '166', '167', '168', '169', '170', '171', '172', '173'}
DOWNLOAD_BATCH_SIZE = 16
SEED = 42


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def attributes(row):
    return set(row['AttributesIds'].split(','))


def image_rank(image_id):
    return hashlib.sha256(f'{SEED}:{image_id}'.encode()).digest()


def sha256_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def candidate_groups(train_csv, excluded, top_types=TOP_TYPES):
    """Keep every mask of the selected class in each eligible photograph."""
    candidates = {'0': [], '1': []}
    with train_csv.open(newline='') as stream:
        source = csv.DictReader(stream)
        previous = ''
        for image_id, group in itertools.groupby(source, key=lambda row: row['ImageId']):
            if image_id <= previous:
                raise ValueError('Ожидался оригинальный train.csv, отсортированный по ImageId.')
            previous = image_id
            if image_id in excluded:
                continue
            rows = list(group)
            target_rows = [row for row in rows if row['ClassId'] in TARGET_CLASSES]
            classes = {row['ClassId'] for row in target_rows}
            if classes == {'0'}:
                collars = [attributes(row) & SHIRT_COLLARS for row in rows if row['ClassId'] == '28']
                if any(collars):
                    priority = not any('163' in collar for collar in collars)
                    candidates['0'].append((priority, image_rank(image_id), image_id, target_rows))
            elif classes == {'1'}:
                if all(attrs & top_types and '16' not in attrs for attrs in map(attributes, target_rows)):
                    candidates['1'].append((False, image_rank(image_id), image_id, target_rows))
    for entries in candidates.values():
        entries.sort(key=lambda candidate: candidate[:2])
    return candidates


def validate_masks(rows):
    width, height = int(rows[0]['Width']), int(rows[0]['Height'])
    masks = set()
    for row in rows:
        if (int(row['Width']), int(row['Height'])) != (width, height):
            raise ValueError(f"Маски на фото {row['ImageId']} имеют разные размеры.")
        encoded = row['EncodedPixels']
        if not encoded or encoded in masks:
            raise ValueError(f"Пустая или повторная маска на фото {row['ImageId']}.")
        masks.add(encoded)
        previous = 0
        runs = map(int, encoded.split())
        for start, count in zip(runs, runs, strict=True):
            end = start + count - 1
            if start <= previous or count < 1 or end > width * height:
                raise ValueError(f"Некорректная RLE-маска на фото {row['ImageId']}.")
            previous = end
    return width, height


def prepare_inputs(root):
    raw = root / 'data/raw/imaterialist'
    processed = root / 'data/processed'
    manual = root / 'data/manual'
    baseline = read_csv(processed / 'selected_annotations.csv')
    manifest = read_csv(processed / 'image_manifest.csv')
    excluded = {row['ImageId'] for row in manifest}
    excluded.update(row['ImageId'] for row in read_csv(processed / 'removed_images.csv'))
    excluded.update(Path(row['file_name']).stem for row in read_csv(manual / 'cleaning_review.csv'))

    photo_paths = [raw / row['file_name'] for row in manifest]
    with ThreadPoolExecutor(max_workers=12) as executor:
        hashes = set(executor.map(sha256_file, photo_paths))
    with ZipFile(manual / 'fashion_label_studio_clean.zip') as archive:
        for name in archive.namelist():
            if name.lower().endswith('.jpg'):
                hashes.add(hashlib.sha256(archive.read(name)).hexdigest())
    return processed, baseline, manifest, excluded, hashes


def download_selected(images_dir):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from requests import HTTPError

    api = KaggleApi()
    api.authenticate()
    last_request = None
    interval = 0.6
    started_batch = False
    count = 0
    limited = False

    def download_batch(image_ids):
        nonlocal limited, started_batch, last_request, interval, count
        missing = [image_id for image_id in image_ids if not (images_dir / 'train' / f'{image_id}.jpg').is_file()]
        if limited or not missing:
            return
        if started_batch:
            time.sleep(8)
        started_batch = True
        for image_id in missing:
            for attempt in range(7):
                if last_request is not None:
                    time.sleep(max(0, interval - (time.monotonic() - last_request)))
                last_request = time.monotonic()
                try:
                    api.competition_download_file(
                        COMPETITION, f'train/{image_id}.jpg', path=str(images_dir), quiet=True, unzip=True,
                    )
                except HTTPError as error:
                    if error.response is None or error.response.status_code != 429:
                        raise
                    if attempt == 6:
                        limited = True
                        print('Kaggle продолжает возвращать 429. Сохраняем готовые добавления.', flush=True)
                        return
                    retry_after = error.response.headers.get('Retry-After', '0')
                    if retry_after.isdecimal():
                        delay = int(retry_after)
                    else:
                        delay = (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds()
                    delay = max(delay, 15 * (attempt + 1))
                    interval = min(3.0, interval * 1.25)
                    print(f'Kaggle вернул 429. Ждём {round(delay)} с.', flush=True)
                    time.sleep(delay)
                else:
                    count += 1
                    break
        print(f'Скачано новых JPG за этот запуск: {count}.', flush=True)

    return download_batch


def balance_cached_manifest(original, added):
    all_images = original + added
    counts = Counter(cid for row in all_images for cid in row['ClassIds'].split())
    target = min(counts.values())
    keep = {row['ImageId'] for row in added}
    keep.update(row['ImageId'] for row in original if '0' in row['ClassIds'].split())
    gaps = {cid: target for cid in counts}
    pools = defaultdict(list)
    for row in all_images:
        classes = tuple(row['ClassIds'].split())
        if row['ImageId'] in keep:
            for cid in classes:
                gaps[cid] -= 1
        else:
            pools[classes].append(row['ImageId'])
    if min(gaps.values()) < 0:
        raise ValueError('Нельзя сбалансировать по фото, сохранив все рубашки и новые снимки.')
    for image_ids in pools.values():
        image_ids.sort(key=image_rank, reverse=True)

    mixed = sorted(classes for classes in pools if len(classes) > 1)
    available = Counter(cid for classes, image_ids in pools.items() for cid in classes for _ in image_ids)
    fraction = min(gaps[cid] / count for cid, count in available.items() if count)

    def take(classes, amount):
        for _ in range(amount):
            keep.add(pools[classes].pop())
        for cid in classes:
            gaps[cid] -= amount

    for classes in mixed:
        take(classes, min(int(len(pools[classes]) * fraction), *(gaps[cid] for cid in classes)))
    while True:
        lacking = {cid for cid, gap in gaps.items() if gap > len(pools[(cid,)])}
        if not lacking:
            break
        eligible = [classes for classes in mixed if pools[classes]
                    and lacking.intersection(classes) and all(gaps[cid] for cid in classes)]
        if not eligible:
            raise ValueError('Совместная встречаемость классов не позволяет собрать точный баланс.')
        classes = max(eligible, key=lambda group: len(lacking.intersection(group)))
        deficit = max(gaps[cid] - len(pools[(cid,)]) for cid in lacking.intersection(classes))
        take(classes, min(deficit, len(pools[classes]), *(gaps[cid] for cid in classes)))
    for cid, gap in gaps.items():
        if gap:
            take((cid,), gap)
    return [row for row in all_images if row['ImageId'] in keep], target


def build(root, train_csv, images_dir, download, balance_cached=False):
    csv.field_size_limit(sys.maxsize)
    processed = root / 'data/processed'
    review_path = processed / 'kaggle_enrichment_exclusions.csv'
    reviewed_exclusions = read_csv(review_path) if review_path.is_file() else []
    review_hash = sha256_file(review_path) if reviewed_exclusions else None
    destination = processed / (CACHED_VARIANT if balance_cached else VARIANT)
    print('Сверяем ID и контрольные суммы базовых и ручных снимков.', flush=True)
    processed, baseline, manifest, excluded, hashes = prepare_inputs(root)
    excluded.update(row['ImageId'] for row in reviewed_exclusions)
    active_annotations = baseline
    active_manifest = manifest
    preserved_sources = []
    if destination.exists() and not balance_cached:
        active_manifest = read_csv(destination / 'image_manifest.csv')
        active_annotations = read_csv(destination / 'selected_annotations.csv')
        preserved_sources = read_csv(destination / 'kaggle_sources.csv')
        preserved_images = active_manifest[len(manifest):]
        if (active_manifest[:len(manifest)] != manifest or active_annotations[:len(baseline)] != baseline
                or {row['ImageId'] for row in preserved_images} != {row['ImageId'] for row in preserved_sources}):
            raise ValueError('Полная рабочая выборка не совпадает с базой или журналом Kaggle.')
        source_hashes = {row['ImageId']: row['ImageSHA256'] for row in preserved_sources}
        with ThreadPoolExecutor(max_workers=8) as executor:
            digests = executor.map(sha256_file, (destination / row['file_name'] for row in preserved_images))
            for row, digest in zip(preserved_images, digests, strict=True):
                if digest != source_hashes[row['ImageId']]:
                    raise ValueError(f"Изменилось рабочее фото {row['ImageId']}.")
                hashes.add(digest)
        excluded.update(row['ImageId'] for row in preserved_images)
    counts = Counter(cid for _, cid in {(row['ImageId'], row['ClassId']) for row in baseline})
    if set(counts) != TARGET_CLASSES:
        raise ValueError('В базовой выборке ожидались четыре целевых класса.')
    target_count = counts['6']
    active_counts = Counter(cid for row in active_manifest for cid in row['ClassIds'].split())
    required = {cid: max(target_count - active_counts[cid], 0) for cid in ('0', '1')}
    if not any(required.values()):
        return destination if destination.exists() else processed
    candidates = candidate_groups(train_csv, excluded, TOP_TYPES if balance_cached else CLEAR_TOP_TYPES)
    candidate_counts = {cid: len(items) for cid, items in candidates.items()}
    print(f'Нужно фото {required}. Кандидатов с подходящей разметкой Kaggle {candidate_counts}.', flush=True)
    if any(candidate_counts[cid] < count for cid, count in required.items()):
        raise ValueError('Часть классов не удаётся довести до целевой частоты по оригинальной разметке.')

    downloader = download_selected(images_dir) if download else None
    new_annotations, new_manifest, provenance = [], [], []
    with TemporaryDirectory(dir=processed, prefix='.kaggle-') as temporary:
        stage = Path(temporary) / destination.name
        (stage / 'images').mkdir(parents=True)
        for cid, limit in required.items():
            added = 0
            pending = iter(candidates[cid])
            while added < limit and (batch := list(itertools.islice(pending, min(DOWNLOAD_BATCH_SIZE, limit - added)))):
                if downloader:
                    downloader([entry[2] for entry in batch])
                for _, _, image_id, rows in batch:
                    path = images_dir / 'train' / f'{image_id}.jpg'
                    if not path.is_file():
                        continue
                    digest = sha256_file(path)
                    if digest in hashes:
                        continue
                    width, height = validate_masks(rows)
                    with Image.open(path) as image:
                        if image.format != 'JPEG' or image.size != (width, height):
                            raise ValueError(f'Размер JPEG не совпал с разметкой: {path.name}.')
                        image.verify()
                    file_name = f'images/{path.name}'
                    shutil.copyfile(path, stage / file_name)
                    hashes.add(digest)
                    new_annotations.extend(rows)
                    new_manifest.append({
                        'ImageId': image_id, 'file_name': file_name, 'ClassIds': cid,
                        'Width': width, 'Height': height, 'objects': len(rows),
                    })
                    provenance.append({'ImageId': image_id, 'SourceFile': f'train/{path.name}', 'ImageSHA256': digest})
                    added += 1
                    if added % 100 == 0 or added == limit:
                        print(f'Класс {cid}: {added} из {limit} фото', flush=True)
            if added != limit:
                print(f'Класс {cid}: доступно {added} из {limit} дополнительных фото.', flush=True)

        if not new_manifest:
            if preserved_sources:
                return destination
            raise ValueError('В локальном кеше не нашлось подходящих новых фото.')
        for row in active_manifest[len(manifest):]:
            shutil.copyfile(destination / row['file_name'], stage / row['file_name'])
        all_images = active_manifest + new_manifest
        if balance_cached:
            if not any(row['ClassIds'] == '0' for row in new_manifest):
                raise ValueError('В локальном кеше не нашлось новых фото с рубашками.')
            all_images, target_count = balance_cached_manifest(manifest, new_manifest)
        kept_ids = {row['ImageId'] for row in all_images}
        annotations = [row for row in active_annotations if row['ImageId'] in kept_ids] + new_annotations
        source_rows = preserved_sources + provenance
        for name, rows in (
            ('selected_annotations.csv', annotations), ('image_manifest.csv', all_images),
            ('kaggle_sources.csv', source_rows),
        ):
            with (stage / name).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

        info = json.loads((processed / 'dataset_info.json').read_text())
        object_counts = Counter(row['ClassId'] for row in annotations)
        image_counts = Counter(cid for row in all_images for cid in row['ClassIds'].split())
        added_counts = Counter(row['ClassIds'] for row in all_images if row['file_name'].startswith('images/'))
        info.update(name=destination.name, images=len(all_images), objects=len(annotations),
                    added_objects=len(annotations) - sum(row['ImageId'] in kept_ids for row in baseline))
        for category in info['classes']:
            cid = str(category['id'])
            category.update(images=image_counts[cid], objects=object_counts[cid])
        info['kaggle_enrichment'] = {
            'source': SOURCE, 'source_annotations_sha256': sha256_file(train_csv),
            'base_annotations_sha256': sha256_file(processed / 'selected_annotations.csv'),
            'visual_exclusions_sha256': review_hash, 'visual_exclusions': reviewed_exclusions,
            'added_images_by_class': dict(sorted(added_counts.items())),
            'target_images_per_enriched_class': target_count,
            'baseline_images_in_view': len(all_images) - len(source_rows),
            'baseline_images_omitted_from_view': len(manifest) - (len(all_images) - len(source_rows)),
            'seed': SEED, 'candidate_images_by_class': candidate_counts,
            'selection': 'Images contain only one target class in the original annotation. '
                         'Shirt photos have a labeled collar, prioritizing shirt collars. '
                         'New class 1 masks have a camisole, tank, halter or tube-top subtype. '
                         'Keep original iMaterialist JPEG bytes and RLE strings.',
        }
        (stage / 'dataset_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
        if destination.exists():
            previous = Path(temporary) / 'previous'
            destination.rename(previous)
            try:
                stage.rename(destination)
            except BaseException:
                previous.rename(destination)
                raise
        else:
            stage.rename(destination)
    return destination
