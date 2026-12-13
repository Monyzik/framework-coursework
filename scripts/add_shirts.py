"""Дополняем локальные фотографии масками рубашек без повторного отбора фото."""

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


SOURCE_URL = (
    'https://s3.amazonaws.com/ifashionist-dataset/annotations/'
    'instances_attributes_train2020.json'
)
SOURCE_SIZE = 542_193_045
CLASS_IDS = {0, 1, 6, 10}
KEY_COLUMNS = ['ImageId', 'ClassId', 'EncodedPixels']
DTYPES = {'ImageId': str, 'ClassId': 'int64', 'Height': 'int64', 'Width': 'int64'}


def rle_encode(mask: np.ndarray) -> str:
    """Пары start length: индексы с единицы, столбцы идут первыми."""
    flat = np.asarray(mask, dtype=bool).ravel(order='F')
    edges = np.flatnonzero(np.diff(np.r_[False, flat, False])) + 1
    edges[1::2] -= edges[::2]
    return ' '.join(map(str, edges))


def polygon_mask(annotation: dict, source_image: dict, width: int, height: int):
    from pycocotools import mask as coco_mask

    # Fashionpedia публикует полигоны на уменьшенных копиях тех же фотографий.
    # Переносим координаты на исходное разрешение локального снимка.
    polygons = []
    for polygon in annotation['segmentation']:
        points = np.asarray(polygon, dtype=float).copy()
        points[0::2] *= width / source_image['width']
        points[1::2] *= height / source_image['height']
        polygons.append(points.tolist())
    rles = coco_mask.frPyObjects(polygons, height, width)
    return coco_mask.decode(coco_mask.merge(rles))


def download_annotations(path: Path) -> None:
    if path.is_file() and path.stat().st_size == SOURCE_SIZE:
        return
    temporary = path.with_suffix('.json.tmp')
    try:
        print('Скачиваем официальные аннотации Fashionpedia (517 МиБ).', flush=True)
        with urllib.request.urlopen(SOURCE_URL, timeout=90) as response:
            with temporary.open('wb') as output:
                shutil.copyfileobj(response, output)
        if temporary.stat().st_size != SOURCE_SIZE:
            raise ValueError('Неполный файл аннотаций Fashionpedia.')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_annotations(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=DTYPES, keep_default_na=False)


def file_hash(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def add_shirts(root: Path) -> dict:
    raw = root / 'data/raw/imaterialist'
    processed = root / 'data/processed'
    annotation_path = processed / 'selected_annotations.csv'
    manifest_path = processed / 'image_manifest.csv'
    report_path = processed / 'fashion_shirts.json'
    annotations = read_annotations(annotation_path)
    old_manifest = pd.read_csv(manifest_path, dtype={'ImageId': str}, keep_default_na=False)
    local_paths = {p.stem: p for p in (raw / 'train').glob('*.jpg') if p.stat().st_size}
    local_fingerprint = hashlib.sha256('\n'.join(sorted(local_paths)).encode()).hexdigest()

    # Повторный запуск не конвертирует маски и не дублирует объекты.
    if report_path.is_file():
        previous = json.loads(report_path.read_text())
        if (previous['local_images_sha256'] == local_fingerprint
                and previous['annotations_sha256'] == file_hash(annotation_path)
                and previous['manifest_sha256'] == file_hash(manifest_path)):
            print('Разметка рубашек уже добавлена.')
            print('Фото с рубашками:', previous['shirt_images'])
            return previous

    source_csv = raw / 'train.csv'
    csv_additions = None
    if source_csv.is_file():
        source = read_annotations(source_csv)
        shirt_ids = set(source.loc[
            source['ClassId'].eq(0) & source['ImageId'].isin(local_paths), 'ImageId'
        ])
        if shirt_ids:
            new_ids = shirt_ids - set(annotations['ImageId'])
            keep = (
                source['ClassId'].eq(0) & source['ImageId'].isin(shirt_ids)
            ) | (source['ImageId'].isin(new_ids) & source['ClassId'].isin({6, 10}))
            csv_additions = source.loc[keep, annotations.columns].copy()
    if csv_additions is not None:
        additions = csv_additions
        source_description = str(source_csv.relative_to(root))
        source_hash = file_hash(source_csv)
        conversion = 'Исходные маски iMaterialist RLE без преобразования.'
    else:
        source_path = raw / 'instances_attributes_train2020.json'
        download_annotations(source_path)
        source = json.loads(source_path.read_text())
        categories = {c['id']: c['name'] for c in source['categories']}
        local_categories = {
            c['id']: c['name']
            for c in json.loads((raw / 'label_descriptions.json').read_text())['categories']
        }
        if any(categories[cid] != local_categories[cid] for cid in CLASS_IDS):
            raise ValueError('Категории Fashionpedia и локальной разметки не совпали.')
        images = {im['id']: im for im in source['images']}
        shirt_image_ids = {
            a['image_id'] for a in source['annotations']
            if a['category_id'] == 0 and images[a['image_id']]['kaggle_id'] in local_paths
        }
        old_ids = set(annotations['ImageId'])
        rows = []
        sizes = {}
        for annotation in source['annotations']:
            image_id = annotation['image_id']
            if image_id not in shirt_image_ids:
                continue
            image = images[image_id]
            iid = image['kaggle_id']
            cid = annotation['category_id']
            # На новых фото можно добавить брюки и платья. Общий исходный класс 1
            # содержит свитшоты и требует отдельной визуальной проверки.
            if cid != 0 and (iid in old_ids or cid not in {6, 10}):
                continue
            if iid not in sizes:
                with Image.open(local_paths[iid]) as photo:
                    sizes[iid] = photo.size
            width, height = sizes[iid]
            aspect_change = (width / height) / (image['width'] / image['height'])
            if not 0.98 <= aspect_change <= 1.02:
                raise ValueError(f'Пропорции фото не совпали с источником: {iid}.')
            mask = polygon_mask(annotation, image, width, height)
            if not mask.any():
                raise ValueError(f'Пустая маска после преобразования: {iid}, {cid}.')
            rows.append({
                'ImageId': iid,
                'EncodedPixels': rle_encode(mask),
                'Height': height,
                'Width': width,
                'ClassId': cid,
                'AttributesIds': ','.join(map(str, sorted(annotation['attribute_ids']))),
            })
            if len(rows) % 100 == 0:
                print('Подготовлено дополнительных масок:', len(rows), flush=True)
        additions = pd.DataFrame(rows, columns=annotations.columns)
        source_description = SOURCE_URL
        source_hash = file_hash(source_path)
        conversion = (
            'Fashionpedia COCO polygons → iMaterialist RLE; координаты полигонов '
            'масштабированы к разрешению локальных фото до растеризации pycocotools.'
        )

    if additions.empty or not additions['ClassId'].eq(0).any():
        raise ValueError('На локальных фотографиях не найдены маски рубашек. Данные не изменены.')
    for iid, group in additions.groupby('ImageId'):
        with Image.open(local_paths[iid]) as photo:
            width, height = photo.size
        if (group['Width'].ne(width) | group['Height'].ne(height)).any():
            raise ValueError(f'Разрешение добавляемых масок не совпало с фото: {iid}.')
    previous_keys = set(annotations[KEY_COLUMNS].itertuples(index=False, name=None))
    additions = additions.drop_duplicates(KEY_COLUMNS)
    additions = additions[
        [key not in previous_keys for key in additions[KEY_COLUMNS].itertuples(index=False, name=None)]
    ]
    combined = pd.concat([annotations, additions], ignore_index=True)
    combined = combined.astype({k: v for k, v in DTYPES.items() if k != 'ImageId'})
    if (combined.groupby('ImageId')[['Width', 'Height']].nunique() > 1).any().any():
        raise ValueError('Разрешение добавляемых масок не совпало с текущей разметкой.')

    groups = {iid: group for iid, group in combined.groupby('ImageId', sort=False)}
    image_ids = old_manifest['ImageId'].tolist()
    image_ids.extend(sorted(set(groups) - set(image_ids)))
    manifest_rows = []
    for iid in image_ids:
        if iid not in local_paths:
            raise FileNotFoundError(f'Нет локальной фотографии: {iid}. Данные не изменены.')
        group = groups[iid]
        manifest_rows.append({
            'ImageId': iid, 'file_name': f'train/{iid}.jpg',
            'ClassIds': ' '.join(map(str, sorted(group['ClassId'].unique()))),
            'Width': int(group['Width'].iloc[0]), 'Height': int(group['Height'].iloc[0]),
            'objects': len(group),
        })
    manifest = pd.DataFrame(manifest_rows)
    assert set(old_manifest['ImageId']).issubset(manifest['ImageId'])
    assert set(combined['ClassId']) == CLASS_IDS
    backup = processed / 'backups/before_shirts'
    backup.mkdir(parents=True, exist_ok=True)
    for path in (annotation_path, manifest_path):
        if not (backup / path.name).exists():
            shutil.copy2(path, backup / path.name)
    for frame, path in ((combined, annotation_path), (manifest, manifest_path)):
        temporary = path.with_suffix('.csv.tmp')
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
    report = {
        'source': source_description, 'source_sha256': source_hash, 'conversion': conversion,
        'original_images': len(old_manifest), 'images': len(manifest),
        'original_objects': len(annotations), 'added_objects': len(additions),
        'objects': len(combined),
        'shirt_images': int(combined.loc[combined['ClassId'].eq(0), 'ImageId'].nunique()),
        'shirt_objects': int(combined['ClassId'].eq(0).sum()),
        'local_images_sha256': local_fingerprint,
        'annotations_sha256': file_hash(annotation_path),
        'manifest_sha256': file_hash(manifest_path),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print('Добавлено масок:', len(additions))
    print('Фото с рубашками:', report['shirt_images'])
    print('Всего фотографий:', len(manifest))
    return report


if __name__ == '__main__':
    add_shirts(Path(__file__).resolve().parents[1])
