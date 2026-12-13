"""Собирает локальную базовую выборку с дополнительными рубашками Fashionpedia."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
from PIL import Image
from pycocotools import mask as coco_mask

from add_shirts import (
    CLASS_IDS, SOURCE_URL, download_annotations, file_hash, polygon_mask, read_annotations, rle_encode,
)


IMAGE_SOURCE_URL = 'https://s3.amazonaws.com/ifashionist-dataset/images/train2020.zip'
BASE_VERSION = '4.0.0'
VARIANT = 'fashion_with_shirts'
SEED = 42


def shirt_candidates(source: dict, excluded_ids: set[str]) -> list[tuple[dict, list[dict]]]:
    shirts = defaultdict(list)
    other_target_images = set()
    for annotation in source['annotations']:
        class_id = annotation['category_id']
        if class_id == 0:
            shirts[annotation['image_id']].append(annotation)
        elif class_id in CLASS_IDS:
            other_target_images.add(annotation['image_id'])

    candidates = [
        image for image in source['images']
        if image['id'] in shirts and image['id'] not in other_target_images
        and image.get('kaggle_id') and image['kaggle_id'] not in excluded_ids
    ]
    candidates.sort(key=lambda image: hashlib.sha256(f"{SEED}:{image['kaggle_id']}".encode()).digest())
    return [(image, shirts[image['id']]) for image in candidates]


def excluded_ids_and_hashes(root: Path, manifest: pd.DataFrame) -> tuple[set[str], set[str]]:
    raw = root / 'data/raw/imaterialist'
    processed = root / 'data/processed'
    manual = root / 'data/manual'
    image_paths = [raw / name for name in manifest['file_name']]
    image_paths.extend((processed / 'backups/before_no_sweatshirts/images').glob('*.jpg'))
    excluded = set(manifest['ImageId'])
    with (processed / 'removed_images.csv').open() as stream:
        excluded.update(row['ImageId'] for row in csv.DictReader(stream))

    with ThreadPoolExecutor(max_workers=12) as executor:
        hashes = set(executor.map(file_hash, image_paths))
    audit = manual / 'cleaning_review.csv'
    with audit.open() as stream:
        excluded.update(Path(row['file_name']).stem for row in csv.DictReader(stream))
    manual_archive = manual / 'fashion_label_studio_clean.zip'
    with ZipFile(manual_archive) as archive:
        for name in archive.namelist():
            if Path(name).suffix.lower() == '.jpg':
                excluded.add(Path(name).stem)
                hashes.add(hashlib.sha256(archive.read(name)).hexdigest())
    return excluded, hashes


def encode_source_mask(annotation: dict, image: dict, width: int, height: int) -> str:
    segmentation = annotation['segmentation']
    if isinstance(segmentation, dict):
        if isinstance(segmentation['counts'], list):
            segmentation = coco_mask.frPyObjects(segmentation, height, width)
        mask = coco_mask.decode(segmentation)
        if mask.shape != (height, width):
            raise ValueError(f"Размер маски не совпадает с фото: {annotation['id']}.")
    else:
        mask = polygon_mask(annotation, image, width, height)
    return rle_encode(mask)


def expand_shirts(root: Path, images_zip: Path) -> Path:
    raw = root / 'data/raw/imaterialist'
    processed = root / 'data/processed'
    output = processed / VARIANT
    baseline_path = processed / 'selected_annotations.csv'
    baseline_hash = file_hash(baseline_path)
    if output.exists():
        info = json.loads((output / 'dataset_info.json').read_text())
        if info['shirt_enrichment']['baseline_annotations_sha256'] != baseline_hash:
            raise ValueError(f'Базовая разметка изменилась после сборки {output}.')
        return output

    baseline_info = json.loads((processed / 'dataset_info.json').read_text())
    if baseline_info['version'] != BASE_VERSION:
        raise ValueError(f'Для сборки нужна очищенная версия {BASE_VERSION}.')
    annotations = read_annotations(baseline_path)
    manifest = pd.read_csv(processed / 'image_manifest.csv', dtype={'ImageId': str})
    counts = annotations.groupby('ClassId')['ImageId'].nunique()
    if (set(counts.index) != CLASS_IDS or len(annotations) != baseline_info['objects']
            or len(manifest) != baseline_info['images'] or not manifest['ImageId'].is_unique
            or set(annotations['ImageId']) != set(manifest['ImageId'])):
        raise ValueError('Манифест, аннотации и метаданные версии 4.0.0 расходятся.')
    target_images = int(median(counts.drop(index=0)))
    required = target_images - int(counts[0])
    if required <= 0:
        raise ValueError('В базовой выборке уже достаточно фото с рубашками.')

    print('Проверяем идентификаторы и контрольные суммы существующих фото.', flush=True)
    excluded, hashes = excluded_ids_and_hashes(root, manifest)
    source_path = raw / 'instances_attributes_train2020.json'
    download_annotations(source_path)
    with source_path.open() as stream:
        source = json.load(stream)
    source_categories = {category['id']: category['name'] for category in source['categories']}
    if {cid: source_categories[cid] for cid in CLASS_IDS} != {
        category['id']: category['name']
        for category in json.loads((raw / 'label_descriptions.json').read_text())['categories']
        if category['id'] in CLASS_IDS
    }:
        raise ValueError('Категории источника и базовой выборки расходятся.')
    candidates = shirt_candidates(source, excluded)
    if len(candidates) < required:
        raise ValueError(f'Доступно только {len(candidates)} кандидатов из {required} нужных.')

    print(f'Нужно {required} фото с рубашками. Кандидатов: {len(candidates)}.', flush=True)
    with TemporaryDirectory(dir=processed, prefix='.shirts-') as temporary, ZipFile(images_zip) as archive:
        stage = Path(temporary) / VARIANT
        (stage / 'images').mkdir(parents=True)
        entries = {Path(name).name: name for name in archive.namelist() if name.endswith('.jpg')}
        new_annotations, new_images, provenance = [], [], []
        for source_image, shirts in candidates:
            image_id = source_image['kaggle_id']
            if image_id in excluded:
                continue
            file_bytes = archive.read(entries[source_image['file_name']])
            digest = hashlib.sha256(file_bytes).hexdigest()
            if digest in hashes:
                continue
            with Image.open(BytesIO(file_bytes)) as photo:
                width, height = photo.size
                if photo.format != 'JPEG' or (width, height) != (source_image['width'], source_image['height']):
                    raise ValueError(f'Фото не совпадает с исходной разметкой: {image_id}.')
                photo.verify()

            file_name = f'images/{image_id}.jpg'
            mask_rows = []
            for shirt in shirts:
                encoded = encode_source_mask(shirt, source_image, width, height)
                if not encoded:
                    break
                mask_rows.append((shirt, encoded))
            if len(mask_rows) != len(shirts) or len({encoded for _, encoded in mask_rows}) != len(shirts):
                continue
            for shirt, encoded in mask_rows:
                new_annotations.append({
                    'ImageId': image_id, 'EncodedPixels': encoded, 'Height': height,
                    'Width': width, 'ClassId': 0,
                    'AttributesIds': ','.join(map(str, sorted(shirt['attribute_ids']))),
                })
                provenance.append({
                    'ImageId': image_id, 'FashionpediaImageId': source_image['id'],
                    'FashionpediaAnnotationId': shirt['id'], 'LicenseId': source_image['license'],
                    'ImageSHA256': digest,
                })
            (stage / file_name).write_bytes(file_bytes)
            excluded.add(image_id)
            hashes.add(digest)
            new_images.append({
                'ImageId': image_id, 'file_name': file_name, 'ClassIds': '0',
                'Width': width, 'Height': height, 'objects': len(mask_rows),
            })
            if len(new_images) % 250 == 0:
                print(f'Подготовлено фото: {len(new_images)} из {required}.', flush=True)
            if len(new_images) == required:
                break

        if len(new_images) != required:
            raise ValueError(f'Подготовлено только {len(new_images)} фото из {required} нужных.')
        combined = pd.concat([annotations, pd.DataFrame(new_annotations)], ignore_index=True)
        combined_manifest = pd.concat([manifest, pd.DataFrame(new_images)], ignore_index=True)
        combined.to_csv(stage / 'selected_annotations.csv', index=False)
        combined_manifest.to_csv(stage / 'image_manifest.csv', index=False)
        pd.DataFrame(provenance).to_csv(stage / 'shirt_sources.csv', index=False)
        class_counts = combined.groupby('ClassId')['ImageId'].agg(images='nunique', objects='size')
        info = {
            **baseline_info,
            'name': VARIANT, 'images': len(combined_manifest), 'objects': len(combined),
            'classes': [
                {**category, **class_counts.loc[category['id']].to_dict()}
                for category in baseline_info['classes']
            ],
            'added_objects': len(new_annotations),
            'shirt_enrichment': {
                'baseline_version': BASE_VERSION, 'baseline_images': len(manifest),
                'baseline_objects': len(annotations), 'baseline_annotations_sha256': baseline_hash,
                'target_shirt_images': target_images, 'added_images': len(new_images),
                'added_objects': len(new_annotations), 'seed': SEED,
                'selection': 'Rank shirt-only target images by SHA256 of seed and Kaggle ID. '
                             'Exclude baseline, removed and manual images and exact JPEG duplicates. '
                             'Match the median photo count of the other three target classes.',
                'source_images': IMAGE_SOURCE_URL, 'source_annotations': SOURCE_URL,
                'source_annotations_sha256': file_hash(source_path),
                'mask_conversion': 'Fashionpedia polygons and COCO RLE converted to iMaterialist RLE at native JPEG dimensions.',
            },
        }
        (stage / 'dataset_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
        stage.rename(output)
    print(f'Добавлено фото: {len(new_images)}. Добавлено масок: {len(new_annotations)}.')
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images-zip', type=Path, required=True, help=IMAGE_SOURCE_URL)
    args = parser.parse_args()
    print(expand_shirts(Path(__file__).resolve().parents[1], args.images_zip))


if __name__ == '__main__':
    main()
