"""Build five group-disjoint BreaKHis 400x folds from the source ZIP."""

import argparse
import csv
import hashlib
import io
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'B': 'benign', 'M': 'malignant'}
SUBTYPES = {'B': {'A', 'F', 'PT', 'TA'}, 'M': {'DC', 'LC', 'MC', 'PC'}}
ROLES = ('train', 'val', 'test')
FOLDS = tuple(f'fold_{i}' for i in range(1, 6))
MEMBER = re.compile(
    r'(train|valid|test)/(benign|malignant)/SOB_([BM])_([A-Z]+)-'
    r'([0-9]{2})-([0-9]+)([A-Z]*)-(400)-([0-9]+)\.png'
)
IMAGE_FIELDS = ('archive_path', 'original_split', 'label', 'subtype', 'specimen_code',
                'group_id', 'magnification', 'image_index', 'width', 'height', 'file_sha256',
                'pixel_sha256')
OUTPUTS = ('manifest.csv', 'duplicates.csv', 'split_summary.json')


def scan_archive(path):
    representatives = {}
    group_labels = {}
    duplicate_rows = []
    original_counts = Counter()
    with ZipFile(path, 'r') as archive:
        members = sorted(item.filename for item in archive.infolist() if not item.is_dir())
        if len(set(members)) != len(members):
            raise ValueError('duplicate member path in source ZIP')
        for member in members:
            match = MEMBER.fullmatch(member)
            if not match:
                raise ValueError(f'unexpected archive path: {member}')
            split, label, code, subtype, year, root, suffix, magnification, index = match.groups()
            if LABELS[code] != label or subtype not in SUBTYPES[code]:
                raise ValueError(f'filename and folder label mismatch: {member}')
            group_id = f'{year}-{root}'
            original_counts[split, label] += 1
            data = archive.read(member)
            with Image.open(io.BytesIO(data), formats=['PNG']) as source:
                rgb = source.convert('RGB')
                width, height = rgb.size
                pixel_sha = hashlib.sha256(struct.pack('>II', width, height) + rgb.tobytes()).hexdigest()
            row = dict(zip(IMAGE_FIELDS, (
                member, split, label, subtype, f'{group_id}{suffix}', group_id, int(magnification),
                index, width, height, hashlib.sha256(data).hexdigest(), pixel_sha,
            ), strict=True))
            kept = representatives.get(pixel_sha)
            if kept is not None and (kept['group_id'], kept['label']) != (group_id, label):
                raise ValueError(f'cross-group or cross-label exact pixel duplicate: '
                                 f'{kept["archive_path"]} / {member}')
            if group_labels.setdefault(group_id, label) != label:
                raise ValueError(f'mixed binary labels in group {group_id}')
            if kept is None:
                representatives[pixel_sha] = row
            else:
                duplicate_rows.append(dict(row, kept_archive_path=kept['archive_path']))
    return list(representatives.values()), duplicate_rows, original_counts


def balanced_test_buckets(weights):
    """Allocate largest groups first, with class-specific group sizes within one."""
    buckets = [[] for _ in FOLDS]
    loads = [0] * len(buckets)
    base, extra = divmod(len(weights), len(buckets))
    for group, size in sorted(weights.items(), key=lambda item: (-item[1], item[0])):
        # More than `extra` overfull buckets could starve another of its base quota.
        available = [i for i, bucket in enumerate(buckets)
                     if len(bucket) < base or (len(bucket) == base and extra > 0)]
        i = min(available, key=lambda j: (loads[j], len(buckets[j]), j))
        if len(buckets[i]) == base:
            extra -= 1
        buckets[i].append(group)
        loads[i] += size
    return buckets


def validation_groups(weights):
    """At the nearest feasible 20% group count, find the closest 20% image count."""
    count = max(1, (len(weights) + 2) // 5)
    subsets = [{0: ()}] + [{} for _ in range(count)]
    for group, size in sorted(weights.items()):
        for k in range(count, 0, -1):
            for total, groups in subsets[k - 1].items():
                subsets[k].setdefault(total + size, (*groups, group))
    total = sum(weights.values())
    best = min(subsets[count], key=lambda n: (abs(5 * n - total), n))
    return set(subsets[count][best])


def assign_folds(rows):
    group_sizes = defaultdict(Counter)
    for row in rows:
        group_sizes[row['label']][row['group_id']] += 1
    roles = {fold: {} for fold in FOLDS}
    for label in LABELS.values():
        weights = group_sizes[label]
        if len(weights) < len(FOLDS):
            raise ValueError(f'{label}: need at least five groups for five stratified folds')
        for fold, bucket in zip(FOLDS, balanced_test_buckets(weights), strict=True):
            test = set(bucket)
            val = validation_groups({group: size for group, size in weights.items() if group not in test})
            roles[fold].update({group: 'test' if group in test else 'val' if group in val else 'train'
                                for group in weights})
    for row in rows:
        row.update({fold: roles[fold][row['group_id']] for fold in FOLDS})


def validate(rows):
    """Fail before writing output if any split or deduplication invariant breaks."""
    for key in ('archive_path', 'file_sha256', 'pixel_sha256'):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f'duplicate {key} in clean manifest')
    test_counts = Counter()
    for fold in FOLDS:
        assignments = {role: set() for role in ROLES}
        classes = {role: set() for role in ROLES}
        for row in rows:
            role = row[fold]
            assignments[role].add(row['group_id'])
            classes[role].add(row['label'])
        train, val, test = (assignments[role] for role in ROLES)
        if train & val or train & test or val & test:
            raise ValueError(f'{fold}: group overlap across roles')
        if any(labels != set(LABELS.values()) for labels in classes.values()):
            raise ValueError(f'{fold}: a role is missing a binary class')
        test_counts.update(test)
    if set(test_counts) != {row['group_id'] for row in rows} or set(test_counts.values()) != {1}:
        raise ValueError('every group must be in the test role exactly once')


def counts(rows):
    return {label: {'images': sum(row['label'] == label for row in rows),
                    'groups': len({row['group_id'] for row in rows if row['label'] == label})}
            for label in LABELS.values()}


def summarize(path, rows, duplicates, original_counts):
    with path.open('rb') as source:
        source_sha = hashlib.file_digest(source, 'sha256').hexdigest()
    return {
        'source_zip_sha256': source_sha,
        'group_id_definition': 'Filename year plus numeric root; inferred group, not confirmed patient ID.',
        'source_images': sum(original_counts.values()),
        'source_counts': {split: {label: original_counts[split, label] for label in LABELS.values()}
                          for split in ('train', 'valid', 'test')},
        'retained_images': len(rows),
        'removed_exact_pixel_duplicates': len(duplicates),
        'deduplicated_by_class': counts(rows),
        'retained_groups': len({row['group_id'] for row in rows}),
        'verified': {
            'unique_archive_paths': len(rows),
            'unique_file_sha256': len(rows),
            'unique_pixel_sha256': len(rows),
            'cross_role_group_overlaps_per_fold': 0,
            'cross_role_file_sha256_overlaps_per_fold': 0,
            'cross_role_pixel_sha256_overlaps_per_fold': 0,
            'test_appearances_per_group': 1,
        },
        'target_image_percent': {'train': 64, 'val': 16, 'test': 20},
        'folds': {fold: {role: {
            'images': len(subset),
            'groups': len({row['group_id'] for row in subset}),
            'image_percent': round(100 * len(subset) / len(rows), 2),
            'by_class': counts(subset),
        } for role in ROLES if (subset := [row for row in rows if row[fold] == role])}
                  for fold in FOLDS},
    }


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', dest='source', type=Path, default=ROOT / 'data/raw/breakhis-400x.zip')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'data/processed')
    args = parser.parse_args()
    try:
        for name in OUTPUTS:
            target = args.out_dir / name
            if (target.resolve() == args.source.resolve()
                    or (target.exists() and target.samefile(args.source))):
                raise ValueError('output must not overwrite source ZIP')
        rows, duplicates, original_counts = scan_archive(args.source)
        assign_folds(rows)
        validate(rows)
        summary = summarize(args.source, rows, duplicates, original_counts)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.out_dir / OUTPUTS[0], (*IMAGE_FIELDS, *FOLDS), rows)
        write_csv(args.out_dir / OUTPUTS[1], (*IMAGE_FIELDS, 'kept_archive_path'), duplicates)
        with (args.out_dir / OUTPUTS[2]).open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(summary, stream, indent=2)
            stream.write('\n')
    except (BadZipFile, OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(f'{summary["source_images"]} source images, {len(duplicates)} duplicates removed, '
          f'{len(rows)} retained images in {summary["retained_groups"]} groups; five folds verified.')


if __name__ == '__main__':
    main()
