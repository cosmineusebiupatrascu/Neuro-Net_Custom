# -*- coding:utf-8 -*-
import os
import re
import numpy as np
from sklearn.model_selection import KFold


def get_npz_subjects(base_path):
    """Mapeaza prefixul SNXXX la calea fisierului SNXXX.npz."""
    pattern = re.compile(r'^(SN\d+)\.npz$', re.IGNORECASE)
    subj_to_path = {}

    for fname in sorted(os.listdir(base_path)):
        full_path = os.path.join(base_path, fname)
        if not os.path.isfile(full_path):
            continue
        match = pattern.match(fname)
        if match:
            subj_id = match.group(1).upper()
            subj_to_path[subj_id] = full_path

    return dict(sorted(subj_to_path.items()))


def split_train_test_val_subjects(base_path, n_splits=5, val_ratio=0.15, seed=42):
    groups = get_npz_subjects(base_path)
    subjects = np.array(sorted(groups.keys()))

    print('File Path => ' + base_path)
    print('Total Subject Size => {}'.format(len(subjects)))

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = {}

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(subjects)):
        val_size = max(1, int(round(len(train_val_idx) * val_ratio)))
        val_idx = train_val_idx[:val_size]
        train_idx = train_val_idx[val_size:]

        splits[fold] = {
            'train_subjects': subjects[train_idx].tolist(),
            'ft_subjects': subjects[val_idx].tolist(),
            'eval_subjects': subjects[test_idx].tolist(),
            'train_paths': [groups[s] for s in subjects[train_idx]],
            'ft_paths': [groups[s] for s in subjects[val_idx]],
            'eval_paths': [groups[s] for s in subjects[test_idx]],
        }
    return splits


def split_train_test_val_files(base_path, n_splits=5, val_ratio=0.15, seed=42):
    return split_train_test_val_subjects(base_path, n_splits=n_splits, val_ratio=val_ratio, seed=seed)