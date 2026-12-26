# -*- coding:utf-8 -*-
import os
import re
import argparse
import mne
import numpy as np
import pandas as pd
import warnings

mne.set_log_level(False)

STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage N1": 1,
    "Sleep stage N2": 2,
    "Sleep stage N3": 3,
    "Sleep stage R": 4,
}

warnings.filterwarnings("ignore", message="Channels contain different .* filters")


def find_hmc_pairs(raw_dir):
    pattern = re.compile(r"^(SN\d+)")
    groups = {}

    for fname in sorted(os.listdir(raw_dir)):
        full_path = os.path.join(raw_dir, fname)
        if not os.path.isfile(full_path):
            continue
        match = pattern.match(fname)
        if not match:
            continue
        subj_id = match.group(1)
        groups.setdefault(subj_id, {})

        if fname.endswith("_sleepscoring.txt"):
            groups[subj_id]["txt"] = full_path
        elif fname.endswith(".edf") and not fname.endswith("_sleepscoring.edf"):
            groups[subj_id]["edf"] = full_path

    pairs = []
    for subj_id in sorted(groups.keys()):
        entry = groups[subj_id]
        if "edf" in entry and "txt" in entry:
            pairs.append((subj_id, entry["edf"], entry["txt"]))
    return pairs


def select_channel(raw, channel_name):
    if channel_name:
        if channel_name not in raw.ch_names:
            raise ValueError(
                f"Canalul '{channel_name}' nu exista in {raw.ch_names}"
            )
        raw.pick([channel_name])
        return

    eeg_picks = mne.pick_types(raw.info, eeg=True)
    if len(eeg_picks) > 0:
        raw.pick([raw.ch_names[eeg_picks[0]]])
    else:
        raw.pick([0])


def preprocess_recording(edf_path, txt_path, channel_name=None, l_freq=1.0, h_freq=50.0,
                         target_fs=100, epoch_sec=30, zscore_recording=True):
    raw = mne.io.read_raw_edf(edf_path, preload=True)
    select_channel(raw, channel_name)

    if l_freq is not None or h_freq is not None:
        raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin")

    current_fs = float(raw.info["sfreq"])
    if int(round(current_fs)) != target_fs:
        raw.resample(target_fs, npad="auto")

    signal_1d = raw.get_data()[0].astype(np.float32)

    if zscore_recording:
        mean = np.mean(signal_1d)
        std = np.std(signal_1d)
        if std > 1e-8:
            signal_1d = (signal_1d - mean) / std

    samples_per_epoch = int(target_fs * epoch_sec)
    n_total_epochs = len(signal_1d) // samples_per_epoch
    if n_total_epochs == 0:
        return np.empty((0, samples_per_epoch), dtype=np.float32), np.empty((0,), dtype=np.int64)

    epoch_labels = np.full(n_total_epochs, -1, dtype=np.int64)
    df = pd.read_csv(txt_path, skipinitialspace=True)

    for _, row in df.iterrows():
        annot = str(row["Annotation"]).strip()
        if annot not in STAGE_MAP:
            continue

        onset = float(row["Recording onset"])
        duration = float(row["Duration"])
        if duration < epoch_sec:
            continue

        idx = int(round(onset / epoch_sec))
        if 0 <= idx < n_total_epochs:
            epoch_labels[idx] = STAGE_MAP[annot]

    epochs = signal_1d[: n_total_epochs * samples_per_epoch].reshape(
        n_total_epochs, samples_per_epoch
    )
    valid_mask = epoch_labels >= 0
    return epochs[valid_mask].astype(np.float32), epoch_labels[valid_mask].astype(np.int64)


def main():
    parser = argparse.ArgumentParser(description="Preprocesare HMC pentru NeuroNet (.npz)")
    parser.add_argument("--input_dir", required=True, help="Folderul cu SNXXX.edf si SNXXX_sleepscoring.txt")
    parser.add_argument("--output_dir", required=True, help="Folderul de iesire pentru SNXXX.npz")
    parser.add_argument("--channel", default=None, help="Numele exact al canalului EEG (ex. 'EEG F4-M1')")
    parser.add_argument("--l_freq", default=1.0, type=float, help="Limita inferioara bandpass (Hz)")
    parser.add_argument("--h_freq", default=50.0, type=float, help="Limita superioara bandpass (Hz)")
    parser.add_argument("--fs", default=100, type=int, help="Frecventa tinta de esantionare (Hz)")
    parser.add_argument("--epoch_sec", default=30, type=int, help="Durata unei epoci in secunde")
    parser.add_argument("--no_zscore", action="store_true", help="Dezactiveaza z-score pe inregistrare")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    pairs = find_hmc_pairs(args.input_dir)
    if not pairs:
        raise RuntimeError(f"Nu s-au gasit perechi valide SNXXX.edf + SNXXX_sleepscoring.txt in {args.input_dir}")

    print(f"Subiecti gasiti: {len(pairs)}")
    for subj_id, edf_path, txt_path in pairs:
        x, y = preprocess_recording(
            edf_path=edf_path,
            txt_path=txt_path,
            channel_name=args.channel,
            l_freq=args.l_freq,
            h_freq=args.h_freq,
            target_fs=args.fs,
            epoch_sec=args.epoch_sec,
            zscore_recording=not args.no_zscore,
        )
        out_path = os.path.join(args.output_dir, f"{subj_id}.npz")
        np.savez_compressed(out_path, x=x, y=y)
        counts = np.bincount(y, minlength=5).tolist()
        print(f"{subj_id}: epochs={len(y)}, shape={x.shape}, dist[W,N1,N2,N3,R]={counts}")


if __name__ == "__main__":
    main()