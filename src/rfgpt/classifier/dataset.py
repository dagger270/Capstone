"""RadioML 2018.01A dataset loader with SNR-stratified splits.

Paper Section III-A: 24 modulation classes, SNR from -20 to +30 dB in 2 dB steps,
1024-sample complex IQ frames. Splits are "stratified jointly by modulation class
and SNR bin."

The RadioML 2018.01A file (GOLD_XYZ_OSC.0001_1024.hdf5) is NOT bundled. Download it
from DeepSig and set its path in config. The HDF5 layout used here:
  X : (N, 1024, 2) float   -- IQ frames (I, Q)
  Y : (N, 24)      one-hot -- modulation label
  Z : (N, 1)       int     -- SNR in dB
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODULATION_CLASSES_2018 = [
    "OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
    "16APSK", "32APSK", "64APSK", "128APSK", "16QAM", "32QAM", "64QAM",
    "128QAM", "256QAM", "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC",
    "FM", "GMSK", "OQPSK",
]


@dataclass
class Split:
    idx_train: np.ndarray
    idx_val: np.ndarray
    idx_test: np.ndarray


def stratified_split(
    labels: np.ndarray,
    snr: np.ndarray,
    *,
    fractions=(0.70, 0.15, 0.15),
    seed: int = 0,
) -> Split:
    """Split indices stratified jointly by (class, SNR bin).

    For over-the-air data you should instead hold out whole capture sessions
    (see README / paper Section III-A); this joint stratification is for the
    public, i.i.d. RadioML frames.
    """
    rng = np.random.default_rng(seed)
    f_tr, f_va, f_te = fractions
    assert abs(f_tr + f_va + f_te - 1.0) < 1e-6, "fractions must sum to 1"

    idx_train, idx_val, idx_test = [], [], []
    strata = labels.astype(np.int64) * 1000 + snr.astype(np.int64)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(n * f_tr))
        n_va = int(round(n * f_va))
        idx_train.append(idx[:n_tr])
        idx_val.append(idx[n_tr : n_tr + n_va])
        idx_test.append(idx[n_tr + n_va :])

    return Split(
        np.concatenate(idx_train),
        np.concatenate(idx_val),
        np.concatenate(idx_test),
    )


class RadioMLDataset:
    """Lazy wrapper over the RadioML 2018.01A HDF5 file.

    Yields (iq_complex[1024], label_int, snr_db). Wrap it in a torch Dataset for
    training (see train.py), kept framework-light here so it imports without torch.
    """

    def __init__(self, hdf5_path: str, indices: np.ndarray | None = None):
        import h5py

        self._h5 = h5py.File(hdf5_path, "r")
        self.X = self._h5["X"]
        self.Y = self._h5["Y"]
        self.Z = self._h5["Z"]
        self.indices = (
            np.arange(self.X.shape[0]) if indices is None else np.asarray(indices)
        )

    @property
    def labels(self) -> np.ndarray:
        return np.argmax(self.Y[:], axis=1)

    @property
    def snr(self) -> np.ndarray:
        return self.Z[:].reshape(-1).astype(np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        frame = self.X[j]                       # (1024, 2)
        iq = (frame[:, 0] + 1j * frame[:, 1]).astype(np.complex64)
        label = int(np.argmax(self.Y[j]))
        snr_db = int(self.Z[j].reshape(-1)[0])
        return iq, label, snr_db

    def close(self) -> None:
        self._h5.close()
