"""HDF5 format of one recorded session.

Datasets
    audio    int16 (n_samples, n_mics)   microphone audio, full scale = 32767
    targets  float64 (n_rows, 4)         [t_sec, x_px, y_px, phase] for every
                                         displayed frame; t_sec is the time
                                         since the first audio sample, and
                                         phase is 0 = calibration, 1 = main
Attributes
    fs, frame_len, n_mics, bands, screen_w_px, screen_h_px, screen_w_cm,
    screen_h_cm, eye_distance_cm, participant, session, tx_played, tx_gain,
    xruns, created

Files written by the first version of recorder.py ("screen_coordinates",
float audio) can still be read.
"""

import datetime
from dataclasses import dataclass
from typing import Iterator, Tuple

import h5py
import numpy as np

from config import (
    CALIBRATION_SECONDS,
    DEFAULT_EYE_DISTANCE_CM,
    DEFAULT_SCREEN_HEIGHT_CM,
    DEFAULT_SCREEN_WIDTH_CM,
    FeatureConfig,
)

FORMAT_VERSION = 2


@dataclass
class SessionMeta:
    path: str
    fs: int
    n_mics: int
    screen_px: Tuple[int, int]
    screen_cm: Tuple[float, float]
    eye_distance_cm: float
    participant: str
    session: int
    targets: np.ndarray  # (n_rows, 4)


def save_session(
    path: str,
    audio: np.ndarray,
    targets: np.ndarray,
    cfg: FeatureConfig,
    screen_px: Tuple[int, int],
    screen_cm: Tuple[float, float],
    eye_distance_cm: float,
    participant: str,
    session: int,
    tx_played: bool,
    tx_gain: float,
    xruns: int,
) -> None:
    audio_i16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with h5py.File(path, "w") as f:
        f.create_dataset("audio", data=audio_i16, chunks=(min(len(audio_i16), cfg.fs), cfg.n_mics) if len(audio_i16) else None)
        f.create_dataset("targets", data=np.asarray(targets, dtype=np.float64))
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["fs"] = cfg.fs
        f.attrs["frame_len"] = cfg.frame_len
        f.attrs["n_mics"] = cfg.n_mics
        f.attrs["bands"] = np.asarray(cfg.bands, dtype=np.int64)
        f.attrs["screen_w_px"] = int(screen_px[0])
        f.attrs["screen_h_px"] = int(screen_px[1])
        f.attrs["screen_w_cm"] = float(screen_cm[0])
        f.attrs["screen_h_cm"] = float(screen_cm[1])
        f.attrs["eye_distance_cm"] = float(eye_distance_cm)
        f.attrs["participant"] = participant
        f.attrs["session"] = int(session)
        f.attrs["tx_played"] = bool(tx_played)
        f.attrs["tx_gain"] = float(tx_gain)
        f.attrs["xruns"] = int(xruns)
        f.attrs["created"] = datetime.datetime.now().isoformat(timespec="seconds")
        f.attrs["targets_columns"] = "t_sec, x_px, y_px, phase (0=calibration, 1=main)"


def read_meta(f: h5py.File, path: str) -> SessionMeta:
    a = f.attrs
    if "targets" in f:
        targets = np.asarray(f["targets"], dtype=np.float64)
    elif "screen_coordinates" in f:  # first recorder version: [t, x, y], no phase
        coords = np.asarray(f["screen_coordinates"], dtype=np.float64)
        phase = (coords[:, 0] >= CALIBRATION_SECONDS).astype(np.float64)
        targets = np.column_stack([coords[:, :3], phase])
    else:
        raise ValueError(f"{path}: no 'targets' or 'screen_coordinates' dataset.")
    return SessionMeta(
        path=path,
        fs=int(a.get("fs", a.get("audio_fs", 50_000))),
        n_mics=int(f["audio"].shape[1]),
        screen_px=(int(a.get("screen_w_px", 800)), int(a.get("screen_h_px", 600))),
        screen_cm=(
            float(a.get("screen_w_cm", DEFAULT_SCREEN_WIDTH_CM)),
            float(a.get("screen_h_cm", DEFAULT_SCREEN_HEIGHT_CM)),
        ),
        eye_distance_cm=float(a.get("eye_distance_cm", DEFAULT_EYE_DISTANCE_CM)),
        participant=str(a.get("participant", "")),
        session=int(a.get("session", -1)),
        targets=targets,
    )


def iter_audio(f: h5py.File, chunk: int) -> Iterator[np.ndarray]:
    """Audio as float32 in [-1, 1], in chunks of `chunk` samples."""
    ds = f["audio"]
    scale = 1.0 / 32768.0 if ds.dtype == np.int16 else 1.0
    for start in range(0, ds.shape[0], chunk):
        yield ds[start : start + chunk].astype(np.float32) * scale
