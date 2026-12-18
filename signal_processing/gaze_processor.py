"""FMCW echo-profile front end (GazeTrak Sec 3.1).

Pipeline for every microphone and every speaker band:

    raw audio -> Butterworth band-pass -> 600-sample frames
              -> cross-correlation with the transmitted chirp  (echo profile)
              -> align on the direct-path peak, keep the centre 70 pixels
              -> scale

The same code runs offline (training) and in real time (live inference), so
the model always sees identical features. The band-pass filter is causal and
keeps its state across calls, which makes feeding a whole recording at once
give the same result as feeding it block by block.
"""

from typing import List, Optional

import numpy as np
import scipy.signal

from config import FeatureConfig


def make_chirp(f_start: float, f_end: float, fs: int, n: int) -> np.ndarray:
    """One linear FMCW chirp of n samples sweeping f_start -> f_end."""
    t = np.arange(n) / fs
    return scipy.signal.chirp(t, f0=f_start, t1=n / fs, f1=f_end, method="linear")


def make_tx_frame(cfg: FeatureConfig) -> np.ndarray:
    """One period of the transmitted signal, shape (frame_len, n_speakers).

    Column 0 drives speaker S1 (18-21 kHz), column 1 drives S2 (21.5-24.5 kHz).
    The speakers repeat this period back to back (Fig. 2a).
    """
    return np.stack(
        [make_chirp(f0, f1, cfg.fs, cfg.frame_len) for f0, f1 in cfg.bands], axis=1
    ).astype(np.float32)


class EchoProfileExtractor:
    """Turns streaming microphone audio into full 600-pixel echo profiles.

    Output channel order is microphone-major: channel = mic * n_bands + band,
    so channels 0 and 1 are M1 with S1 and M1 with S2, and so on.
    """

    def __init__(self, cfg: FeatureConfig):
        if cfg.profile not in ("raw", "envelope"):
            raise ValueError(f"Unknown profile type '{cfg.profile}'.")
        self.cfg = cfg
        nyquist = cfg.fs / 2.0
        self._sos = []
        for f0, f1 in cfg.bands:
            if not 0 < f0 < f1 < nyquist:
                raise ValueError(f"Band {f0}-{f1} Hz does not fit below Nyquist ({nyquist} Hz).")
            self._sos.append(
                scipy.signal.butter(
                    cfg.filter_order, [f0, f1], btype="bandpass", fs=cfg.fs, output="sos"
                )
            )
        self._zi = [np.zeros((sos.shape[0], 2, cfg.n_mics)) for sos in self._sos]
        self._pending = np.zeros((0, cfg.n_channels))

        # Circular cross-correlation with the chirp, done in the frequency domain.
        # Because the speakers repeat the chirp every frame, any 600-sample
        # window holds one full period, so circular correlation is exact.
        tx = make_tx_frame(cfg).astype(np.float64)
        tx_conj = np.conj(np.fft.rfft(tx, axis=0)).T  # (n_bands, n_freqs)
        self._tx_conj = np.tile(tx_conj, (cfg.n_mics, 1))  # (n_channels, n_freqs)

    def process(self, block: np.ndarray) -> np.ndarray:
        """Feed audio of shape (n_samples, n_mics).

        Returns the echo profiles of every frame completed by this block,
        shape (n_frames, n_channels, frame_len), float32.
        """
        cfg = self.cfg
        block = np.asarray(block, dtype=np.float64)
        if block.ndim != 2 or block.shape[1] != cfg.n_mics:
            raise ValueError(f"Expected audio of shape (n, {cfg.n_mics}), got {block.shape}.")

        n_bands = len(cfg.bands)
        filtered = np.empty((block.shape[0], cfg.n_mics, n_bands))
        for b, sos in enumerate(self._sos):
            filtered[:, :, b], self._zi[b] = scipy.signal.sosfilt(sos, block, axis=0, zi=self._zi[b])

        pending = np.concatenate([self._pending, filtered.reshape(block.shape[0], -1)], axis=0)
        n_frames = pending.shape[0] // cfg.frame_len
        self._pending = pending[n_frames * cfg.frame_len :]
        if n_frames == 0:
            return np.zeros((0, cfg.n_channels, cfg.frame_len), dtype=np.float32)

        frames = pending[: n_frames * cfg.frame_len].reshape(n_frames, cfg.frame_len, cfg.n_channels)
        frames = frames.transpose(0, 2, 1)  # (n_frames, n_channels, frame_len)
        spectrum = np.fft.rfft(frames, axis=-1) * self._tx_conj[None]
        profiles = np.fft.irfft(spectrum, n=cfg.frame_len, axis=-1)
        if cfg.profile == "envelope":
            profiles = np.abs(scipy.signal.hilbert(profiles, axis=-1))
        return profiles.astype(np.float32)


class ProfileNormalizer:
    """Aligns each channel on its direct path, crops the centre, and scales.

    The time offset between playback and capture is unknown, so the lag of the
    direct speaker-to-microphone path differs per channel. Fig. 2c of the paper
    puts that path at distance 0 in the middle of the profile; here it is found
    as the strongest lag over the first frames and rolled to the centre. The
    centre 70 pixels around it are kept (Sec 3.2.2). Each channel is then
    divided by its own standard deviation over those same frames.
    """

    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg
        self.peak: Optional[np.ndarray] = None  # (n_channels,)
        self.scale: Optional[np.ndarray] = None  # (n_channels,)

    @property
    def fitted(self) -> bool:
        return self.peak is not None

    def _crop(self, profiles: np.ndarray) -> np.ndarray:
        n = self.cfg.frame_len
        half = self.cfg.center_crop // 2
        lags = np.arange(-half, self.cfg.center_crop - half)
        idx = (self.peak[:, None] + lags[None, :]) % n  # (n_channels, center_crop)
        channels = np.arange(profiles.shape[1])[:, None]
        return profiles[:, channels, idx]

    def fit(self, profiles: np.ndarray) -> None:
        if profiles.shape[0] == 0:
            raise ValueError("Need at least one frame to fit the normaliser.")
        self.peak = np.abs(profiles).mean(axis=0).argmax(axis=-1)
        cropped = self._crop(profiles)
        self.scale = cropped.std(axis=(0, 2)) + 1e-12

    def transform(self, profiles: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("ProfileNormalizer.fit must be called first.")
        out = self._crop(profiles) / self.scale[None, :, None]
        return out.astype(np.float32)


class StreamingFrontend:
    """Audio in, model-ready echo-profile frames out, offline or in real time.

    The first `cfg.ref_frames` frames are held back until the normaliser is
    fitted on them, then released, so live use and offline use give the same
    numbers for the same audio.
    """

    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg
        self.extractor = EchoProfileExtractor(cfg)
        self.normalizer = ProfileNormalizer(cfg)
        self._warmup: List[np.ndarray] = []

    def process(self, block: np.ndarray) -> np.ndarray:
        """Returns frames of shape (n, n_channels, center_crop)."""
        profiles = self.extractor.process(block)
        if self.normalizer.fitted:
            return self.normalizer.transform(profiles)
        self._warmup.append(profiles)
        buffered = np.concatenate(self._warmup, axis=0)
        if buffered.shape[0] < self.cfg.ref_frames:
            return self._empty()
        self._warmup = []
        self.normalizer.fit(buffered[: self.cfg.ref_frames])
        return self.normalizer.transform(buffered)

    def flush(self) -> np.ndarray:
        """Release held-back frames when the recording is shorter than the warm-up."""
        if self.normalizer.fitted or not self._warmup:
            return self._empty()
        buffered = np.concatenate(self._warmup, axis=0)
        self._warmup = []
        if buffered.shape[0] == 0:
            return self._empty()
        self.normalizer.fit(buffered)
        return self.normalizer.transform(buffered)

    def _empty(self) -> np.ndarray:
        return np.zeros((0, self.cfg.n_channels, self.cfg.center_crop), dtype=np.float32)


def crop_window(window: np.ndarray, cfg: FeatureConfig, offset: Optional[int] = None) -> np.ndarray:
    """(window_frames, n_channels, center_crop) -> model input (n_channels, window_frames, input_width).

    `offset` picks which 60 of the 70 pixels to keep. None means the centre
    crop, used for testing and live tracking; training passes a random offset.
    """
    if offset is None:
        offset = (cfg.center_crop - cfg.input_width) // 2
    x = window[:, :, offset : offset + cfg.input_width]
    return np.ascontiguousarray(x.transpose(1, 0, 2), dtype=np.float32)


if __name__ == "__main__":
    # Quick self-check with a simulated direct path and one echo per channel.
    cfg = FeatureConfig()
    tx = make_tx_frame(cfg)
    n_frames = 200
    rng = np.random.default_rng(0)
    audio = np.zeros((n_frames * cfg.frame_len, cfg.n_mics))
    tiled = np.tile(tx, (n_frames, 1))
    for m in range(cfg.n_mics):
        for b in range(len(cfg.bands)):
            audio[:, m] += np.roll(tiled[:, b], 40 + 5 * m) + 0.3 * np.roll(tiled[:, b], 52 + 5 * m)
    audio += rng.normal(0, 0.05, audio.shape)

    frontend = StreamingFrontend(cfg)
    out = np.concatenate([frontend.process(audio[i : i + 1024]) for i in range(0, len(audio), 1024)])
    print(f"{out.shape[0]} frames of shape {out.shape[1:]} (channels, pixels)")
    print(f"pixel size: {cfg.cm_per_pixel:.3f} cm, centre crop covers {cfg.center_crop * cfg.cm_per_pixel:.1f} cm")
    print("direct-path lag per channel:", frontend.normalizer.peak)
