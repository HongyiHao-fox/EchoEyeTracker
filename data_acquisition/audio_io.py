"""Full-duplex audio: play the FMCW chirps and record the microphones together.

In the paper a Teensy 4.1 drives both speakers and samples all eight
microphones on one clock (Sec 4.1). Here a single sounddevice stream does the
same: output channel 0 drives speaker S1 (18-21 kHz), output channel 1 drives
S2 (21.5-24.5 kHz), and input channels 0-7 are microphones M1-M8. Since output
and input share a stream, the chirp never drifts against the recording, which
keeps the echo profiles aligned for the whole session.

If your hardware plays the chirps by itself, pass play=False and only the
microphones are opened. Its sample clock must then match the recorder's.
"""

import queue
import time
from typing import Optional

import numpy as np
import sounddevice as sd

from config import FeatureConfig
from signal_processing.gaze_processor import make_tx_frame


def parse_device(value: Optional[str]):
    """'3' -> 3 (device index); names and None pass through."""
    if value is not None and value.isdigit():
        return int(value)
    return value


class DuplexAudio:
    def __init__(
        self,
        cfg: FeatureConfig,
        play: bool = True,
        gain: float = 0.3,
        device=None,
        blocksize: int = 0,
    ):
        if not 0.0 <= gain <= 1.0:
            raise ValueError("gain must be between 0 and 1.")
        self.cfg = cfg
        self.play = play
        self.gain = gain
        self._tx = make_tx_frame(cfg) * gain  # (frame_len, n_speakers)
        self._tx_pos = 0
        self._queue: "queue.Queue[np.ndarray]" = queue.Queue()
        self._capturing = False
        self._use_stream_clock = False
        self.capture_t0: Optional[float] = None  # clock time of the first captured sample
        self.xruns = 0

        kwargs = dict(
            samplerate=cfg.fs,
            blocksize=blocksize,
            dtype="float32",
            callback=self._callback,
            device=device,
        )
        try:
            if play:
                self.stream = sd.Stream(channels=(cfg.n_mics, self._tx.shape[1]), **kwargs)
            else:
                self.stream = sd.InputStream(channels=cfg.n_mics, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Could not open an audio stream with {cfg.n_mics} inputs"
                f"{' and 2 outputs' if play else ''} at {cfg.fs} Hz: {exc}\n"
                "Check the device with `python -m sounddevice` and pass --device."
            ) from exc

    # Called from the audio thread.
    def _callback(self, *args):
        if self.play:
            indata, outdata, frames, time_info, status = args
            idx = (self._tx_pos + np.arange(frames)) % self._tx.shape[0]
            outdata[:] = self._tx[idx]
            self._tx_pos = (self._tx_pos + frames) % self._tx.shape[0]
        else:
            indata, frames, time_info, status = args
        if status.input_overflow or (self.play and status.output_underflow):
            self.xruns += 1
        if not self._capturing:
            return
        if self.capture_t0 is None:
            block_sec = frames / self.cfg.fs
            if not self._use_stream_clock:
                self.capture_t0 = time.perf_counter() - block_sec - self._input_latency()
            elif time_info.inputBufferAdcTime > 0:
                self.capture_t0 = time_info.inputBufferAdcTime
            else:
                self.capture_t0 = time_info.currentTime - block_sec - self._input_latency()
        self._queue.put(indata.copy())

    def _input_latency(self) -> float:
        lat = self.stream.latency
        return float(lat[0] if isinstance(lat, (tuple, list)) else lat)

    def start(self) -> None:
        self.stream.start()
        time.sleep(0.2)  # let the stream settle and start reporting its clock
        self._use_stream_clock = self.stream.time > 0

    def stop(self) -> None:
        self.stream.stop()
        self.stream.close()

    def now(self) -> float:
        """Current time on the same clock as capture_t0, in seconds."""
        if self._use_stream_clock:
            return float(self.stream.time)
        return time.perf_counter()

    def begin_capture(self) -> None:
        self.drain()
        self.capture_t0 = None
        self.xruns = 0
        self._capturing = True

    def end_capture(self) -> np.ndarray:
        """Stop capturing and return everything recorded, shape (n_samples, n_mics)."""
        self._capturing = False
        time.sleep(0.05)
        blocks = self.drain()
        if not blocks:
            return np.zeros((0, self.cfg.n_mics), dtype=np.float32)
        return np.concatenate(blocks, axis=0)

    def drain(self):
        """All blocks captured since the last drain, in order."""
        blocks = []
        while True:
            try:
                blocks.append(self._queue.get_nowait())
            except queue.Empty:
                return blocks
