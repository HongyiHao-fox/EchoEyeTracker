"""Shared settings for the GazeTrak reproduction.

Every default below comes from Li et al., "GazeTrak: Exploring Acoustic-based
Eye Tracking on a Glass Frame" (MobiCom '24). The section of the paper that
defines each value is noted next to it.
"""

from dataclasses import asdict, dataclass
from typing import Tuple

SPEED_OF_SOUND_M_S = 343.0


@dataclass(frozen=True)
class FeatureConfig:
    """Everything that decides how raw microphone audio becomes model input.

    It is saved inside every checkpoint so that inference rebuilds exactly the
    same features the model was trained on.
    """

    fs: int = 50_000  # Sec 3.1.1: ADC sampling rate
    frame_len: int = 600  # Sec 3.1.1: one FMCW chirp, 50000 / 600 = 83.3 Hz
    # Sec 3.1.1: S1 (right side) 18-21 kHz, S2 (left side) 21.5-24.5 kHz.
    bands: Tuple[Tuple[int, int], ...] = ((18_000, 21_000), (21_500, 24_500))
    n_mics: int = 8  # Sec 4.2: four microphones on each side
    filter_order: int = 4  # Sec 3.1.2: Butterworth band-pass (order not given)
    window_frames: int = 26  # Sec 3.2.2: 0.3 s * 50000 / 600 + 1
    center_crop: int = 70  # Sec 3.2.2: centre 70 pixels (23.8 cm)
    input_width: int = 60  # Sec 3.2.2: random 60 of those 70 pixels (20.4 cm)
    # "raw": the cross-correlation itself, as in the paper.
    # "envelope": magnitude of its analytic signal (phase removed).
    profile: str = "raw"
    # Frames at the start of a recording used to find each channel's
    # direct-path peak and amplitude scale (~1 s). Not specified in the paper.
    ref_frames: int = 83

    @property
    def n_channels(self) -> int:
        return self.n_mics * len(self.bands)  # 8 mics x 2 speakers = 16

    @property
    def frame_rate(self) -> float:
        return self.fs / self.frame_len

    @property
    def cm_per_pixel(self) -> float:
        """One-way distance covered by one sample of echo delay."""
        return SPEED_OF_SOUND_M_S * 100.0 / self.fs / 2.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bands"] = [list(b) for b in self.bands]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        d = dict(d)
        d["bands"] = tuple(tuple(int(f) for f in b) for b in d["bands"])
        return cls(**d)


# Sec 5: user study protocol.
CALIBRATION_SECONDS = 15.0  # four corners + centre before every session
GRID_COLS = 10  # screen divided into 100 regions
GRID_ROWS = 10
MIN_DWELL_SEC = 0.5  # time on each point: 0.5-3.5 s, mean 2 s
MAX_DWELL_SEC = 3.5
MOVE_SEC = 0.2  # "the instruction point would move quickly to that position"
SESSIONS_PER_PARTICIPANT = 12

# Sec 6.1: eyes ~60 cm from the screen centre. Measure your own setup and
# pass the real values to the recorder; they are stored in every session file.
DEFAULT_EYE_DISTANCE_CM = 60.0
DEFAULT_SCREEN_WIDTH_CM = 34.5
DEFAULT_SCREEN_HEIGHT_CM = 19.4

# Sec 3.2.2: training recipe.
EPOCHS = 30
LEARNING_RATE = 1e-2
BATCH_SIZE = 32  # not given in the paper
