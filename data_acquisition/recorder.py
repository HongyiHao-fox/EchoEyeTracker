"""Data collection following the GazeTrak user study (Sec 5).

The speakers play the FMCW chirps the whole time. Each session:
  1. press SPACE (glasses on, sitting ~60 cm from the screen),
  2. 15 s calibration: the red dot visits the four corners and the centre,
  3. 100 targets, one random point in each cell of a 10 x 10 grid, each held
     for 0.5-3.5 s; follow the dot with your eyes,
  4. the session is saved, then take the glasses off, put them on the table,
     put them back on, and press SPACE for the next one.

Usage:
    python -m data_acquisition.recorder --participant P01 \
        --screen-width-cm 34.5 --screen-height-cm 19.4 --eye-distance-cm 60
Press ESC to quit; an unfinished session is discarded.
"""

import argparse
import glob
import os
import re
from typing import List, Optional

import numpy as np
import pygame

from config import (
    DEFAULT_EYE_DISTANCE_CM,
    DEFAULT_SCREEN_HEIGHT_CM,
    DEFAULT_SCREEN_WIDTH_CM,
    SESSIONS_PER_PARTICIPANT,
    FeatureConfig,
)
from data_acquisition.audio_io import DuplexAudio, parse_device
from data_acquisition.session_io import save_session
from data_acquisition.stimulus import StimulusSchedule

BG_COLOR = (255, 255, 255)  # Sec 5: red dot on a white screen
DOT_COLOR = (220, 0, 0)
TEXT_COLOR = (40, 40, 40)
DOT_RADIUS = 10
DISPLAY_FPS = 120


def _next_session_index(folder: str) -> int:
    used = []
    for path in glob.glob(os.path.join(folder, "session_*.h5")):
        m = re.match(r"session_(\d+)\.h5$", os.path.basename(path))
        if m:
            used.append(int(m.group(1)))
    return max(used, default=0) + 1


def _draw_text(screen, font, lines: List[str]) -> None:
    w, h = screen.get_size()
    y = h // 2 - len(lines) * font.get_linesize() // 2
    for line in lines:
        surf = font.render(line, True, TEXT_COLOR)
        screen.blit(surf, (w // 2 - surf.get_width() // 2, y))
        y += font.get_linesize()


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Record GazeTrak sessions (FMCW audio + instruction points).")
    p.add_argument("--participant", required=True, help="Participant id, e.g. P01.")
    p.add_argument("--data-dir", default="collected_data")
    p.add_argument("--sessions", type=int, default=SESSIONS_PER_PARTICIPANT,
                   help="Sessions to record in this run (paper: 12).")
    p.add_argument("--screen-width-cm", type=float, default=DEFAULT_SCREEN_WIDTH_CM,
                   help="Visible width of the display, measured.")
    p.add_argument("--screen-height-cm", type=float, default=DEFAULT_SCREEN_HEIGHT_CM,
                   help="Visible height of the display, measured.")
    p.add_argument("--eye-distance-cm", type=float, default=DEFAULT_EYE_DISTANCE_CM,
                   help="Distance from the eyes to the screen centre.")
    p.add_argument("--tx-gain", type=float, default=0.3,
                   help="Chirp amplitude 0-1. Turn it down if the microphones clip.")
    p.add_argument("--no-play", action="store_true",
                   help="Do not play chirps (your hardware generates them itself).")
    p.add_argument("--device", default=None,
                   help="sounddevice device name or index (see `python -m sounddevice`).")
    p.add_argument("--windowed", action="store_true", help="800x600 window instead of fullscreen (testing only).")
    p.add_argument("--seed", type=int, default=None)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    cfg = FeatureConfig()
    out_dir = os.path.join(args.data_dir, args.participant)
    os.makedirs(out_dir, exist_ok=True)
    session_idx = _next_session_index(out_dir)
    last_session = session_idx + args.sessions - 1
    rng = np.random.default_rng(args.seed)

    pygame.init()
    if args.windowed:
        screen = pygame.display.set_mode((800, 600))
    else:
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    pygame.display.set_caption("GazeTrak data collection")
    pygame.mouse.set_visible(False)
    width, height = screen.get_size()
    font = pygame.font.SysFont(None, 36)
    clock = pygame.time.Clock()
    margin = DOT_RADIUS * 2

    audio = DuplexAudio(cfg, play=not args.no_play, gain=args.tx_gain, device=parse_device(args.device))
    audio.start()
    print(f"Screen {width}x{height} px = {args.screen_width_cm} x {args.screen_height_cm} cm, "
          f"eyes at {args.eye_distance_cm} cm. Saving to {out_dir}/")

    schedule: Optional[StimulusSchedule] = None
    t_start = 0.0
    log: List[List[float]] = []  # [clock_time, x, y, phase]
    message = [f"Participant {args.participant}: session {session_idx} of {last_session}",
               "Put the glasses on and sit ~60 cm from the screen.",
               "Follow the red dot with your eyes.",
               "Press SPACE to start, ESC to quit."]
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE and schedule is None:
                    if session_idx > last_session:
                        continue
                    schedule = StimulusSchedule.session(width, height, margin, rng)
                    log = []
                    audio.begin_capture()
                    t_start = audio.now()
                    print(f"Session {session_idx}: recording ({schedule.duration:.0f} s)...")

            screen.fill(BG_COLOR)
            if schedule is None:
                _draw_text(screen, font, message)
                pygame.display.flip()
                clock.tick(30)
                continue

            state = schedule.at(audio.now() - t_start)
            if state is None:
                samples = audio.end_capture()
                if audio.capture_t0 is None or samples.shape[0] == 0:
                    raise RuntimeError("No audio was captured. Check the input device.")
                targets = np.asarray(log, dtype=np.float64)
                targets[:, 0] -= audio.capture_t0
                path = os.path.join(out_dir, f"session_{session_idx:02d}.h5")
                save_session(
                    path, samples, targets, cfg,
                    screen_px=(width, height),
                    screen_cm=(args.screen_width_cm, args.screen_height_cm),
                    eye_distance_cm=args.eye_distance_cm,
                    participant=args.participant,
                    session=session_idx,
                    tx_played=not args.no_play,
                    tx_gain=args.tx_gain,
                    xruns=audio.xruns,
                )
                peak = float(np.abs(samples).max())
                print(f"Saved {path}: {samples.shape[0] / cfg.fs:.1f} s of audio, "
                      f"{len(targets)} target rows, peak level {peak:.2f}, xruns {audio.xruns}")
                if peak >= 0.99:
                    print("  WARNING: microphones clipped. Lower --tx-gain or the input gain.")
                if audio.xruns:
                    print("  WARNING: audio dropouts happened; this session may be misaligned.")
                schedule = None
                session_idx += 1
                if session_idx > last_session:
                    message = ["All sessions recorded. Press ESC to quit."]
                else:
                    message = [f"Session {session_idx - 1} saved.",
                               "Take the glasses off, put them on the table, then put them back on.",
                               f"Press SPACE for session {session_idx} of {last_session}, ESC to quit."]
                continue

            x, y, phase = state
            pygame.draw.circle(screen, DOT_COLOR, (int(round(x)), int(round(y))), DOT_RADIUS)
            pygame.display.flip()
            log.append([audio.now(), x, y, phase])
            clock.tick(DISPLAY_FPS)
    finally:
        if schedule is not None:
            audio.end_capture()
            print(f"Session {session_idx} was not finished and has been discarded.")
        audio.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
