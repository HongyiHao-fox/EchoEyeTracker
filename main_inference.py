"""Run the GazeTrak pipeline.

    python main_inference.py smoke
        Self-test of the signal processing and model on simulated audio.
        Needs no hardware and no trained model.

    python main_inference.py eval --checkpoint checkpoints/P01.pt --session collected_data/P01/session_12.h5
        MGAE on a recorded session, before and after the 15 s calibration
        fine-tune (Sec 6.1).

    python main_inference.py live --checkpoint checkpoints/P01.pt [--calibrate]
        Real-time tracking: plays the chirps, records the microphones and
        shows the predicted gaze point. --calibrate first runs the 15 s
        calibration and fine-tunes on it, as the paper does before each
        session.
"""

import argparse
from collections import deque
from typing import List, Optional

import numpy as np
import torch

from config import DEFAULT_EYE_DISTANCE_CM, DEFAULT_SCREEN_HEIGHT_CM, DEFAULT_SCREEN_WIDTH_CM, FeatureConfig
from data_acquisition.stimulus import PHASE_CALIBRATION
from model.gaze_trak_model import GazeTrakModel
from signal_processing.gaze_processor import StreamingFrontend, crop_window, make_tx_frame
from train import Session, calibrate, load_checkpoint, load_session, pick_device, session_mgae


def cmd_smoke(args) -> None:
    cfg = FeatureConfig()
    rng = np.random.default_rng(0)
    n_frames = cfg.ref_frames + cfg.window_frames + 10
    tx = np.tile(make_tx_frame(cfg), (n_frames, 1))
    audio = np.zeros((len(tx), cfg.n_mics), dtype=np.float32)
    for m in range(cfg.n_mics):  # direct path + one weaker echo per speaker
        for b in range(len(cfg.bands)):
            audio[:, m] += 0.1 * np.roll(tx[:, b], 30 + 3 * m) + 0.03 * np.roll(tx[:, b], 40 + 3 * m)
    audio += rng.normal(0, 0.005, audio.shape).astype(np.float32)

    frontend = StreamingFrontend(cfg)
    frames = np.concatenate([frontend.process(audio[i : i + 1024]) for i in range(0, len(audio), 1024)])
    x = torch.from_numpy(crop_window(frames[-cfg.window_frames :], cfg)).unsqueeze(0)
    model = GazeTrakModel(in_channels=cfg.n_channels).eval()
    with torch.no_grad():
        out = model(x)

    print(f"audio          {audio.shape} at {cfg.fs} Hz ({cfg.frame_rate:.1f} frames/s)")
    print(f"echo frames    {frames.shape} (frames, channels, centre-cropped pixels)")
    print(f"model input    {tuple(x.shape)} (batch, channels, frames, pixels)")
    print(f"model output   {tuple(out.shape)} -> {out.numpy().round(3).tolist()}")
    assert x.shape == (1, cfg.n_channels, cfg.window_frames, cfg.input_width)
    assert out.shape == (1, 2)
    print("Smoke test passed.")


def cmd_eval(args) -> None:
    args.device = pick_device(args.device)
    model, cfg = load_checkpoint(args.checkpoint, args.device)
    sess = load_session(args.session, cfg)
    frames = sess.test_frames()
    print(f"{sess.name}: {len(frames)} test windows")
    print(f"MGAE without calibration: {session_mgae(model, sess, frames, cfg, args.device, args.batch_size):.2f} deg")
    tuned = calibrate(model, sess, cfg, args)
    if tuned is not None:
        print(f"MGAE after calibration:   {session_mgae(tuned, sess, frames, cfg, args.device, args.batch_size):.2f} deg")


def cmd_live(args) -> None:
    import pygame

    from data_acquisition.audio_io import DuplexAudio, parse_device
    from data_acquisition.stimulus import StimulusSchedule

    args.device = pick_device(args.device)
    model, cfg = load_checkpoint(args.checkpoint, args.device)
    frontend = StreamingFrontend(cfg)
    history: deque = deque(maxlen=cfg.window_frames)

    pygame.init()
    screen = pygame.display.set_mode((800, 600)) if args.windowed else pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    pygame.mouse.set_visible(False)
    width, height = screen.get_size()
    font = pygame.font.SysFont(None, 28)
    clock = pygame.time.Clock()

    audio = DuplexAudio(cfg, play=not args.no_play, gain=args.tx_gain, device=parse_device(args.device_audio))
    audio.start()
    audio.begin_capture()

    schedule = StimulusSchedule.calibration(width, height, margin=20) if args.calibrate else None
    cal_start = audio.now()
    cal_frames: List[np.ndarray] = []
    cal_labels: List[np.ndarray] = []
    frame_count = 0

    def pump() -> None:
        """Turn all newly captured audio into echo-profile frames."""
        nonlocal frame_count
        for block in audio.drain():
            for frame in frontend.process(block):
                history.append(frame)
                if schedule is not None and audio.capture_t0 is not None:
                    t = audio.capture_t0 + (frame_count + 1) * cfg.frame_len / cfg.fs - cal_start
                    state = schedule.at(t)
                    cal_frames.append(frame)
                    cal_labels.append(np.array([np.nan, np.nan]) if state is None else np.array(state[:2]))
                frame_count += 1

    def predict_px() -> Optional[np.ndarray]:
        if len(history) < cfg.window_frames:
            return None
        x = torch.from_numpy(crop_window(np.stack(history), cfg)).unsqueeze(0).to(args.device)
        with torch.no_grad():
            return model(x)[0].cpu().numpy() * np.array([width, height])

    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
            pump()
            screen.fill((255, 255, 255))

            if schedule is not None:
                state = schedule.at(audio.now() - cal_start)
                if state is not None:
                    pygame.draw.circle(screen, (220, 0, 0), (int(state[0]), int(state[1])), 10)
                    pygame.display.flip()
                    clock.tick(120)
                    continue
                # Calibration finished: fine-tune on it, then start tracking.
                pump()
                labels = np.array(cal_labels, dtype=np.float32)
                phase = np.where(np.isnan(labels[:, 0]), -1, PHASE_CALIBRATION).astype(np.int8)
                sess = Session("live", "live calibration", np.stack(cal_frames), labels, phase,
                               (width, height), (args.screen_width_cm, args.screen_height_cm),
                               args.eye_distance_cm, cfg.window_frames)
                screen.fill((255, 255, 255))
                text = font.render("Fine-tuning on calibration...", True, (40, 40, 40))
                screen.blit(text, (20, 20))
                pygame.display.flip()
                tuned = calibrate(model, sess, cfg, args)
                if tuned is not None:
                    model = tuned
                schedule = None
                continue

            gaze = predict_px()
            if gaze is not None:
                pygame.draw.circle(screen, (30, 90, 220), (int(gaze[0]), int(gaze[1])), 18, width=4)
            info = f"{clock.get_fps():.0f} fps  |  ESC to quit" + (f"  |  {audio.xruns} audio dropouts" if audio.xruns else "")
            screen.blit(font.render(info, True, (120, 120, 120)), (20, 20))
            pygame.display.flip()
            clock.tick(60)
    finally:
        audio.stop()
        pygame.quit()


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GazeTrak inference.")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("smoke", help="Pipeline self-test on simulated audio.")

    def add_common(sp):
        sp.add_argument("--checkpoint", required=True)
        sp.add_argument("--device", default=None, help="Torch device: cuda / mps / cpu.")
        sp.add_argument("--batch-size", type=int, default=32)
        sp.add_argument("--workers", type=int, default=0)
        sp.add_argument("--calib-epochs", type=int, default=3)
        sp.add_argument("--calib-lr", type=float, default=1e-3)
        sp.add_argument("--calib-trainable", choices=["io", "all"], default="io")
        sp.add_argument("--no-random-crop", action="store_true")

    ev = sub.add_parser("eval", help="MGAE on a recorded session.")
    add_common(ev)
    ev.add_argument("--session", required=True, help="Session .h5 file.")

    lv = sub.add_parser("live", help="Real-time tracking.")
    add_common(lv)
    lv.add_argument("--calibrate", action="store_true", help="Run the 15 s calibration and fine-tune first.")
    lv.add_argument("--device-audio", default=None, help="sounddevice device name or index.")
    lv.add_argument("--tx-gain", type=float, default=0.3)
    lv.add_argument("--no-play", action="store_true", help="Hardware generates the chirps itself.")
    lv.add_argument("--windowed", action="store_true")
    lv.add_argument("--screen-width-cm", type=float, default=DEFAULT_SCREEN_WIDTH_CM)
    lv.add_argument("--screen-height-cm", type=float, default=DEFAULT_SCREEN_HEIGHT_CM)
    lv.add_argument("--eye-distance-cm", type=float, default=DEFAULT_EYE_DISTANCE_CM)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    {"smoke": cmd_smoke, "eval": cmd_eval, "live": cmd_live}[args.command](args)


if __name__ == "__main__":
    main()
