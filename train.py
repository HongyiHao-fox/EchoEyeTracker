"""Train and evaluate the GazeTrak gaze model (Sec 3.2 and Sec 6).

Protocols (--protocol):
  cross-session  Paper's main result (Sec 6.1). Sessions are split into k folds
                 (12 sessions, 6 folds: train on 10, test on 2). Every test
                 session is scored twice: as is, and after fine-tuning a copy
                 of the model on that session's own 15 s calibration.
  in-session     Training and test data come from the same sessions, without
                 remounting (Sec 6.7.1). The last part of each session is held
                 out, with a gap so no test window shares a frame with training.
  all            Train on every session and save a model for main_inference.py.

User-adaptive model (Sec 6.4): train a base model on other people with
`--protocol all`, then pass it with `--init` when training on a new user.

Examples:
    python train.py --data-dir collected_data/P01
    python train.py --data-dir collected_data/P01 --protocol in-session
    python train.py --data-dir collected_data/P01 --protocol all --output checkpoints/P01.pt
"""

import argparse
import copy
import glob
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import BATCH_SIZE, EPOCHS, LEARNING_RATE, FeatureConfig
from data_acquisition.session_io import iter_audio, read_meta
from data_acquisition.stimulus import PHASE_CALIBRATION, PHASE_MAIN
from model.gaze_trak_model import GazeTrakModel, finetune
from signal_processing.gaze_processor import StreamingFrontend, crop_window


# --------------------------------------------------------------------------- data


@dataclass
class Session:
    path: str
    name: str
    features: np.ndarray  # (n_frames, n_channels, center_crop) float32
    labels: np.ndarray  # (n_frames, 2) gaze point in px at the end of each frame, NaN if none
    phase: np.ndarray  # (n_frames,) 0 calibration, 1 main, -1 no target yet
    screen_px: Tuple[int, int]
    screen_cm: Tuple[float, float]
    eye_distance_cm: float
    window: int

    def end_frames(self, phase: Optional[int] = None) -> np.ndarray:
        """Last-frame index of every complete, labelled window (optionally one phase)."""
        f = np.arange(self.window - 1, len(self.features))
        keep = self.phase[f] >= 0 if phase is None else self.phase[f] == phase
        return f[keep]

    def test_frames(self) -> np.ndarray:
        """Main-phase windows whose frames do not overlap the calibration."""
        main = self.end_frames(PHASE_MAIN)
        if len(main) == 0:
            return main
        first_main = int(np.argmax(self.phase == PHASE_MAIN))
        return main[main >= first_main + self.window - 1]


def load_session(path: str, cfg: FeatureConfig) -> Session:
    with h5py.File(path, "r") as f:
        meta = read_meta(f, path)
        if meta.fs != cfg.fs or meta.n_mics != cfg.n_mics:
            raise ValueError(
                f"{path}: recorded at {meta.fs} Hz with {meta.n_mics} mics, "
                f"expected {cfg.fs} Hz with {cfg.n_mics}."
            )
        frontend = StreamingFrontend(cfg)
        chunks = [frontend.process(a) for a in iter_audio(f, 200 * cfg.frame_len)]
        chunks.append(frontend.flush())
    features = np.concatenate(chunks, axis=0)

    # Label each frame with the dot shown when the frame ended (sample and hold).
    n = len(features)
    t_end = (np.arange(n) + 1) * cfg.frame_len / cfg.fs
    rows = np.searchsorted(meta.targets[:, 0], t_end, side="right") - 1
    valid = rows >= 0
    labels = np.full((n, 2), np.nan, dtype=np.float32)
    labels[valid] = meta.targets[rows[valid], 1:3]
    phase = np.full(n, -1, dtype=np.int8)
    phase[valid] = meta.targets[rows[valid], 3]

    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    name = f"{parent}/{os.path.splitext(os.path.basename(path))[0]}"
    return Session(path, name, features, labels, phase, meta.screen_px, meta.screen_cm,
                   meta.eye_distance_cm, cfg.window_frames)


def find_sessions(data_dirs: Sequence[str]) -> List[str]:
    paths = []
    for d in data_dirs:
        if os.path.isfile(d):
            paths.append(d)
        else:
            paths.extend(glob.glob(os.path.join(d, "**", "*.h5"), recursive=True))
    paths = sorted(set(paths))
    if not paths:
        raise FileNotFoundError(f"No .h5 session files found in {list(data_dirs)}.")
    return paths


class WindowDataset(Dataset):
    """0.3 s sliding windows (26 frames) over the echo profiles (Sec 3.2.2).

    Windows are cut when a sample is requested, not stored. During training
    a random 60 of the 70 pixels is kept each time (augmentation against the
    shift caused by remounting); for testing the centre 60 is used.
    """

    def __init__(self, sessions: List[Session], items: List[Tuple[int, np.ndarray]],
                 cfg: FeatureConfig, random_crop: bool):
        self.sessions = sessions
        self.cfg = cfg
        self.random_crop = random_crop
        parts = [np.column_stack([np.full(len(f), s), f]) for s, f in items if len(f)]
        self.index = np.concatenate(parts).astype(np.int64) if parts else np.zeros((0, 2), np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        s, f = self.index[i]
        sess = self.sessions[s]
        window = sess.features[f - sess.window + 1 : f + 1]
        offset = None
        if self.random_crop:
            offset = np.random.randint(0, self.cfg.center_crop - self.cfg.input_width + 1)
        x = crop_window(window, self.cfg, offset)
        y = (sess.labels[f] / np.asarray(sess.screen_px, dtype=np.float32)).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


# --------------------------------------------------------------------------- metric


def gaze_angle_deg(pred_px: np.ndarray, gt_px: np.ndarray, screen_px, screen_cm, eye_distance_cm: float) -> np.ndarray:
    """Angular error per point, Eq. 1 of the paper (law of cosines).

    The eye sits eye_distance_cm in front of the screen centre. d_eg and d_ep
    are the distances from the eye to the ground truth and the prediction,
    d_gp the distance between them on the screen.
    """
    cm_per_px = np.asarray(screen_cm, dtype=np.float64) / np.asarray(screen_px, dtype=np.float64)
    centre = np.asarray(screen_px, dtype=np.float64) / 2.0
    g = (np.asarray(gt_px, dtype=np.float64) - centre) * cm_per_px
    p = (np.asarray(pred_px, dtype=np.float64) - centre) * cm_per_px
    d_eg = np.sqrt((g ** 2).sum(axis=1) + eye_distance_cm ** 2)
    d_ep = np.sqrt((p ** 2).sum(axis=1) + eye_distance_cm ** 2)
    d_gp = np.sqrt(((g - p) ** 2).sum(axis=1))
    cos_theta = (d_eg ** 2 + d_ep ** 2 - d_gp ** 2) / (2.0 * d_eg * d_ep)
    return np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))


@torch.no_grad()
def predict(model, dataset: Dataset, device: str, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    for xb, _ in DataLoader(dataset, batch_size=batch_size * 4, shuffle=False):
        out.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2))


def session_mgae(model, sess: Session, frames: np.ndarray, cfg: FeatureConfig, device: str, batch_size: int) -> float:
    """Mean gaze angular error (MGAE, Sec 3.2.3) over the given windows."""
    if len(frames) == 0:
        return float("nan")
    ds = WindowDataset([sess], [(0, frames)], cfg, random_crop=False)
    pred_px = predict(model, ds, device, batch_size) * np.asarray(sess.screen_px)
    err = gaze_angle_deg(pred_px, sess.labels[frames], sess.screen_px, sess.screen_cm, sess.eye_distance_cm)
    return float(err.mean())


# --------------------------------------------------------------------------- training


def pick_device(requested: Optional[str]) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def new_model(cfg: FeatureConfig, args) -> GazeTrakModel:
    model = GazeTrakModel(in_channels=cfg.n_channels, output_dim=2, pretrained=args.pretrained)
    if args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        if FeatureConfig.from_dict(ckpt["feature_config"]) != cfg:
            raise ValueError(f"{args.init} was trained with different feature settings.")
        model.load_state_dict(ckpt["state_dict"])
    return model.to(args.device)


def make_loader(ds: Dataset, args, shuffle: bool = True) -> DataLoader:
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                      drop_last=shuffle and len(ds) > args.batch_size)


def train_model(model, train_ds: Dataset, args, eval_fn: Optional[Callable] = None):
    """Adam, lr 0.01, MSE on the normalised (x, y), fixed number of epochs (Sec 3.2.2).

    Addition to the paper: the learning rate ramps up linearly over the first
    epoch. Without it, Adam at 0.01 often blew up in the first steps and the
    model collapsed to predicting the screen average.
    """
    loader = make_loader(train_ds, args)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    warmup_steps = max(1, len(loader)) if args.warmup else 1
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup_steps))
    print(f"  training on {len(train_ds)} windows for {args.epochs} epochs ({args.device})")
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total, count = time.time(), 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(args.device), yb.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * xb.size(0)
            count += xb.size(0)
        msg = f"  epoch {epoch:2d}/{args.epochs}: train MSE {total / max(count, 1):.5f} ({time.time() - start:.0f} s)"
        if eval_fn is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
            msg += f" | test MGAE {eval_fn(model):.2f} deg"
        print(msg, flush=True)
    return model


def calibrate(model, sess: Session, cfg: FeatureConfig, args):
    """Copy of the model fine-tuned on this session's 15 s calibration, or None if it has none."""
    frames = sess.end_frames(PHASE_CALIBRATION)
    if len(frames) == 0 or args.calib_epochs <= 0:
        return None
    ds = WindowDataset([sess], [(0, frames)], cfg, random_crop=not args.no_random_crop)
    return finetune(copy.deepcopy(model), make_loader(ds, args), epochs=args.calib_epochs,
                    learning_rate=args.calib_lr, device=args.device, trainable=args.calib_trainable)


def save_checkpoint(path: str, model, cfg: FeatureConfig, args, sessions: List[Session]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_config": cfg.to_dict(),
            "train_args": {k: v for k, v in vars(args).items()},
            "sessions": [s.path for s in sessions],
        },
        path,
    )
    print(f"Saved model to {path}")


def load_checkpoint(path: str, device: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = FeatureConfig.from_dict(ckpt["feature_config"])
    model = GazeTrakModel(in_channels=cfg.n_channels, output_dim=2)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg


# --------------------------------------------------------------------------- protocols


def _mean_mgae(model, sessions, test: Dict[int, np.ndarray], cfg, args) -> float:
    return float(np.nanmean([session_mgae(model, sessions[i], f, cfg, args.device, args.batch_size)
                             for i, f in test.items()]))


def _print_table(header: Sequence[str], rows: List[Sequence]) -> None:
    print("\n" + f"{header[0]:<32}" + "".join(f"{h:>18}" for h in header[1:]))
    for row in rows:
        cells = [f"{v:>17.2f}°" if v is not None and not np.isnan(v) else f"{'-':>18}" for v in row[1:]]
        print(f"{row[0]:<32}" + "".join(cells))
    means = []
    for c in range(1, len(header)):
        vals = [r[c] for r in rows if r[c] is not None and not np.isnan(r[c])]
        means.append(float(np.mean(vals)) if vals else None)
    print(f"{'MEAN':<32}" + "".join(f"{m:>17.2f}°" if m is not None else f"{'-':>18}" for m in means))


def run_cross_session(sessions: List[Session], cfg: FeatureConfig, args) -> None:
    n = len(sessions)
    if n < 2:
        raise SystemExit("cross-session needs at least 2 sessions; use --protocol in-session.")
    k = max(2, min(args.folds, n))
    rows = []
    for fold, test_ids in enumerate(np.array_split(np.arange(n), k), 1):
        test_ids = [int(i) for i in test_ids]
        train_ids = [i for i in range(n) if i not in test_ids]
        print(f"\n=== Fold {fold}/{k}: test on {', '.join(sessions[i].name for i in test_ids)}")
        items = [(i, sessions[i].end_frames()[:: args.train_stride]) for i in train_ids]
        train_ds = WindowDataset(sessions, items, cfg, random_crop=not args.no_random_crop)
        test = {i: sessions[i].test_frames() for i in test_ids}
        model = new_model(cfg, args)
        train_model(model, train_ds, args, lambda m: _mean_mgae(m, sessions, test, cfg, args))
        for i in test_ids:
            s = sessions[i]
            before = session_mgae(model, s, test[i], cfg, args.device, args.batch_size)
            print(f"  {s.name}: {before:.2f} deg without calibration")
            tuned = calibrate(model, s, cfg, args)
            after = session_mgae(tuned, s, test[i], cfg, args.device, args.batch_size) if tuned else None
            if after is not None:
                print(f"  {s.name}: {after:.2f} deg after calibration fine-tune")
            rows.append((s.name, before, after))
    print(f"\nCross-session results ({k} folds). Paper: 5.9 deg without, 4.9 deg with calibration.")
    _print_table(["Session", "MGAE no calib", "MGAE calib"], rows)
    print("\nTo train the model used for inference: --protocol all --output <file>.pt")


def run_in_session(sessions: List[Session], cfg: FeatureConfig, args) -> None:
    if not 0.0 < args.test_fraction < 1.0:
        raise SystemExit("--test-fraction must be between 0 and 1.")
    items, test = [], {}
    for i, s in enumerate(sessions):
        main = s.end_frames(PHASE_MAIN)
        if len(main) < 4 * s.window:
            print(f"  skipping {s.name}: too short")
            continue
        split = int(main[int(len(main) * (1.0 - args.test_fraction))])
        test[i] = main[main >= split]
        train = s.end_frames()
        items.append((i, train[train <= split - s.window][:: args.train_stride]))
    if not test:
        raise SystemExit("No session is long enough for an in-session split.")
    train_ds = WindowDataset(sessions, items, cfg, random_crop=not args.no_random_crop)
    model = new_model(cfg, args)
    train_model(model, train_ds, args, lambda m: _mean_mgae(m, sessions, test, cfg, args))
    rows = [(sessions[i].name, session_mgae(model, sessions[i], f, cfg, args.device, args.batch_size))
            for i, f in test.items()]
    print(f"\nIn-session results (last {args.test_fraction:.0%} of every session held out). Paper: 3.6 deg.")
    _print_table(["Session", "MGAE"], rows)


def run_all(sessions: List[Session], cfg: FeatureConfig, args) -> None:
    items = [(i, s.end_frames()[:: args.train_stride]) for i, s in enumerate(sessions)]
    train_ds = WindowDataset(sessions, items, cfg, random_crop=not args.no_random_crop)
    model = new_model(cfg, args)
    train_model(model, train_ds, args)
    save_checkpoint(args.output, model, cfg, args, sessions)


# --------------------------------------------------------------------------- CLI


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train / evaluate the GazeTrak model.")
    p.add_argument("--data-dir", nargs="+", default=["collected_data"],
                   help="Folders (searched recursively) or .h5 files.")
    p.add_argument("--protocol", choices=["cross-session", "in-session", "all"], default="cross-session")
    p.add_argument("--folds", type=int, default=6, help="Cross-session folds (paper: 6 for 12 sessions).")
    p.add_argument("--test-fraction", type=float, default=0.2, help="In-session: held-out share of each session.")
    p.add_argument("--output", default="checkpoints/gaze_trak_model.pt", help="Model file (--protocol all).")
    p.add_argument("--init", default=None, help="Start from this checkpoint (user-adaptive model).")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--lr", type=float, default=LEARNING_RATE)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--train-stride", type=int, default=1,
                   help="Use every n-th window for training (faster; paper uses all).")
    p.add_argument("--no-random-crop", action="store_true", help="Disable the 60-of-70 pixel augmentation.")
    p.add_argument("--pretrained", action="store_true", help="ImageNet weights for the encoder.")
    p.add_argument("--no-warmup", dest="warmup", action="store_false",
                   help="Start at the full learning rate (no first-epoch ramp).")
    p.add_argument("--calib-epochs", type=int, default=3, help="Calibration fine-tune epochs (0 disables).")
    p.add_argument("--calib-lr", type=float, default=1e-3)
    p.add_argument("--calib-trainable", choices=["io", "all"], default="io",
                   help="io: first conv + decoder only; all: every layer.")
    p.add_argument("--profile", choices=["raw", "envelope"], default="raw", help="Echo-profile type.")
    p.add_argument("--eval-every", type=int, default=5, help="Print test MGAE every n epochs.")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: best available).")
    p.add_argument("--workers", type=int, default=0, help="DataLoader worker processes.")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    args.device = pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = FeatureConfig(profile=args.profile)

    paths = find_sessions(args.data_dir)
    print(f"Loading {len(paths)} session(s)...")
    sessions = []
    for path in paths:
        s = load_session(path, cfg)
        labelled = int((s.phase >= 0).sum())
        print(f"  {s.name}: {len(s.features)} frames ({len(s.features) / cfg.frame_rate:.0f} s), "
              f"{labelled} labelled, screen {s.screen_px[0]}x{s.screen_px[1]} px")
        sessions.append(s)

    {"cross-session": run_cross_session, "in-session": run_in_session, "all": run_all}[args.protocol](
        sessions, cfg, args
    )


if __name__ == "__main__":
    main()
