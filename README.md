# Echo Eye Tracker

## Overview

Echo Eye Tracker is a reproduction project of the Cornell University paper:

**["GazeTrak: Exploring Acoustic-based Eye Tracking on a Glass Frame"](https://arxiv.org/abs/2402.14634)**

The goal of this project is to reproduce and implement an acoustic-based eye-tracking system using the methods proposed in the paper. This is also my first deep learning project, covering the complete pipeline from acoustic signal processing to deep learning-based gaze estimation.

The original GazeTrak system introduces a novel wearable eye-tracking approach based on **active acoustic sensing**. Instead of relying on cameras, the system uses a speaker and multiple microphones mounted on a glasses frame to emit inaudible FMCW acoustic signals and capture the reflected signals from the eye region. These signals are transformed into echo profiles and processed by a customized deep learning model to continuously estimate gaze positions.

The paper demonstrates that acoustic-based eye tracking can achieve competitive accuracy while significantly reducing power consumption compared with camera-based solutions. The proposed system achieves a gaze tracking accuracy of **3.6° within the same session** and **4.9° across different sessions**, with a refresh rate of up to **83.3 Hz**.

---

## Motivation

This project was inspired by a collaboration with a friend who is developing an electronic eye system for a fursuit studio.

Initially, we considered using computer vision approaches such as the **YOLO11** object detection model for gaze tracking because of its simplicity and strong performance. However, camera-based eye-tracking solutions, especially those using infrared cameras, introduce several limitations:

- High power consumption, which is unsuitable for lightweight wearable devices.
- Potential concerns regarding long-term infrared exposure near the eyes.
- Dependence on lighting conditions and camera placement.

While exploring alternative approaches, my collaborator **Meco_Joyang** discovered a demo video in April 2025:

["可自动进行眼动追踪的智能眼镜"](https://www.bilibili.com/video/BV1Mx421f7Q7e/)

After learning about acoustic-based eye tracking, we realized that this approach could provide a promising alternative. Compared with camera-based systems, acoustic sensing offers advantages such as:

- Lower power consumption
- Better privacy preservation
- Reduced dependence on lighting conditions
- Potential suitability for long-term wearable applications

These advantages make acoustic eye tracking an attractive direction for future smart glasses and physical AGI-related interfaces.

---

## Project Goal

This project aims to reproduce the main components of GazeTrak:

1. **Acoustic sensing pipeline**
   - Generate FMCW acoustic signals.
   - Capture reflected signals from the eye region.
   - Extract echo profiles through signal processing.

2. **Deep learning gaze estimation**
   - Build a neural network model inspired by the paper.
   - Train the model to map acoustic patterns to gaze coordinates.

3. **Hardware implementation**
   - Explore a glasses-mounted acoustic sensing prototype.
   - Investigate low-power embedded deployment possibilities.

The original paper uses two speakers and eight microphones mounted on a glasses frame. The collected acoustic signals are processed into echo profiles, which are then fed into a ResNet-18-based deep learning pipeline for gaze prediction.

---

## How to use

### Hardware

- 2 speakers and 8 microphones on the glasses (paper Fig. 3f): output channel 0 = S1 (right, 18–21 kHz), output channel 1 = S2 (left, 21.5–24.5 kHz), input channels 0–7 = M1–M8.
- An audio interface that runs **8 inputs + 2 outputs at 50 kHz** in one duplex stream. Check yours with `python -m sounddevice`. Most 48 kHz interfaces cannot reproduce the 21.5–24.5 kHz band.
- If your board (e.g. a Teensy, as in the paper) plays the chirps itself, pass `--no-play`. It must then use the same 50 kHz clock and the same 600-sample chirps.

### 1. Record (paper Sec 5)

```bash
python main.py record --participant P01 --screen-width-cm 34.5 --screen-height-cm 19.4 --eye-distance-cm 60
```

Fullscreen white screen with a red dot. Each session is a 15 s calibration (four corners and the centre), then 100 targets, one per cell of a 10×10 grid, held 0.5–3.5 s each (≈215 s in total). Take the glasses off and put them back on between sessions. The paper records 12 sessions. Measure your display and viewing distance: the angular error depends on them. Files go to `collected_data/P01/session_XX.h5`.

### 2. Evaluate and train (paper Sec 3.2, 6)

```bash
python main.py train --data-dir collected_data/P01                          # cross-session, 6 folds (paper Sec 6.1)
python main.py train --data-dir collected_data/P01 --protocol in-session    # same-session split (Sec 6.7.1)
python main.py train --data-dir collected_data/P01 --protocol all --output checkpoints/P01.pt
```

Cross-session prints the MGAE of every held-out session, without and with the 15 s calibration fine-tune. User-adaptive model (Sec 6.4): train a base model with `--protocol all` on other participants, then pass it with `--init base.pt`. A full 6-fold run trains 6 ResNet-18 models for 30 epochs each; `--train-stride 2` halves the time.

### 3. Run

```bash
python main.py infer smoke                                                   # self-test, no hardware needed
python main.py infer eval --checkpoint checkpoints/P01.pt --session collected_data/P01/session_12.h5
python main.py infer live --checkpoint checkpoints/P01.pt --calibrate        # real-time gaze on screen
```

## Paper → code

| Paper | Where |
|---|---|
| FMCW 18–21 kHz / 21.5–24.5 kHz, 50 kHz, 600-sample frames (83.3 Hz) | `config.py`, `signal_processing/gaze_processor.py` |
| Butterworth band-pass, cross-correlation → echo profile | `EchoProfileExtractor` |
| Centre 70 px (23.8 cm), random 60 px crop, 0.3 s window → 16×26×60 input | `ProfileNormalizer`, `crop_window`, `WindowDataset` |
| Instruction points as ground truth, 15 s calibration, 10×10 regions | `data_acquisition/stimulus.py`, `recorder.py` |
| ResNet-18 encoder + fully connected decoder, MSE, Adam lr 0.01, 30 epochs | `model/gaze_trak_model.py`, `train.py` |
| MGAE by the law of cosines (Eq. 1) | `train.gaze_angle_deg` |
| Cross-session 6-fold, calibration fine-tune, in-session, user-adaptive | `train.py --protocol / --init` |

Not in the paper, chosen here (each is a flag):
- **Echo-profile alignment.** The direct-path peak is found in the first ~1 s and placed at the profile centre, as in Fig. 2c.
- **Learning-rate warm-up.** Linear over the first epoch (`--no-warmup` turns it off). Without it, Adam at 0.01 often collapsed to predicting the screen average.
- **Calibration fine-tune.** First conv + decoder, lr 1e-3, 3 epochs. Fine-tuning every layer on the five calibration points pulled all predictions toward them.

The MAX78002 microcontroller port (Sec 7) is not included.

---

## Reference

Li, Ke, et al.  
**"GazeTrak: Exploring Acoustic-based Eye Tracking on a Glass Frame."**  
ACM MobiCom 2024.