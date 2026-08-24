# Spiker Runner

Spiker Runner is a three-lane, Subway Surfers-inspired game controlled by eye movements and blinks. A Human SpikerBox records electrophysiological activity around the eyes; a four-class neural network decodes the incoming signal; and the resulting commands control a custom Pygame endless runner in real time.

This repository extracts and documents the game, neural-network, training, signal-acquisition, and live-integration work developed by Riley Jones.

> [!IMPORTANT]
> This is an educational research prototype, not a medical device or accessibility product. It should not be used for diagnosis, treatment, safety-critical control, or unsupervised human experimentation.

## System overview

```mermaid
flowchart LR
    A["Electrodes around the eyes"] --> B["Human SpikerBox"]
    B -->|"230400-baud serial stream"| C["Decode and Gaussian-filter signal"]
    C --> D["Downsample and normalise 80-point window"]
    D --> E["Four-class MLP"]
    E -->|"N / L / R / B over TCP"| F["Spiker Runner"]
```

The model recognises four controller states:

| Output | Interpreted signal | Game action |
| --- | --- | --- |
| `N` | Neutral or low-confidence window | No action; reset gesture latch |
| `L` | Left eye movement | Move one lane left |
| `R` | Right eye movement | Move one lane right |
| `B` | Double blink | Fire a laser |

The original classifier is a multilayer perceptron with an 80-value input window, three 64-unit hidden layers, a four-unit intermediate layer, and four output scores. The preprocessing pipeline decodes the serial samples, applies a Gaussian frequency-domain low-pass filter, downsamples by averaging blocks of 100 samples, centres the amplitude, and applies the saved model to the most recent window.

![Historical signal-classification example](docs/images/signal_classification_example.png)

The figure above is a historical development output showing event detections over a recorded signal. It is illustrative rather than an independently validated performance result.

## Repository structure

```text
Spiker-Runner/
├── assets/             Game images and audio
├── data/               Private-data format documentation only
├── docs/images/        Historical development figures
├── game/               Pygame endless runner and TCP command receiver
├── live/               Serial acquisition, filtering, recording, and inference
├── models/             Curated pretrained four-class checkpoint
├── neural_network/     Shared MLP, dataset utilities, and training notebook
└── tests/              Hardware-independent checks
```

Raw human recordings, generated run logs, duplicate checkpoints, and earlier experimental classifiers are intentionally excluded.

## Installation

Python 3.11 is recommended.

```bash
git clone <your-github-repository-url>
cd Spiker-Runner
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Run without hardware

The game supports a keyboard-only demonstration:

```bash
python -m game.spiker_runner --keyboard-only
```

- Press `S` to start.
- Use the left and right arrow keys to change lanes.
- Use the up arrow or space bar to fire.
- Press `Q` on the start or game-over screen to quit.

## Run with a Human SpikerBox

Connect and configure the Human SpikerBox according to its hardware documentation and obtain appropriate consent before recording a person.

1. Start the game and its local controller server:

   ```bash
   python -m game.spiker_runner --host localhost --port 8888
   ```

2. In a second terminal, activate the same environment and start live classification:

   ```bash
   python -m live.live_classifier \
     --device auto \
     --model models/eye_gesture_mlp.pt \
     --host localhost \
     --port 8888
   ```

The classifier selects the final serial device reported by the operating system when `--device auto` is used. Pass a specific device, such as `/dev/cu.usbmodem...` or `COM3`, if automatic selection is incorrect. Use `--no-plot` to disable live plotting.

The game accepts the single-character protocol `N`, `L`, `R`, and `B` on TCP port `8888`. Commands are queued by the network thread and applied by the Pygame event loop.

## Record and train on private data

To open the labelled-signal recorder:

```bash
python -m live.live_recorder --device auto --output data/recordings
```

Enter a filename using one of the supported prefixes, then start and stop recording. See [data/README.md](data/README.md) for the CSV format and class naming convention.

After supplying private recordings, launch the cleaned training notebook from the repository root:

```bash
jupyter notebook neural_network/train_mlp.ipynb
```

The notebook performs a deterministic, stratified split at the recording-file level. Test recordings are removed from the training set before fitting. Saving a newly trained checkpoint is an explicit final step so the curated model is not overwritten accidentally.

## Historical results and interpretation

The original development runs showed that the MLP could learn separable signal patterns for neutral activity, left and right eye movements, and double blinks in the collected recordings. The archived training curves are retained as records of development:

| Training accuracy | Cross-entropy loss |
| --- | --- |
| ![Historical training accuracy](docs/images/historical_training_accuracy.png) | ![Historical training loss](docs/images/historical_training_loss.png) |

These plots must not be interpreted as evidence of subject-independent accuracy. The earlier notebook allowed overlap between nominal test files and the training collection; this repository corrects that split and therefore does not repeat the earlier perfect-confusion-matrix claim.

## Limitations

- Electrophysiological eye signals are sensitive to electrode placement, contact quality, motion, blinking, and environmental noise.
- The supplied model was developed from a small, subject-specific collection and should not be assumed to generalise to another person or recording session.
- A confidence threshold suppresses uncertain predictions but does not guarantee reliable control.
- The timing and filtering choices reflect a prototype rather than a clinically validated signal-processing pipeline.
- Retraining requires separately obtained recordings that are not distributed here for privacy reasons.

## Media and licensing notice

The image and sound files are retained so the historical game can run, but their original provenance and licensing were not recorded. Verify or replace these assets before making the repository public. No open-source licence is included while that provenance remains unresolved.

