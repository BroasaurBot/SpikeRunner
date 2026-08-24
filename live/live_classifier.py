"""Classify live Human SpikerBox data and stream game-control commands."""

from __future__ import annotations

import argparse
import socket
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import serial

from neural_network.model import classify_recent_signal, load_model

from .signal_processing import (
    DEFAULT_BAUD_RATE,
    DEFAULT_BUFFER_SIZE,
    DEFAULT_SAMPLE_RATE,
    decode_spiker_bytes,
    gaussian_low_pass,
    resolve_serial_device,
    time_axis,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPOSITORY_ROOT / "models" / "eye_gesture_mlp.pt"


def resolve_repository_path(path: Path | str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="Serial device path, or 'auto'")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE)
    parser.add_argument("--buffer-size", type=int, default=DEFAULT_BUFFER_SIZE)
    parser.add_argument("--sample-rate", type=float, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--host", default="localhost", help="Spiker Runner host")
    parser.add_argument("--port", type=int, default=8888, help="Spiker Runner port")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Model state-dict path")
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--no-plot", action="store_true", help="Disable the live signal plot")
    parser.add_argument("--save-last-run", type=Path, help="Optionally save the displayed signal as CSV")
    return parser


def run(arguments: argparse.Namespace) -> None:
    device = resolve_serial_device(arguments.device)
    model = load_model(resolve_repository_path(arguments.model))
    print(f"Reading Human SpikerBox data from {device}")

    try:
        game_socket = socket.create_connection((arguments.host, arguments.port), timeout=5)
    except OSError as error:
        raise RuntimeError(
            f"Could not connect to Spiker Runner at {arguments.host}:{arguments.port}. "
            "Start the game before the live classifier."
        ) from error

    try:
        serial_connection = serial.Serial(port=device, baudrate=arguments.baud)
    except Exception:
        game_socket.close()
        raise
    serial_connection.timeout = arguments.buffer_size / arguments.sample_rate
    times = np.asarray([], dtype=float)
    amplitudes = np.asarray([], dtype=float)
    event_times: list[float] = []
    movements: list[str] = []
    previous_time = 0.0

    if not arguments.no_plot:
        plt.ion()

    try:
        print("Live classifier started; press Ctrl-C to stop")
        while True:
            raw = serial_connection.read(arguments.buffer_size)
            decoded = decode_spiker_bytes(raw)
            if decoded.size < 2:
                continue
            filtered = np.abs(
                gaussian_low_pass(decoded, sample_rate=arguments.sample_rate)
            )
            current_times = time_axis(
                previous_time,
                len(filtered),
                arguments.buffer_size,
                arguments.sample_rate,
            )
            previous_time = float(current_times[-1])
            times = np.append(times, current_times)[-100_000:]
            amplitudes = np.append(amplitudes, filtered)[-100_000:]

            recent = pd.DataFrame(
                {"Time": times[-9_000:], "Amplitude": amplitudes[-9_000:]}
            )
            movement, confidence = classify_recent_signal(
                recent,
                model,
                centre=float(amplitudes.mean()),
                confidence_threshold=arguments.confidence,
            )
            game_socket.sendall(movement.encode("ascii"))
            event_times.append(previous_time)
            movements.append(movement)

            if not arguments.no_plot:
                plt.clf()
                plt.plot(times[-80_000:], amplitudes[-80_000:])
                colours = {"L": "blue", "R": "red", "B": "green"}
                for event_time, command in zip(event_times[-70:], movements[-70:]):
                    if command in colours:
                        plt.axvline(event_time, color=colours[command], alpha=0.2)
                plt.xlabel("Time (s)")
                plt.ylabel("Amplitude")
                plt.title(f"Command: {movement} ({confidence:.3f})")
                plt.pause(0.0001)
    except KeyboardInterrupt:
        print("Stopping live classifier")
    finally:
        if arguments.save_last_run and times.size:
            output = resolve_repository_path(arguments.save_last_run)
            output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"Time": times, "Amplitude": amplitudes}).to_csv(output, index=False)
        game_socket.close()
        serial_connection.close()
        if not arguments.no_plot:
            plt.ioff()
            plt.close("all")


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
