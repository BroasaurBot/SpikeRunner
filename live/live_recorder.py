"""Record labelled Human SpikerBox signals for private model training."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import serial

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


def resolve_repository_path(path: Path | str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


class RecorderApp:
    def __init__(
        self,
        serial_connection: serial.Serial,
        *,
        output_directory: Path,
        buffer_size: int,
        sample_rate: float,
    ) -> None:
        import tkinter as tk

        self.serial_connection = serial_connection
        self.output_directory = output_directory
        self.buffer_size = buffer_size
        self.sample_rate = sample_rate
        self.times = np.asarray([], dtype=float)
        self.amplitudes = np.asarray([], dtype=float)
        self.previous_time = 0.0
        self.recording_start: int | None = None
        self.running = True

        self.root = tk.Tk()
        self.root.title("Human SpikerBox Recorder")
        self.status = tk.Label(self.root, text="🔴 Not recording")
        self.status.pack()
        self.filename = tk.Entry(self.root)
        self.filename.insert(0, "L_single_01")
        self.filename.pack()
        tk.Button(self.root, text="Start / stop recording", command=self.toggle_recording).pack()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def toggle_recording(self) -> None:
        if self.recording_start is None:
            self.recording_start = len(self.times)
            self.status.config(text="🟢 Recording")
            return

        name = Path(self.filename.get().strip()).stem
        if not name:
            print("No filename supplied; recording was not saved")
        else:
            self.output_directory.mkdir(parents=True, exist_ok=True)
            output = self.output_directory / f"{name}.csv"
            values = np.column_stack(
                (
                    self.times[self.recording_start :],
                    self.amplitudes[self.recording_start :],
                )
            )
            np.savetxt(output, values, delimiter=",")
            print(f"Saved {len(values)} samples to {output}")
        self.recording_start = None
        self.status.config(text="🔴 Not recording")

    def close(self) -> None:
        self.running = False

    def run(self) -> None:
        plt.ion()
        try:
            while self.running:
                raw = self.serial_connection.read(self.buffer_size)
                decoded = decode_spiker_bytes(raw)
                if decoded.size < 2:
                    self.root.update()
                    continue
                filtered = np.abs(
                    gaussian_low_pass(decoded, sample_rate=self.sample_rate)
                )
                current_times = time_axis(
                    self.previous_time,
                    len(filtered),
                    self.buffer_size,
                    self.sample_rate,
                )
                self.previous_time = float(current_times[-1])
                self.times = np.append(self.times, current_times)
                self.amplitudes = np.append(self.amplitudes, filtered)

                plt.clf()
                plt.plot(self.times[-80_000:], self.amplitudes[-80_000:])
                plt.xlabel("Time (s)")
                plt.ylabel("Amplitude")
                plt.pause(0.0001)
                self.root.update()
        except (KeyboardInterrupt, Exception) as error:
            if not isinstance(error, KeyboardInterrupt):
                # Tk raises an exception when its window is closed during update.
                if self.running:
                    raise
        finally:
            plt.ioff()
            plt.close("all")
            self.serial_connection.close()
            try:
                self.root.destroy()
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="Serial device path, or 'auto'")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE)
    parser.add_argument("--buffer-size", type=int, default=DEFAULT_BUFFER_SIZE)
    parser.add_argument("--sample-rate", type=float, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--output", type=Path, default=Path("data/recordings"))
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    device = resolve_serial_device(arguments.device)
    print(f"Reading Human SpikerBox data from {device}")
    connection = serial.Serial(port=device, baudrate=arguments.baud)
    connection.timeout = arguments.buffer_size / arguments.sample_rate
    RecorderApp(
        connection,
        output_directory=resolve_repository_path(arguments.output),
        buffer_size=arguments.buffer_size,
        sample_rate=arguments.sample_rate,
    ).run()


if __name__ == "__main__":
    main()
