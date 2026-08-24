"""Human SpikerBox serial decoding and signal filtering helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from serial.tools import list_ports

DEFAULT_SAMPLE_RATE = 20_000
DEFAULT_BUFFER_SIZE = 2_000
DEFAULT_BAUD_RATE = 230_400


def resolve_serial_device(requested: str = "auto") -> str:
    """Return an explicit serial device, or auto-select the final detected port."""
    if requested != "auto":
        return requested
    ports = list(list_ports.comports())
    if not ports:
        raise RuntimeError(
            "No serial device was detected. Connect the Human SpikerBox or pass "
            "--device with the appropriate port."
        )
    return ports[-1].device


def decode_spiker_bytes(data: bytes | bytearray | Sequence[int]) -> np.ndarray:
    """Decode the SpikerBox two-byte samples used by the original acquisition code."""
    values = np.asarray(list(data), dtype=np.uint8)
    decoded: list[int] = []
    index = 1  # The original stream treats the first byte as framing information.
    while index < len(values) - 1:
        if values[index] > 127:
            decoded.append((int(values[index]) & 127) * 128 + int(values[index + 1]))
            index += 1
        index += 1
    return np.asarray(decoded, dtype=float)


def gaussian_low_pass(
    signal: Sequence[float] | np.ndarray,
    *,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    sigma_hz: float = 25.0,
) -> np.ndarray:
    """Apply the original Gaussian low-pass filter in the frequency domain."""
    signal = np.asarray(signal, dtype=float)
    if signal.size < 2:
        return signal.copy()
    frequencies = np.fft.fftfreq(signal.size, d=1.0 / sample_rate)
    spectrum = np.fft.fft(signal)
    gaussian = np.exp(-(frequencies**2) / sigma_hz**2)
    return np.fft.ifft(spectrum * gaussian).real


def time_axis(start: float, sample_count: int, raw_buffer_size: int, sample_rate: float) -> np.ndarray:
    """Construct timestamps using the acquisition duration of a raw serial buffer."""
    if sample_count == 0:
        return np.asarray([], dtype=float)
    duration = raw_buffer_size / sample_rate
    return start + np.linspace(0.0, duration, sample_count, endpoint=True)

