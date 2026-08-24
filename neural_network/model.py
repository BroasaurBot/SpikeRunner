"""Four-class MLP and inference helpers used by training and live control."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch import nn

NN_WINDOW_SIZE = 80
CLASS_LABELS = ("N", "L", "R", "B")
DEFAULT_CONFIDENCE_THRESHOLD = 0.99


class EyeGestureMLP(nn.Module):
    """MLP used to classify neutral, left, right, and double-blink windows."""

    def __init__(self) -> None:
        super().__init__()
        self.input_layer = nn.Linear(NN_WINDOW_SIZE, 64)
        self.layer1 = nn.Linear(64, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer3 = nn.Linear(64, 4)
        self.output_layer = nn.Linear(4, 4)
        self.relu = nn.ReLU()
        self.sig = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.tanh(self.input_layer(values))
        values = self.relu(self.layer1(values))
        values = self.relu(self.layer2(values))
        values = self.relu(self.layer3(values))
        return self.softmax(self.output_layer(values))


def load_model(checkpoint: Path | str) -> EyeGestureMLP:
    """Load the original state-dict checkpoint on the available device."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")

    model = EyeGestureMLP()
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch releases.
        state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def scale_down_signal(data: pd.DataFrame, scale_down: int = 100) -> pd.DataFrame:
    """Average consecutive samples and retain one value per downsampling block."""
    if scale_down < 1:
        raise ValueError("scale_down must be positive")
    return data.copy().rolling(window=scale_down).mean().dropna()[::scale_down].reset_index(drop=True)


def normalise_signal(data: pd.DataFrame, centre: float, strength: float = 100.0) -> pd.DataFrame:
    """Centre and scale the amplitude column using the original preprocessing."""
    if strength == 0:
        raise ValueError("strength must be non-zero")
    normalised = data.copy()
    normalised.iloc[:, 1] = (normalised.iloc[:, 1] - centre) / strength
    return normalised


def decision_from_scores(
    scores: torch.Tensor,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[str, float]:
    """Convert four model scores to the single-character controller protocol."""
    scores = scores.detach().flatten()
    if scores.numel() != len(CLASS_LABELS):
        raise ValueError(f"Expected four scores, received {scores.numel()}")

    probability, index = torch.max(scores, dim=0)
    confidence = float(probability.item())
    if confidence < confidence_threshold:
        return "N", confidence
    return CLASS_LABELS[int(index.item())], confidence


def classify_recent_signal(
    data: pd.DataFrame,
    model: EyeGestureMLP,
    *,
    centre: float | None = None,
    strength: float = 100.0,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[str, float]:
    """Classify the most recent 80-point downsampled signal window."""
    if data.shape[1] < 2:
        raise ValueError("Signal data must contain time and amplitude columns")

    centre = float(data.iloc[:, 1].mean()) if centre is None else centre
    processed = normalise_signal(data, centre, strength)
    processed = scale_down_signal(processed, 100)
    if len(processed) < NN_WINDOW_SIZE:
        return "N", 0.0

    window = processed.iloc[-NN_WINDOW_SIZE:, 1].to_numpy()
    tensor = torch.tensor(window, dtype=torch.float32)
    with torch.no_grad():
        scores = model(tensor)
    return decision_from_scores(scores, confidence_threshold)

