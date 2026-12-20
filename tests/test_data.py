"""Tests for NeuralPeriod periodic datasets."""

import numpy as np
import pytest
import torch

from neuralperiod.data.periodic import (
    generate_periodic_dataset,
    sine_function,
)


def test_dataset_shapes() -> None:
    """Dataset should return tensors with expected shapes."""

    dataset = generate_periodic_dataset(
        train_points=100,
        test_points=200,
    )

    assert dataset.x_train.shape == (100, 1)
    assert dataset.y_train.shape == (100, 1)

    assert dataset.x_test.shape == (200, 1)
    assert dataset.y_test.shape == (200, 1)


def test_dataset_uses_float32() -> None:
    """Dataset tensors should use float32 for PyTorch models."""

    dataset = generate_periodic_dataset()

    assert dataset.x_train.dtype == torch.float32
    assert dataset.y_train.dtype == torch.float32
    assert dataset.x_test.dtype == torch.float32
    assert dataset.y_test.dtype == torch.float32


def test_sine_targets_are_correct() -> None:
    """Generated targets should actually represent sin(x)."""

    dataset = generate_periodic_dataset(
        function=sine_function,
    )

    expected = torch.sin(dataset.x_train)

    assert torch.allclose(
        dataset.y_train,
        expected,
        atol=1e-6,
    )


def test_training_range() -> None:
    """Training data should cover the configured interval."""

    dataset = generate_periodic_dataset()

    assert np.isclose(
        dataset.x_train[0].item(),
        0.0,
    )

    assert np.isclose(
        dataset.x_train[-1].item(),
        4 * np.pi,
        atol=1e-5,
    )


def test_invalid_training_range_raises_error() -> None:
    """Invalid intervals should be rejected."""

    with pytest.raises(ValueError):
        generate_periodic_dataset(
            train_start=10.0,
            train_end=5.0,
        )


@pytest.mark.parametrize("phase", [0.0, np.pi / 2, -np.pi / 4])
def test_phase_shifts_targets_only(phase: float) -> None:
    options = dict(train_points=17, test_points=23)
    original = generate_periodic_dataset(**options)
    shifted = generate_periodic_dataset(phase=phase, **options)
    repeated = generate_periodic_dataset(phase=phase, **options)

    for split, size in [("train", 17), ("test", 23)]:
        x = getattr(shifted, f"x_{split}")
        y = getattr(shifted, f"y_{split}")
        assert x.shape == y.shape == (size, 1)
        assert torch.equal(x, getattr(original, f"x_{split}"))
        assert torch.equal(y, getattr(repeated, f"y_{split}"))
        torch.testing.assert_close(y, torch.sin(x + phase))
        if phase == 0:
            assert torch.equal(y, getattr(original, f"y_{split}"))


def test_input_shift_scales_angular_phase_with_frequency() -> None:
    """A pi/4 input shift advances a double-frequency sine by pi/2."""

    def double_frequency(x: np.ndarray) -> np.ndarray:
        return np.sin(2 * x)

    dataset = generate_periodic_dataset(
        function=double_frequency,
        phase=np.pi / 4,
    )

    # sin(2x + pi/2) = cos(2x), an independent reference for both splits.
    torch.testing.assert_close(dataset.y_train, torch.cos(2 * dataset.x_train))
    torch.testing.assert_close(dataset.y_test, torch.cos(2 * dataset.x_test))


def test_zero_noise_matches_clean_dataset() -> None:
    """Zero noise should leave the dataset unchanged, whatever the seed."""

    clean = generate_periodic_dataset()
    zero_noise = generate_periodic_dataset(
        noise_std=0.0,
        noise_seed=123,
    )

    assert torch.equal(clean.x_train, zero_noise.x_train)
    assert torch.equal(clean.y_train, zero_noise.y_train)
    assert torch.equal(clean.x_test, zero_noise.x_test)
    assert torch.equal(clean.y_test, zero_noise.y_test)


def test_noise_is_added_to_training_targets() -> None:
    """Non-zero noise should perturb training targets by about noise_std."""

    noise_std = 0.1

    clean = generate_periodic_dataset(
        train_points=2000,
    )
    noisy = generate_periodic_dataset(
        train_points=2000,
        noise_std=noise_std,
        noise_seed=0,
    )

    residual = noisy.y_train - clean.y_train

    assert not torch.equal(noisy.y_train, clean.y_train)
    assert residual.std().item() == pytest.approx(noise_std, rel=0.1)
    assert abs(residual.mean().item()) < 0.02

    # Inputs and extrapolation targets stay clean.
    assert torch.equal(noisy.x_train, clean.x_train)
    assert torch.equal(noisy.x_test, clean.x_test)
    assert torch.equal(noisy.y_test, clean.y_test)


def test_noise_is_reproducible_with_fixed_seed() -> None:
    """The same seed should produce the same noisy dataset."""

    first = generate_periodic_dataset(noise_std=0.2, noise_seed=7)
    second = generate_periodic_dataset(noise_std=0.2, noise_seed=7)
    other = generate_periodic_dataset(noise_std=0.2, noise_seed=8)

    assert torch.equal(first.y_train, second.y_train)
    assert not torch.equal(first.y_train, other.y_train)


def test_noisy_dataset_shapes_and_dtype() -> None:
    """Noisy datasets should keep the usual column shapes and float32."""

    dataset = generate_periodic_dataset(
        train_points=100,
        test_points=200,
        noise_std=0.5,
        noise_seed=1,
    )

    assert dataset.x_train.shape == (100, 1)
    assert dataset.y_train.shape == (100, 1)
    assert dataset.x_test.shape == (200, 1)
    assert dataset.y_test.shape == (200, 1)

    assert dataset.y_train.dtype == torch.float32
    assert dataset.y_test.dtype == torch.float32


@pytest.mark.parametrize(
    "noise_std",
    [-0.1, float("nan"), float("inf"), float("-inf")],
    ids=["negative", "nan", "positive_inf", "negative_inf"],
)
def test_invalid_noise_std_raises_error(noise_std: float) -> None:
    """Negative or non-finite noise levels should be rejected."""

    with pytest.raises(ValueError, match="noise_std"):
        generate_periodic_dataset(
            noise_std=noise_std,
        )


def test_single_point_uses_each_interval_start() -> None:
    data = generate_periodic_dataset(
        train_start=-4.0, train_end=-2.0, test_end=-0.5,
        train_points=1, test_points=1,
    )

    torch.testing.assert_close(data.x_train, torch.tensor([[-4.0]]))
    torch.testing.assert_close(data.x_test, torch.tensor([[-2.0]]))
    torch.testing.assert_close(data.y_train, data.x_train.sin())
    torch.testing.assert_close(data.y_test, data.x_test.sin())


def test_high_frequency_signal_across_a_negative_training_range() -> None:
    def high_frequency(x: np.ndarray) -> np.ndarray:
        return np.sin(31.0 * x.astype(np.float64))

    data = generate_periodic_dataset(
        function=high_frequency, train_start=-1.75, train_end=-0.7,
        test_end=0.4, train_points=9, test_points=13,
    )

    torch.testing.assert_close(data.x_train[-1], data.x_test[0])
    torch.testing.assert_close(data.y_train[-1], data.y_test[0])
    for inputs, targets in ((data.x_train, data.y_train), (data.x_test, data.y_test)):
        expected = torch.sin(inputs.double() * 31.0).float()
        torch.testing.assert_close(targets, expected)


@pytest.mark.parametrize(
    ("options", "field"),
    [
        ({"train_points": 0}, "train_points"),
        ({"test_points": -1}, "test_points"),
        ({"train_start": -1.0, "train_end": -1.0}, "train_end"),
        ({"train_end": 2.0, "test_end": 2.0}, "test_end"),
    ],
)
def test_invalid_dataset_boundaries_name_the_parameter(options, field) -> None:
    with pytest.raises(ValueError, match=field):
        generate_periodic_dataset(**options)
