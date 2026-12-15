import numpy as np

from intrusion_detection.training import compute_class_weights


def test_power_half_is_square_root_of_inverse_frequency_normalized_to_mean_one():
    labels = np.array([0] * 90 + [1] * 10)
    weights = compute_class_weights(labels, num_classes=2, power=0.5)
    raw_weights = np.sqrt(np.array([100 / 90, 100 / 10]))
    np.testing.assert_allclose(weights.numpy(), raw_weights / raw_weights.mean(), rtol=1e-5)


def test_larger_power_gives_the_rare_class_relatively_more_weight():
    labels = np.array([0] * 90 + [1] * 10)
    half = compute_class_weights(labels, num_classes=2, power=0.5)
    full = compute_class_weights(labels, num_classes=2, power=1.0)
    assert full[1] / full[0] > half[1] / half[0]


def test_class_without_training_samples_gets_zero_weight():
    weights = compute_class_weights(np.array([0, 0, 1]), num_classes=3, power=0.5)
    assert weights[2] == 0.0
