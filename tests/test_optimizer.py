import numpy as np

from transformer.optimizer import Adam


def test_adam_reduces_a_simple_quadratic_loss():
    # Minimizing sum((param - target) ** 2) has gradient 2 * (param - target);
    # a correct optimizer should drive param toward target over many steps.
    param = np.array([10.0, -5.0])
    target = np.array([0.0, 0.0])
    optimizer = Adam(lr=0.1)

    for _ in range(300):
        grad = 2.0 * (param - target)
        optimizer.step([(param, grad)])

    assert np.all(np.abs(param - target) < 0.1)


def test_adam_allocates_moment_state_matching_parameter_shapes():
    param1 = np.zeros((2, 3))
    param2 = np.zeros(4)
    grad1 = np.ones((2, 3))
    grad2 = np.ones(4)

    optimizer = Adam(lr=0.01)
    optimizer.step([(param1, grad1), (param2, grad2)])

    assert optimizer.m[0].shape == (2, 3)
    assert optimizer.m[1].shape == (4,)
    assert optimizer.v[0].shape == (2, 3)
    assert optimizer.v[1].shape == (4,)


def test_adam_updates_parameters_in_place():
    param = np.array([1.0, 1.0])
    original_array_id = id(param)
    optimizer = Adam(lr=0.1)

    optimizer.step([(param, np.array([1.0, 1.0]))])

    assert id(param) == original_array_id
    assert not np.allclose(param, [1.0, 1.0])


def test_adam_zero_gradient_leaves_parameter_unchanged():
    param = np.array([3.0, -2.0])
    optimizer = Adam(lr=0.1)
    optimizer.step([(param, np.zeros(2))])
    assert np.allclose(param, [3.0, -2.0])
