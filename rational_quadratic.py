import jax.numpy as jnp
from jax import Array


def rational_quadratic_kernel(x: Array, y: Array, weight=1.0, length_scale=1.0, a=1) -> float:
    """
    Rational Quadratic Kernel. Untested
    k(x, y) = weight^2 * (1 + ||x - y||^2 / (2 * alpha * length_scale^2))^-alpha
    Args:
        x (Array): Input data.
        y (Array): Input data.
        weight (float): The weight parameter.
        length_scale (float): The length scale parameter.
        a (float): The alpha parameter.
    """
    distance_sq = jnp.sum((x - y) ** 2, axis=-1)
    kernel = weight ** 2 * (1 + distance_sq / (2 * a * length_scale ** 2)) ** (-a)
    return kernel
