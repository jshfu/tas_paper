# Modified for the TAS paper: stabilize higher derivatives with a scaled norm.
# Copyright 2025 InstaDeep Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import jax
import jax.numpy as jnp


def safe_norm(
    x: jax.Array, axis: int | None = None, keepdims: bool = False
) -> jax.Array:
    """nan-safe norm."""
    x2 = jnp.sum(x**2, axis=axis, keepdims=keepdims)
    return jnp.where(x2 == 0.0, 0.0, jnp.where(x2 == 0, 1.0, x2) ** 0.5)


def scaled_safe_norm(x: jax.Array, axis: int) -> jax.Array:
    """Euclidean norm with a zero subgradient and scaled square-root derivatives."""
    # Homogeneity lets us use a detached scale without changing the derivative
    # of a nonzero norm. The squared sum passed to sqrt is then order one,
    # rather than producing large inverse powers in force-loss derivatives.
    scale = jnp.max(jnp.abs(x), axis=axis, keepdims=True)
    scale = jax.lax.stop_gradient(jnp.where(scale > 0, scale, 1))
    norm = scale * safe_norm(x / scale, axis=axis, keepdims=True)
    return jnp.squeeze(norm, axis)


def safe_divide(x: jax.Array, y: jax.Array) -> jax.Array:
    """Divide two arrays but return zero where the denominator is zero."""
    safe_y = jnp.where(y == 0.0, 1.0, y)
    return jnp.where(y == 0.0, 0.0, x / safe_y)
