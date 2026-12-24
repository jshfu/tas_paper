"""Opt-in indexed cuEquivariance reductions for edge messages."""

from functools import lru_cache
from math import gcd

import jax
import jax.numpy as jnp


@lru_cache(maxsize=None)
def _polynomial(subscripts, dimensions):
    import cuequivariance as cue

    stp = cue.SegmentedTensorProduct.from_subscripts(subscripts)
    stp.add_path(*(None for _ in stp.operands), c=1.0, dims=dict(dimensions))
    modes = "".join(name for name, _ in dimensions if name != "u")
    stp = stp.flatten_modes(modes).split_mode("u", gcd(dict(dimensions)["u"], 32))
    return cue.SegmentedPolynomial.eval_last_operand(stp)


def _reduce(subscripts, dimensions, inputs, indices, receivers, nodes, angular, name):
    import cuequivariance_jax as cuex

    poly = _polynomial(subscripts, tuple(dimensions.items()))
    channels = dimensions["u"]
    dtype = jnp.result_type(*inputs)
    inputs = [x.astype(dtype).reshape(x.shape[0], -1) for x in inputs]
    return cuex.segmented_polynomial(
        poly, inputs,
        [jax.ShapeDtypeStruct((nodes, angular * channels), inputs[0].dtype)],
        indices=[*indices, receivers],
        method="uniform_1d" if jax.default_backend() == "gpu" else "naive",
        options={"math_dtype": "float32"}, name=name,
    )[0].reshape(nodes, angular, channels)


def visnet_vector_sum(s1, s2, values, harmonics, senders, receivers):
    nodes, angular, channels = values.shape
    dims = {"m": angular, "u": channels}
    transport = _reduce("u,mu,mu", dims, [s1, values], [None, senders],
                        receivers, nodes, angular, "visnet_transport_sum")
    geometry = _reduce("u,m,mu", dims, [s2, harmonics], [None, None],
                       receivers, nodes, angular, "visnet_geometry_sum")
    return transport + geometry


def esen_rotate_sum(rotation, messages, receivers, nodes):
    angular, inner = rotation.shape[1:]
    # segment_sum drops invalid destinations; give those edges a discard row.
    receivers = jnp.where((receivers >= 0) & (receivers < nodes), receivers, nodes)
    return _reduce(
        "ij,ju,iu", {"i": angular, "j": inner, "u": messages.shape[-1]},
        [rotation, messages], [None, None], receivers, nodes + 1, angular,
        "esen_rotate_sum",
    )[:nodes]
