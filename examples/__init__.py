"""Single-GPU examples for the TAS paper."""


def setup_gpu():
    import jax

    from scripts.common.cuda import configure_libraries

    configure_libraries()
    if jax.default_backend() != "gpu":
        raise RuntimeError("Install the cuda extra and select a GPU with CUDA_VISIBLE_DEVICES.")
    print("Device:", jax.devices()[0].device_kind, flush=True)
    jax.config.update("jax_default_matmul_precision", "highest")
