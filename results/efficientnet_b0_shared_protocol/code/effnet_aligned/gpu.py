"""GPU setup. Never hides the GPU (no CUDA_VISIBLE_DEVICES='' override)."""
import os


def configure_gpu() -> dict:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        del os.environ["CUDA_VISIBLE_DEVICES"]          # remove a CPU-only override if one leaked in
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    info = {"tensorflow": tf.__version__, "gpus": [g.name for g in gpus]}
    if gpus:
        info.update(tf.config.experimental.get_device_details(gpus[0]))
        import subprocess
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
                                            capture_output=True, text=True).stdout.strip()
    else:
        info["WARNING"] = ("No GPU visible to TensorFlow. Use the kernel 'EfficientNet aligned (TF GPU)'; "
                           "the default micromamba TF cannot load CUDA on this VM.")
    return info
