"""Fixed spatial target contract, shared without importing the JF model."""

REPRESENTATION = "jf_densenet121_grid4x4_v1"
TARGET_SHAPE = (16, 1024)


def pool_cxr(tokens):
    """Use the same spatial average for real and generated classifier inputs."""
    if tokens.ndim != 3 or tuple(tokens.shape[1:]) != TARGET_SHAPE:
        raise ValueError("Expected spatial CXR tokens shaped (B, 16, 1024).")
    return tokens.mean(dim=1)
