"""Dense A2P/P2A prototypes.

A2P (Attention -> MLP) and P2A (MLP -> Attention) share the same dense
boundary primitive: residual add + RMSNorm. The CUDA kernel fuses both and
keeps the summed activations in registers for the normalize pass.
"""

__all__ = ["a2p_dense", "p2a_dense"]


def a2p_dense(*args, **kwargs):
    from .dense_ops import a2p_dense as _impl

    return _impl(*args, **kwargs)


def p2a_dense(*args, **kwargs):
    from .dense_ops import p2a_dense as _impl

    return _impl(*args, **kwargs)
