"""A2P/P2A boundary prototypes and A/P fusion experiments.

A2P (Attention -> MLP) and P2A (MLP -> Attention) share the dense boundary
primitive: residual add + RMSNorm.  A/P experiments add the q/k RMSNorm+RoPE
kernel and the vectorised silu_mul epilogue used by Qwen3.
"""

__all__ = ["a2p_dense", "p2a_dense", "qk_norm_rope", "qk_norm_rope_kv", "rope_kv", "silu_mul"]


def a2p_dense(*args, **kwargs):
    from .dense_ops import a2p_dense as _impl

    return _impl(*args, **kwargs)


def p2a_dense(*args, **kwargs):
    from .dense_ops import p2a_dense as _impl

    return _impl(*args, **kwargs)


def qk_norm_rope(*args, **kwargs):
    from .a_p_ops import qk_norm_rope as _impl

    return _impl(*args, **kwargs)


def qk_norm_rope_kv(*args, **kwargs):
    from .a_p_ops import qk_norm_rope_kv as _impl

    return _impl(*args, **kwargs)


def rope_kv(*args, **kwargs):
    from .a_p_ops import rope_kv as _impl

    return _impl(*args, **kwargs)


def silu_mul(*args, **kwargs):
    from .a_p_ops import silu_mul as _impl

    return _impl(*args, **kwargs)
