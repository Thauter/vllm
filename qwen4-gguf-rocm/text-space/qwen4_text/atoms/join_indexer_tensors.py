"""Join explicitly validated BF16 indexer Q/K tensors along output rows."""
import torch

def join_indexer_tensors(q, k, q_shape, k_shape):
    if not isinstance(q, torch.Tensor) or not isinstance(k, torch.Tensor):
        raise TypeError("indexer projection parts must be tensors")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or q.device != k.device:
        raise ValueError("indexer projection parts must share BF16 dtype and device")
    if tuple(q.shape) != tuple(q_shape) or tuple(k.shape) != tuple(k_shape):
        raise ValueError("indexer projection parts disagree with expected dimensions")
    return torch.cat((q, k), dim=0)
