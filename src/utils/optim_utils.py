from torch.optim import AdamW


def adamw_without_vector_decay(
    params, lr=1e-3, weight_decay=0.1, betas=(0.9, 0.99), eps=1e-8
):
    params = list(params)
    groups = [
        {"params": [p for p in params if p.ndim >= 2]},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    return AdamW(groups, lr=lr, weight_decay=weight_decay, betas=tuple(betas), eps=eps)
