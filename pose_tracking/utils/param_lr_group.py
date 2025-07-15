def param_lr_group(model_without_ddp, config):
    param_groups = [
        {
            "params": [
                p
                for n, p in model_without_ddp.named_parameters()
                if "backbone." in n and p.requires_grad
            ],
            "lr": config.lr,
        },
        {
            "params": [
                p
                for n, p in model_without_ddp.named_parameters()
                if "backbone." not in n and p.requires_grad
            ],
            "lr": config.lr * config.lr_mult,
        },
    ]
    return param_groups
