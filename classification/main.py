# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import argparse
import datetime
import json
import numpy as np
import os
import time
import PIL

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import timm.optim.optim_factory as optim_factory
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

import utils.lr_decay_spikformer as lrd
import utils.misc as misc
import utils.parse_config as parse_config
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
from utils.kd_loss import DistillationLoss

from dataloader.datasets import build_dataloader
from engine_finetune import train_one_epoch, evaluate
import models.metaspikformer as metaspikformer


def train(config):
    # prepare distributed training
    device = torch.device(config.device)

    # set dataloader
    dataloader_train, dataloader_val = build_dataloader(config)

    # setup logger for training and validation
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(os.path.join(config.output_dir, "ckpt"), exist_ok=True)
    global_rank = misc.get_rank()
    if global_rank == 0 and config.output_dir is not None and not config.eval:
        log_writer = SummaryWriter(log_dir=config.output_dir)
        print("log_dir: {}".format(log_writer.log_dir))
    else:
        log_writer = None

    # setup mixup
    mixup_fn = None
    mixup_active = (
        config.mixup > 0 or config.cutmix > 0.0 or config.cutmix_minmax is not None
    )
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=config.mixup,
            cutmix_alpha=config.cutmix,
            cutmix_minmax=config.cutmix_minmax,
            prob=config.mixup_prob,
            switch_prob=config.mixup_switch_prob,
            mode=config.mixup_mode,
            label_smoothing=config.smoothing,
            num_classes=config.nb_classes,
        )

    # setup criterion for training
    if mixup_fn is not None:
        # smoothing is handled with mixup label transform
        criterion = SoftTargetCrossEntropy()
    elif config.smoothing > 0.0:
        criterion = LabelSmoothingCrossEntropy(smoothing=config.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    # replace criterion for knowledge distillation
    if config.kd:
        teacher_model = None
        if config.distillation_type == "none":
            config.distillation_type = "hard"
        print(f"Creating teacher model: {config.teacher_model}")
        # teacher_model_name = importlib.import_module("metaformer."+args.teacher_model)
        from models.metaformer import caformer_b36_in21ft1k

        teacher_model = caformer_b36_in21ft1k(
            pretrained=True, pretrained_path=config.teacher_model
        )
        teacher_model.to(device)
        teacher_model.eval()
        # wrap the criterion in our custom DistillationLoss, which
        # just dispatches to the original criterion if args.distillation_type is 'none'
        criterion = DistillationLoss(
            criterion,
            teacher_model,
            config.distillation_type,
            config.distillation_alpha,
            config.distillation_tau,
        )
    print(f"criterion = {str(criterion)}")

    # create spiking model
    if config.model_mode == "ms":
        model = metaspikformer.__dict__[config.model](
            kd=config.kd, detach_reset=config.detach_reset, att_mode=config.att_mode
        )
    elif config.model_mode == "sew":
        # model = models_sew.__dict__[args.model]()
        raise ValueError("SEW model is not supported yet")
    model.T = config.time_steps

    if config.finetune and not config.eval:
        checkpoint = torch.load(config.finetune, map_location="cpu")
        print(f"Load pre-trained checkpoint from: {config.finetune}")
        checkpoint_model = checkpoint["model"]
        # state_dict = model.state_dict()
        # for k in ["head.weight", "head.bias"]:
        #     if (
        #         k in checkpoint_model
        #         and checkpoint_model[k].shape != state_dict[k].shape
        #     ):
        #         print(f"Removing key {k} from pretrained checkpoint")
        #         del checkpoint_model[k]  # T=4

        # load pre-trained model
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)

        # if args.global_pool:
        #     assert set(msg.missing_keys) == {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}
        # else:
        #     assert set(msg.missing_keys) == {'head.weight', 'head.bias'}

        # manually initialize fc layer
        # trunc_normal_(model.head.weight, std=2e-5)  # T=4

    # move model to device
    model.to(device)
    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if config.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[config.gpu], find_unused_parameters=False
        )
        # model = torch.nn.parallel.DistributedDataParallel(
        #     torch.nn.SyncBatchNorm.convert_sync_batchnorm(model),
        #     device_ids=[config.gpu],
        #     find_unused_parameters=False,
        # )
        model_without_ddp = model.module
    # print(f"Model = {str(model_without_ddp)}")
    print(f"number of params (M): {n_parameters / 1e6:.2f}")

    # check learning rate
    eff_batch_size = config.batch_size * config.accum_iter * misc.get_world_size()
    if config.lr is None:  # only base_lr is specified
        config.lr = config.blr * eff_batch_size / 256
    print(f"base lr: {config.blr:.2e}")
    print(f"actual lr: {config.lr:.2e}")
    print(f"accumulate grad iterations: {config.accum_iter}")
    print(f"effective batch size: {eff_batch_size}")

    # build optimizer with layer-wise lr decay (lrd)
    param_groups = lrd.param_groups_lrd(
        model=model_without_ddp,
        weight_decay=config.weight_decay,
        layer_decay=config.layer_decay,
    )
    # optimizer = torch.optim.AdamW(param_groups, lr=args.lr) # lamb
    optimizer = optim_factory.Lamb(param_groups, trust_clip=True, lr=config.lr)
    loss_scaler = NativeScaler()

    # load checkpoint if needed to resume training
    start_epoch = misc.load_model(
        config=config,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
    )

    # evaluation only mode, early exit
    if config.eval:
        test_stats = evaluate(dataloader_val, model, device, log_writer, start_epoch)
        print(
            f"Accuracy of the network on the {len(dataloader_val.dataset)} "
            f"test images: {test_stats['acc1']:.1f}%"
        )
        # log the performance to log.txt
        log_stats = {
            **{f"test_{k}": v for k, v in test_stats.items()},
        }
        if config.output_dir and misc.is_main_process():
            with open(
                os.path.join(config.output_dir, "log.txt"), mode="a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(log_stats) + "\n")
        exit(0)

    print(f"Start training for {config.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0
    for epoch in range(start_epoch, config.epochs):
        if config.distributed:
            dataloader_train.sampler.set_epoch(epoch)

        # training one epoch
        train_stats = train_one_epoch(
            model,
            criterion,
            dataloader_train,
            optimizer,
            device,
            epoch,
            loss_scaler,
            config.clip_grad,
            mixup_fn,
            log_writer=log_writer,
            config=config,
        )

        # save checkpoint if needed
        if config.output_dir and (
            (epoch + 1) % config.save_freq == 0 or (epoch + 1) == config.epochs
        ):
            print("Saving model at epoch:", epoch)
            misc.save_model(
                config=config,
                model=model,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                loss_scaler=loss_scaler,
                epoch=epoch,
            )

        # evaluation one epoch
        test_stats = evaluate(dataloader_val, model, device, log_writer, epoch)
        print(
            f"Accuracy of the network on the {len(dataloader_val.dataset)}"
            f"test images: {test_stats['acc1']:.1f}%"
        )

        # save the best model
        max_accuracy = max(max_accuracy, test_stats["acc1"])
        print(f"Max accuracy: {max_accuracy:.2f}%")
        if config.output_dir and test_stats["acc1"] == max_accuracy:
            print("Saving model at epoch:", epoch)
            misc.save_model(
                config=config,
                model=model,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                loss_scaler=loss_scaler,
                epoch=epoch,
                is_best=True,
            )

        # log the performance to log.txt
        log_stats = {
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"test_{k}": v for k, v in test_stats.items()},
            "epoch": epoch,
            "n_parameters": n_parameters,
        }
        if config.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(
                os.path.join(config.output_dir, "log.txt"), mode="a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("Training time {}".format(total_time_str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="output_dir", help="path to save")
    parser.add_argument("--output_dir", default="output_dir", help="path to save")
    parser.add_argument("--device", default="cuda", help="device to use")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--resume", default="", help="resume from checkpoint")
    parser.add_argument("--eval", action="store_true", help="Perform evaluation only")
    parser.add_argument("--dist_eval", action="store_true", help="distributed eval")

    # distributed training parameters
    parser.add_argument("--world_size", default=1, type=int)
    parser.add_argument("--local-rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument("--dist_url", default="env://")
    args = parser.parse_args()

    config = parse_config.parse_yaml_config(args.config)
    for k, v in args.__dict__.items():
        config.__setattr__(k, v)

    # prepare distributed training
    misc.init_distributed_mode(config)

    # set environment
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    cudnn.benchmark = True

    os.environ["OMP_NUM_THREADS"] = "1"
    # https://discuss.pytorch.org/t/distributed-data-parallel-freezes-without-error-message/8009/27
    os.environ["NCCL_P2P_DISABLE"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    torch.set_num_threads(1)

    # train
    train(config)


if __name__ == "__main__":
    main()
