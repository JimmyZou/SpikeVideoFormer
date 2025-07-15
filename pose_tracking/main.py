import os
import time
import torch
import random
import json
import numpy as np
import argparse
import torch.backends.cudnn as cudnn
import torch.optim as optim
import timm.optim.optim_factory as optim_factory
from torch.utils.tensorboard import SummaryWriter
from utils import misc, parse_config, param_lr_group
from datasets.build_dataloader import build_dataloader
from utils.visualize_test_example import visualize_events_motion
from models.spike_posenet import SpikePoseNet
from engine_runner import train_one_epoch, evaluate


def train(config):
    device = torch.device(config.device)

    # set dataset
    dataloader_train, dataloader_test = build_dataloader(config)

    # build model_SpikeNN
    model = SpikePoseNet(
        num_frames=config.num_frames,
        model_name=config.backbone,
        pretrained=config.pretrained,  # path to pretrained model
        detach_reset=config.detach_reset,
        return_interm=config.return_interm,
        att_mode=config.att_mode,
        cam_intr=dataloader_train.dataset.cam_intr,
        img_size=config.img_size,
        smpl_dir=config.smpl_dir,
        batch_size=config.batch_size,
        pose_dim=config.pose_dim,
    )

    # set DDP
    model.to(device)
    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if config.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            torch.nn.SyncBatchNorm.convert_sync_batchnorm(model),
            device_ids=[config.gpu],
            find_unused_parameters=False,
        )
        model_without_ddp = model.module
    # print(f"Model = {str(model_without_ddp)}")
    print(f"number of params (M): {n_parameters / 1e6:.2f}")

    # check learning rate
    batch_size = dataloader_train.batch_size
    eff_batch_size = batch_size * misc.get_world_size()
    if config.lr is None:  # only base_lr is specified
        config.lr = config.base_lr * eff_batch_size / 32
    print(f"base lr: {config.base_lr:.2e}")
    print(f"actual lr: {config.lr:.2e}")
    print(f"effective batch size: {eff_batch_size}")

    # set optimizer
    param_groups = param_lr_group.param_lr_group(model_without_ddp, config)
    # optimizer = optim.AdamW(param_groups)
    optimizer = optim_factory.Lamb(param_groups, trust_clip=True)
    scheduler1 = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=config.warmup_factor,
        end_factor=1.0,
        total_iters=config.warmup_epochs,
    )
    scheduler2 = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.decay_max_epochs
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[scheduler1, scheduler2],
        milestones=[config.warmup_epochs],
    )

    # load checkpoint if needed to resume training
    start_epoch = misc.load_model(
        config=config,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    # setup logger for training and validation
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(os.path.join(config.output_dir, "ckpt"), exist_ok=True)
    if misc.get_rank() == 0 and config.output_dir is not None and not config.eval:
        log_writer = SummaryWriter(log_dir=config.output_dir)
        print("log_dir: {}".format(log_writer.log_dir))
    else:
        log_writer = None

    # train
    start_time = time.time()
    best_pa_mpjpe = 1000
    for epoch in range(start_epoch, config.epochs):
        if config.distributed:
            dataloader_train.sampler.set_epoch(epoch)

        train_stats = train_one_epoch(
            model=model,
            dataloader_train=dataloader_train,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epoch=epoch,
            log_writer=log_writer,
            config=config,
        )

        # save checkpoint if needed
        if config.output_dir and ((epoch + 1) % 5 == 0 or (epoch + 1) == config.epochs):
            print("Saving model at epoch:", epoch)
            misc.save_model(
                config=config,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
            )

        # evaluation one epoch
        test_stats = evaluate(model, dataloader_test, device, config, log_writer, epoch)

        # save the best model
        best_pa_mpjpe = min(best_pa_mpjpe, test_stats["pa_mpjpe"])
        print(f"Best PA-MPJPE: {best_pa_mpjpe:.2f}")
        if config.output_dir and test_stats["pa_mpjpe"] == best_pa_mpjpe:
            print("Saving best model at epoch:", epoch)
            misc.save_model(
                config=config,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                is_best=True,
            )

        # log the performance to log.txt
        log_stats = {
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"test_{k}": v for k, v in test_stats.items()},
            "epoch": epoch,
            "n_parameters": n_parameters,
            "best_PAMPJPE": best_pa_mpjpe,
        }
        if config.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(
                os.path.join(config.output_dir, "evaluation.txt"),
                mode="a",
                encoding="utf-8",
            ) as f:
                f.write(json.dumps(log_stats) + "\n")
        # break
    end_time = time.time()
    total_time = end_time - start_time
    print("Training time: {:.2f} hours.".format(total_time / 3600))


def main():
    parser = argparse.ArgumentParser()
    # training environemnt and setting
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="logs/debug")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--visible_gpus", type=str, default="0,1")

    # distributed training parameters
    parser.add_argument("--world_size", default=1, type=int)
    parser.add_argument("--local-rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument("--dist_url", default="env://")
    args = parser.parse_args()

    config = parse_config.parse_yaml_config(args.config)
    for k, v in args.__dict__.items():
        config.__setattr__(k, v)
    # parse_config.print_config(config)

    os.environ["OMP_NUM_THREADS"] = "1"
    # https://discuss.pytorch.org/t/distributed-data-parallel-freezes-without-error-message/8009/27
    os.environ["NCCL_P2P_DISABLE"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = config.visible_gpus
    torch.set_num_threads(1)

    # prepare distributed training
    misc.init_distributed_mode(config)

    # set environment
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    cudnn.benchmark = True

    # train
    train(config)


if __name__ == "__main__":
    main()
