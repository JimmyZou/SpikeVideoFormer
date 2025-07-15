import torch
import torch.nn.functional as F
import numpy as np
from spikingjelly.clock_driven import functional
import utils.misc as misc
from utils.loss_funcs import (
    compute_losses,
    compute_mpjpe,
    compute_pa_mpjpe,
    compute_pelvis_mpjpe,
)


def train_one_epoch(
    model,
    dataloader_train,
    optimizer,
    scheduler,
    device,
    epoch,
    log_writer,
    config,
    print_freq=100,
):
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter(
        "backbone_lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}")
    )
    metric_logger.add_meter(
        "other_lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}")
    )
    header = "Epoch: [{}]".format(epoch)

    model.train(True)
    for iter, batch_data in enumerate(
        metric_logger.log_every(dataloader_train, print_freq, header)
    ):
        # if iter > print_freq:
        #     break

        # data: {img, events, theta, beta, trans, joints2d, joints3d, info}
        for k in batch_data.keys():
            if k != "info":
                batch_data[k] = batch_data[k].to(device=device, dtype=torch.float32)

        functional.reset_net(model)  # TODO: check the position of reset_net
        optimizer.zero_grad()

        out = model(batch_data[config.modality])  # input [B, T, C, H, W]
        loss_dict = compute_losses(out, batch_data, F.mse_loss, device, config)
        # mpjpe [B, T, 24]
        mpjpe = compute_mpjpe(out["joints3d"].detach(), batch_data["joints3d"])
        loss = (
            loss_dict["trans"]
            + loss_dict["theta"]
            + loss_dict["beta"]
            + loss_dict["joints3d"]
            + loss_dict["joints2d"]
        )

        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()

        for k, v in loss_dict.items():
            metric_logger.meters[k].update(v.item())
        metric_logger.update(mpjpe=1000 * mpjpe.mean().item())  # to millimeter
        backbone_lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(backbone_lr=backbone_lr)
        other_lr = optimizer.param_groups[1]["lr"]
        metric_logger.update(other_lr=other_lr)

        if log_writer is not None:
            total_iter = iter + epoch * len(dataloader_train)
            log_writer.add_scalar("train/loss", loss.detach().item(), total_iter)
            log_writer.add_scalar("train/backbone_lr", backbone_lr, total_iter)
            log_writer.add_scalar("train/other_lr", other_lr, total_iter)
            for k, v in loss_dict.items():
                log_writer.add_scalar(f"train/{k}", v.item(), total_iter)

    # update the learning rate
    scheduler.step()

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged train stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model, dataloader_test, device, config, log_writer, epoch, print_freq=50):
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = "Test:"

    # switch to evaluation mode
    model.eval()
    for iter, batch_data in enumerate(
        metric_logger.log_every(dataloader_test, print_freq, header)
    ):
        # if iter > print_freq:
        #     break

        # data: {img, events, theta, beta, trans, joints2d, joints3d, info}
        for k in batch_data.keys():
            if k != "info":
                batch_data[k] = batch_data[k].to(device=device, dtype=torch.float32)

        functional.reset_net(model)
        out = model(batch_data[config.modality])  # input [B, T, C, H, W]

        loss_dict = compute_losses(out, batch_data, F.mse_loss, device, config)
        # mpjpe, pa_mpjpe, pel_mpjpe [B, T, 24]
        mpjpe = compute_mpjpe(out["joints3d"], batch_data["joints3d"])
        pa_mpjpe = compute_pa_mpjpe(out["joints3d"], batch_data["joints3d"])
        pel_mpjpe = compute_pelvis_mpjpe(out["joints3d"], batch_data["joints3d"])
        loss = (
            loss_dict["trans"]
            + loss_dict["theta"]
            + loss_dict["beta"]
            + loss_dict["joints3d"]
            + loss_dict["joints2d"]
        )

        batch_size = batch_data["joints3d"].shape[0]
        for k, v in loss_dict.items():
            metric_logger.meters[k].update(v.item(), n=batch_size)
        metric_logger.meters["loss"].update(loss.item(), n=batch_size)
        metric_logger.meters["mpjpe"].update(
            1000 * mpjpe.mean().item(), n=batch_size
        )  # to millimeter
        metric_logger.meters["pel_mpjpe"].update(
            1000 * pel_mpjpe.mean().item(), n=batch_size
        )  # to millimeter
        metric_logger.meters["pa_mpjpe"].update(
            1000 * pa_mpjpe.mean().item(), n=batch_size
        )  # to millimeter

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    test_stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if log_writer is not None:
        for k, v in test_stats.items():
            log_writer.add_scalar(f"test/{k}", v, epoch)
    return test_stats
