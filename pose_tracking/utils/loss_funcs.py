import torch
import torch.nn.functional as F
from datasets.SMPL import batch_rodrigues
from utils.geometry import projection_torch, batch_compute_similarity_transform_torch


def compute_mpjpe(pred, target):
    # [B, T, 24, 3]
    mpjpe = torch.sqrt(torch.sum((pred - target) ** 2, dim=-1))
    return mpjpe


def compute_pa_mpjpe(pred, target):
    B, T, _, _ = pred.size()
    pred_hat = batch_compute_similarity_transform_torch(
        pred.view(-1, 24, 3), target.view(-1, 24, 3)
    )
    pa_mpjpe = torch.sqrt(torch.sum((pred_hat - target.view(-1, 24, 3)) ** 2, dim=-1))
    return pa_mpjpe.view(B, T, 24)


def compute_pelvis_mpjpe(pred, target):
    # [B, T, 24, 3]
    left_heap_idx = 1
    right_heap_idx = 2
    pred_pel = (
        pred[:, :, left_heap_idx : left_heap_idx + 1, :]
        + pred[:, :, right_heap_idx : right_heap_idx + 1, :]
    ) / 2
    pred = pred - pred_pel
    target_pel = (
        target[:, :, left_heap_idx : left_heap_idx + 1, :]
        + target[:, :, right_heap_idx : right_heap_idx + 1, :]
    ) / 2
    target = target - target_pel
    pel_mpjpe = torch.sqrt(torch.sum((pred - target) ** 2, dim=-1))
    return pel_mpjpe


def compute_pck(pred, target):
    pel_mpjpe = compute_pelvis_mpjpe(pred, target)
    pck = pel_mpjpe < 0.1
    return pck


def compute_pck_head(pred, target):
    # 0.5 head PCKh@0.5
    pel_mpjpe = compute_pelvis_mpjpe(pred, target)  # [B, T, 24]
    neck_idx = 12
    head_idx = 15
    thre = (
        0.5
        * 2
        * torch.sqrt(
            torch.sum(
                (
                    target[:, :, neck_idx : neck_idx + 1, :]
                    - target[:, :, head_idx : head_idx + 1, :]
                )
                ** 2,
                dim=-1,
            )
        )
    )
    pck = pel_mpjpe < thre
    return pck


def compute_pck_torso(pred, target):
    # 0.2 torso PCK@0.2
    pel_mpjpe = compute_pelvis_mpjpe(pred, target)
    neck_idx = 12
    pel_idx = 0
    thre = 0.2 * torch.sqrt(
        torch.sum(
            (
                target[:, :, neck_idx : neck_idx + 1, :]
                - target[:, :, pel_idx : pel_idx + 1, :]
            )
            ** 2,
            dim=-1,
        )
    )
    pck = pel_mpjpe < thre
    return pck


def compute_losses(out, target, mse_func, device, config):
    losses = {}

    if config.trans_loss > 0:
        tran_loss = mse_func(out["trans"], target["trans"])
        losses["trans"] = config.trans_loss * tran_loss
    else:
        losses["trans"] = torch.tensor([0], device=device).float()

    if config.theta_loss > 0:
        B, T, _ = target["theta"].size()
        # 72-> 24x 3x3 rotmats
        target_rotmats = batch_rodrigues(target["theta"].view(-1, 3)).view(
            B, T, 24, 3, 3
        )

        if config.use_geodesic_loss:
            eps = 1e-6
            # square geodesic loss arccos[(Tr(R1R2^T) -1 )/2]
            trace_rrt = torch.sum(
                out["pred_rotmats"] * target_rotmats, dim=(-2, -1)
            )  # [B, N, 24]
            degree_dif = torch.acos(
                torch.clamp(0.5 * (trace_rrt - 1), -1 + eps, 1 - eps)
            )
            theta_loss = torch.mean(degree_dif)
            # _pred = out['pred_rotmats'].view(-1, 3, 3)
            # _target = target_rotmats.view(-1, 3, 3)
            # m = torch.bmm(_pred, _target.transpose(1, 2))  # batch*3*3
            # cos = (m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2] - 1) / 2
            # cos = torch.min(cos, torch.ones([_target.size(0)], requires_grad=True, device=_pred.device))
            # cos = torch.max(cos, - torch.ones([_target.size(0)], requires_grad=True, device=_pred.device))
            # theta = torch.acos(cos)
            # theta_loss = torch.mean(theta)
        else:
            theta_loss = mse_func(out["pred_rotmats"], target_rotmats)
        losses["theta"] = config.theta_loss * theta_loss
    else:
        losses["theta"] = torch.tensor([0], device=device).float()

    if config.joints3d_loss > 0:
        joints3d_loss = mse_func(out["joints3d"], target["joints3d"])
        losses["joints3d"] = config.joints3d_loss * joints3d_loss
    else:
        losses["joints3d"] = torch.tensor([0], device=device).float()

    if config.joints2d_loss > 0:
        # print(torch.max(out['joints2d'].detach()), torch.max(target['joints2d'].detach()))
        pred_joints2d = torch.clamp(out["joints2d"], 0, 1)
        joints2d_loss = mse_func(pred_joints2d, target["joints2d"])
        losses["joints2d"] = config.joints2d_loss * joints2d_loss
    else:
        losses["joints2d"] = torch.tensor([0], device=device).float()

    if config.beta_loss > 0:
        # print('beta', out['beta'].shape, target['beta'].shape)
        beta_loss = mse_func(out["beta"], target["beta"])
        losses["beta"] = config.beta_loss * beta_loss
    else:
        losses["beta"] = torch.tensor([0], device=device).float()

    return losses
