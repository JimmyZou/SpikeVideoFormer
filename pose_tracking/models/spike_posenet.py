import torch
import torch.nn as nn
import numpy as np
from datasets.SMPL import SMPL
from utils.geometry import projection_torch, rot6d_to_rotmat
import sys

sys.path.append("..")
import models.backbone as backbone_models
from spikingjelly.clock_driven.neuron import (
    MultiStepParametricLIFNode,
    MultiStepLIFNode,
)


class Regressor(nn.Module):
    def __init__(self, channel=384, pose_dim=24 * 6):
        super(Regressor, self).__init__()
        # pose_dim=144 6D rotation matrix R=3x3
        self.decpose = nn.Linear(channel, pose_dim)
        self.dectrans = nn.Linear(channel, 3)
        self.decbeta = nn.Linear(channel, 10)

    def forward(self, x):
        # x: [B, T, C]
        pose = self.decpose(x)  # [B, T, pose_dim]
        tran = self.dectrans(x)  # [B, T, 3]
        beta = self.decbeta(x)  # [B, T, 10]
        return pose, tran, beta


class SpikePoseNet(nn.Module):
    def __init__(
        self,
        num_frames=8,
        model_name="metaspikformer_8_256",
        pretrained=None,  # path to pretrained model
        detach_reset=True,
        return_interm=True,
        att_mode="2D",
        cam_intr=None,
        img_size=256,
        smpl_dir="../smpl_model/models/smpl/SMPL_MALE.pkl",
        batch_size=8,
        pose_dim=24 * 6,
    ):
        super(SpikePoseNet, self).__init__()
        self.cam_intr = cam_intr
        self.num_frames = num_frames
        self.smpl = SMPL(smpl_dir, batch_size * num_frames)
        self.img_size = img_size

        self.backbone = getattr(backbone_models, model_name)(
            T=self.num_frames,
            detach_reset=detach_reset,
            return_interm=return_interm,
            pretrained=pretrained,
            att_mode=att_mode,
        )

        self.regressor = Regressor(
            channel=self.backbone.embed_dim[-1], pose_dim=pose_dim
        )

        self.lif = MultiStepLIFNode(tau=2.0, detach_reset=detach_reset, backend="cupy")

    def forward(self, x):
        # backbone forward, inputs: [B, T, C, H, W]
        B, T = x.shape[:2]
        x = self.backbone(x)[-1]
        x = x.flatten(3).mean(3)
        x = self.lif(x)

        # pose [B, T, 24*6], trans [B, T, 3], beta [B, T, 10]
        pose, trans, beta = self.regressor(x.permute(1, 0, 2))

        trans = trans.unsqueeze(dim=2)  # [B, T, 1, 3]
        pred_rotmats = rot6d_to_rotmat(pose).view(B, T, 24, 3, 3)

        verts, joints3d, _ = self.smpl(
            beta=beta.view(-1, 10),
            theta=None,
            get_skin=True,
            rotmats=pred_rotmats.view(-1, 24, 3, 3),
        )
        verts = verts.view(B, T, verts.size(1), verts.size(2)) + trans.detach()

        results = {}
        results["beta"] = beta  # [B, T, 10]
        results["pred_rotmats"] = pred_rotmats  # [B, T, 24, 3, 3]
        results["trans"] = trans  # [B, T, 1, 3]
        results["verts"] = verts  # [B, T, 6890, 3]
        results["joints3d"] = (
            joints3d.view(B, T, joints3d.size(1), joints3d.size(2)) + trans.detach()
        )  # [B, N, 24, 3]
        results["faces"] = torch.from_numpy(self.smpl.faces.astype(np.int64)).long()
        if self.cam_intr is not None:
            # [B, T, 24, 2]
            results["joints2d"] = projection_torch(
                results["joints3d"], self.cam_intr, self.img_size, self.img_size
            )
            results["cam_intr"] = self.cam_intr
        return results


if __name__ == "__main__":
    use_cuda = torch.cuda.is_available()
