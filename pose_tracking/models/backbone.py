# from visualizer import get_local
import torch
import torch.nn as nn
from spikingjelly.clock_driven.neuron import (
    MultiStepParametricLIFNode,
    MultiStepLIFNode,
)
from timm.models.layers import to_2tuple, trunc_normal_, DropPath
import torch.nn.functional as F
from functools import partial


class BNAndPadLayer(nn.Module):
    def __init__(
        self,
        pad_pixels,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
    ):
        super(BNAndPadLayer, self).__init__()
        self.bn = nn.BatchNorm2d(
            num_features, eps, momentum, affine, track_running_stats
        )
        self.pad_pixels = pad_pixels

    def forward(self, input):
        output = self.bn(input)
        if self.pad_pixels > 0:
            if self.bn.affine:
                pad_values = (
                    self.bn.bias.detach()
                    - self.bn.running_mean
                    * self.bn.weight.detach()
                    / torch.sqrt(self.bn.running_var + self.bn.eps)
                )
            else:
                pad_values = -self.bn.running_mean / torch.sqrt(
                    self.bn.running_var + self.bn.eps
                )
            output = F.pad(output, [self.pad_pixels] * 4)
            pad_values = pad_values.view(1, -1, 1, 1)
            output[:, :, 0 : self.pad_pixels, :] = pad_values
            output[:, :, -self.pad_pixels :, :] = pad_values
            output[:, :, :, 0 : self.pad_pixels] = pad_values
            output[:, :, :, -self.pad_pixels :] = pad_values
        return output

    @property
    def weight(self):
        return self.bn.weight

    @property
    def bias(self):
        return self.bn.bias

    @property
    def running_mean(self):
        return self.bn.running_mean

    @property
    def running_var(self):
        return self.bn.running_var

    @property
    def eps(self):
        return self.bn.eps


class RepConv(nn.Module):
    def __init__(
        self,
        in_channel,
        out_channel,
        bias=False,
    ):
        super().__init__()
        # hidden_channel = in_channel
        conv1x1 = nn.Conv2d(in_channel, in_channel, 1, 1, 0, bias=False, groups=1)
        bn = BNAndPadLayer(pad_pixels=1, num_features=in_channel)
        conv3x3 = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, 3, 1, 0, groups=in_channel, bias=False),
            nn.Conv2d(in_channel, out_channel, 1, 1, 0, groups=1, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        self.body = nn.Sequential(conv1x1, bn, conv3x3)

    def forward(self, x):
        return self.body(x)


class SepConv(nn.Module):
    r"""
    Inverted separable convolution from MobileNetV2: https://arxiv.org/abs/1801.04381.
    """

    def __init__(
        self,
        dim,
        detach_reset,
        expansion_ratio=2,
        act2_layer=nn.Identity,
        bias=False,
        kernel_size=7,
        padding=3,
    ):
        super().__init__()
        med_channels = int(expansion_ratio * dim)
        self.lif1 = MultiStepLIFNode(tau=2.0, detach_reset=detach_reset, backend="cupy")
        self.pwconv1 = nn.Conv2d(dim, med_channels, kernel_size=1, stride=1, bias=bias)
        self.bn1 = nn.BatchNorm2d(med_channels)
        self.lif2 = MultiStepLIFNode(tau=2.0, detach_reset=detach_reset, backend="cupy")
        self.dwconv = nn.Conv2d(
            med_channels,
            med_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=med_channels,
            bias=bias,
        )  # depthwise conv
        self.pwconv2 = nn.Conv2d(med_channels, dim, kernel_size=1, stride=1, bias=bias)
        self.bn2 = nn.BatchNorm2d(dim)

    def forward(self, x):
        T, B, C, H, W = x.shape
        x = self.lif1(x)
        x = self.bn1(self.pwconv1(x.flatten(0, 1))).reshape(T, B, -1, H, W)
        x = self.lif2(x)
        x = self.dwconv(x.flatten(0, 1))
        x = self.bn2(self.pwconv2(x)).reshape(T, B, -1, H, W)
        return x


class MS_ConvBlock(nn.Module):
    def __init__(
        self,
        dim,
        detach_reset,
        mlp_ratio=4.0,
    ):
        super().__init__()

        self.Conv = SepConv(dim=dim, detach_reset=detach_reset)
        # self.Conv = MHMC(dim=dim)

        self.lif1 = MultiStepLIFNode(tau=2.0, detach_reset=detach_reset, backend="cupy")
        self.conv1 = nn.Conv2d(
            dim, dim * mlp_ratio, kernel_size=3, padding=1, groups=1, bias=False
        )
        # self.conv1 = RepConv(dim, dim*mlp_ratio)
        self.bn1 = nn.BatchNorm2d(dim * mlp_ratio)  # 这里可以进行改进
        self.lif2 = MultiStepLIFNode(tau=2.0, detach_reset=detach_reset, backend="cupy")
        self.conv2 = nn.Conv2d(
            dim * mlp_ratio, dim, kernel_size=3, padding=1, groups=1, bias=False
        )
        # self.conv2 = RepConv(dim*mlp_ratio, dim)
        self.bn2 = nn.BatchNorm2d(dim)  # 这里可以进行改进

    def forward(self, x):
        T, B, C, H, W = x.shape

        x = self.Conv(x) + x
        x_feat = x
        x = self.bn1(self.conv1(self.lif1(x).flatten(0, 1))).reshape(T, B, 4 * C, H, W)
        x = self.bn2(self.conv2(self.lif2(x).flatten(0, 1))).reshape(T, B, C, H, W)
        x = x_feat + x

        return x


class MS_MLP(nn.Module):
    def __init__(
        self,
        in_features,
        detach_reset,
        hidden_features=None,
        out_features=None,
        drop=0.0,
        layer=0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        # self.fc1 = linear_unit(in_features, hidden_features)
        self.fc1_conv = nn.Conv1d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = nn.BatchNorm1d(hidden_features)
        self.fc1_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )

        # self.fc2 = linear_unit(hidden_features, out_features)
        self.fc2_conv = nn.Conv1d(
            hidden_features, out_features, kernel_size=1, stride=1
        )
        self.fc2_bn = nn.BatchNorm1d(out_features)
        self.fc2_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )
        # self.drop = nn.Dropout(0.1)

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        T, B, C, H, W = x.shape
        N = H * W
        x = x.flatten(3)
        x = self.fc1_lif(x)
        x = self.fc1_conv(x.flatten(0, 1))
        x = self.fc1_bn(x).reshape(T, B, self.c_hidden, N).contiguous()

        x = self.fc2_lif(x)
        x = self.fc2_conv(x.flatten(0, 1))
        x = self.fc2_bn(x).reshape(T, B, C, H, W).contiguous()

        return x


class MS_Attention_RepConv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        sr_ratio=1,
        detach_reset=True,
    ):
        super().__init__()
        assert (
            dim % num_heads == 0
        ), f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125

        self.head_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )
        self.q_conv = nn.Sequential(RepConv(dim, dim, bias=False), nn.BatchNorm2d(dim))
        self.k_conv = nn.Sequential(RepConv(dim, dim, bias=False), nn.BatchNorm2d(dim))
        self.v_conv = nn.Sequential(RepConv(dim, dim, bias=False), nn.BatchNorm2d(dim))
        self.q_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )
        self.k_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )
        self.v_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )
        self.attn_lif = MultiStepLIFNode(
            tau=2.0, v_threshold=0.5, detach_reset=detach_reset, backend="cupy"
        )
        self.proj_conv = nn.Sequential(
            RepConv(dim, dim, bias=False), nn.BatchNorm2d(dim)
        )

    def forward(self, x):
        T, B, C, H, W = x.shape
        N = H * W

        x = self.head_lif(x)

        q = self.q_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)
        k = self.k_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)
        v = self.v_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)

        q = self.q_lif(q).flatten(3)
        q = (
            q.transpose(-1, -2)
            .reshape(T, B, N, self.num_heads, C // self.num_heads)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )

        k = self.k_lif(k).flatten(3)
        k = (
            k.transpose(-1, -2)
            .reshape(T, B, N, self.num_heads, C // self.num_heads)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )

        v = self.v_lif(v).flatten(3)
        v = (
            v.transpose(-1, -2)
            .reshape(T, B, N, self.num_heads, C // self.num_heads)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )

        x = k.transpose(-2, -1) @ v
        x = (q @ x) * self.scale

        x = x.transpose(3, 4).reshape(T, B, C, N).contiguous()
        x = self.attn_lif(x).reshape(T, B, C, H, W)
        x = x.reshape(T, B, C, H, W)
        x = x.flatten(0, 1)
        x = self.proj_conv(x).reshape(T, B, C, H, W)

        return x


class MS_Attention_3D_RepConv(nn.Module):
    def __init__(
        self,
        dim,
        sim_mode,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        sr_ratio=1,
        detach_reset=True,
    ):
        super().__init__()
        assert (
            dim % num_heads == 0
        ), f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125
        self.sim_mode = sim_mode

        self.head_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )
        self.q_conv = nn.Sequential(RepConv(dim, dim, bias=False), nn.BatchNorm2d(dim))
        self.k_conv = nn.Sequential(RepConv(dim, dim, bias=False), nn.BatchNorm2d(dim))
        self.v_conv = nn.Sequential(RepConv(dim, dim, bias=False), nn.BatchNorm2d(dim))
        self.q_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )
        self.k_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )
        self.v_lif = MultiStepLIFNode(
            tau=2.0, detach_reset=detach_reset, backend="cupy"
        )

        if self.sim_mode == "dot":
            self.attn_lif = MultiStepLIFNode(
                tau=2.0,
                v_threshold=0.5,
                v_reset=0.0,
                detach_reset=detach_reset,
                backend="cupy",
            )
        elif self.sim_mode == "hamming":
            self.attn_bn = nn.BatchNorm2d(dim)
            self.attn_lif = MultiStepLIFNode(
                tau=2.0,
                v_threshold=1.0,
                v_reset=0.0,
                detach_reset=detach_reset,
                backend="cupy",
            )
        else:
            raise NotImplementedError

        self.proj_conv = nn.Sequential(
            RepConv(dim, dim, bias=False), nn.BatchNorm2d(dim)
        )

    def forward(self, x):
        T, B, C, H, W = x.shape
        N = T * H * W

        x = self.head_lif(x)

        q = self.q_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)
        k = self.k_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)
        v = self.v_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)

        q = self.q_lif(q)
        q = (
            q.permute(1, 0, 3, 4, 2)  # [B, T, H, W, C]
            .flatten(1, 3)  # [B, THW, C]
            .reshape(B, N, self.num_heads, C // self.num_heads)  # [B, THW, M, C/M]
            .permute(0, 2, 1, 3)  # [B, M, THW, C/M]
            .contiguous()
        )

        k = self.k_lif(k)
        k = (
            k.permute(1, 0, 3, 4, 2)  # [B, T, H, W, C]
            .flatten(1, 3)  # [B, THW, C]
            .reshape(B, N, self.num_heads, C // self.num_heads)  # [B, THW, M, C/M]
            .permute(0, 2, 1, 3)  # [B, M, THW, C/M]
            .contiguous()
        )

        v = self.v_lif(v)
        v = (
            v.permute(1, 0, 3, 4, 2)  # [B, T, H, W, C]
            .flatten(1, 3)  # [B, THW, C]
            .reshape(B, N, self.num_heads, C // self.num_heads)  # [B, THW, M, C/M]
            .permute(0, 2, 1, 3)  # [B, M, THW, C/M]
            .contiguous()
        )

        if self.sim_mode == "dot":
            x = k.transpose(-2, -1) @ v
            x = (q @ x) * self.scale
        elif self.sim_mode == "hamming":
            x = (2 * k - 1).transpose(-2, -1) @ v
            x = (2 * q - 1) @ x
            # x = x / (2 * self.dim) + 0.5 * v
            x = x / (2 * self.dim)
        else:
            raise NotImplementedError

        x = (
            x.permute(0, 2, 1, 3)  # [B, THW, M, C/M]
            .reshape(B, N, C)  # [B, THW, C]
            .reshape(B, T, H, W, C)  # [B, T, H, W, C]
            .permute(1, 0, 4, 2, 3)  # [T, B, C, H, W]
            .contiguous()
        )

        if self.sim_mode == "dot":
            pass
        elif self.sim_mode == "hamming":
            x = self.attn_bn(x.flatten(0, 1)).reshape(T, B, C, H, W)
        else:
            raise NotImplementedError

        x = self.attn_lif(x)
        x = self.proj_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)

        return x


class MS_Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        detach_reset,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        sr_ratio=1,
        att_mode="2D",
    ):
        super().__init__()

        if att_mode == "2D":
            print("2D attention mode is used.")
            self.attn = MS_Attention_RepConv(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=drop,
                sr_ratio=sr_ratio,
                detach_reset=detach_reset,
            )
        elif att_mode == "3D_dot":
            print("3D attention Dot-product mode is used.")
            self.attn = MS_Attention_3D_RepConv(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=drop,
                sr_ratio=sr_ratio,
                detach_reset=detach_reset,
                sim_mode="dot",
            )
        elif att_mode == "3D_ham":
            print("3D attention Hamming distance mode is used.")
            self.attn = MS_Attention_3D_RepConv(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=drop,
                sr_ratio=sr_ratio,
                detach_reset=detach_reset,
                sim_mode="hamming",
            )
        else:
            raise NotImplementedError

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MS_MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            drop=drop,
            detach_reset=detach_reset,
        )

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class MS_DownSampling(nn.Module):
    def __init__(
        self,
        detach_reset,
        in_channels=2,
        embed_dims=256,
        kernel_size=3,
        stride=2,
        padding=1,
        first_layer=True,
    ):
        super().__init__()

        self.encode_conv = nn.Conv2d(
            in_channels,
            embed_dims,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )

        self.encode_bn = nn.BatchNorm2d(embed_dims)
        if not first_layer:
            self.encode_lif = MultiStepLIFNode(
                tau=2.0, detach_reset=detach_reset, backend="cupy"
            )

    def forward(self, x):
        T, B, _, _, _ = x.shape

        if hasattr(self, "encode_lif"):
            x = self.encode_lif(x)
        x = self.encode_conv(x.flatten(0, 1))
        _, _, H, W = x.shape
        x = self.encode_bn(x).reshape(T, B, -1, H, W).contiguous()

        return x


class Spiking_vit_MetaFormer(nn.Module):
    def __init__(
        self,
        img_size_h=128,
        img_size_w=128,
        patch_size=16,
        in_channels=2,
        embed_dim=[64, 128, 256],
        num_heads=[1, 2, 4],
        mlp_ratios=[4, 4, 4],
        num_classes=1000,  # pretrained model num_classes
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        depths=[6, 8, 6],
        sr_ratios=[8, 4, 2],
        T=1,
        detach_reset=True,
        return_interm=True,
        pretrained=None,
        att_mode="2D",
    ):
        super().__init__()
        self.depths = depths
        self.T = T
        self.return_interm = return_interm
        self.embed_dim = embed_dim
        self.pretrained = pretrained

        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, depths)
        ]  # stochastic depth decay rule

        self.downsample1_1 = MS_DownSampling(
            in_channels=in_channels,
            embed_dims=embed_dim[0] // 2,
            kernel_size=7,
            stride=2,
            padding=3,
            first_layer=True,
            detach_reset=detach_reset,
        )

        self.ConvBlock1_1 = nn.ModuleList(
            [
                MS_ConvBlock(
                    dim=embed_dim[0] // 2,
                    mlp_ratio=mlp_ratios,
                    detach_reset=detach_reset,
                )
            ]
        )

        self.downsample1_2 = MS_DownSampling(
            in_channels=embed_dim[0] // 2,
            embed_dims=embed_dim[0],
            kernel_size=3,
            stride=2,
            padding=1,
            first_layer=False,
            detach_reset=detach_reset,
        )

        self.ConvBlock1_2 = nn.ModuleList(
            [
                MS_ConvBlock(
                    dim=embed_dim[0],
                    mlp_ratio=mlp_ratios,
                    detach_reset=detach_reset,
                )
            ]
        )

        self.downsample2 = MS_DownSampling(
            in_channels=embed_dim[0],
            embed_dims=embed_dim[1],
            kernel_size=3,
            stride=2,
            padding=1,
            first_layer=False,
            detach_reset=detach_reset,
        )

        self.ConvBlock2_1 = nn.ModuleList(
            [
                MS_ConvBlock(
                    dim=embed_dim[1],
                    mlp_ratio=mlp_ratios,
                    detach_reset=detach_reset,
                )
            ]
        )

        self.ConvBlock2_2 = nn.ModuleList(
            [
                MS_ConvBlock(
                    dim=embed_dim[1],
                    mlp_ratio=mlp_ratios,
                    detach_reset=detach_reset,
                )
            ]
        )

        self.downsample3 = MS_DownSampling(
            in_channels=embed_dim[1],
            embed_dims=embed_dim[2],
            kernel_size=3,
            stride=2,
            padding=1,
            first_layer=False,
            detach_reset=detach_reset,
        )

        self.block3 = nn.ModuleList(
            [
                MS_Block(
                    detach_reset=detach_reset,
                    dim=embed_dim[2],
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratios,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[j],
                    sr_ratio=sr_ratios,
                    att_mode=att_mode,
                )
                for j in range(6)
            ]
        )

        self.downsample4 = MS_DownSampling(
            in_channels=embed_dim[2],
            embed_dims=embed_dim[3],
            kernel_size=3,
            stride=1,
            padding=1,
            first_layer=False,
            detach_reset=detach_reset,
        )

        self.block4 = nn.ModuleList(
            [
                MS_Block(
                    detach_reset=detach_reset,
                    dim=embed_dim[3],
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratios,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[j],
                    sr_ratio=sr_ratios,
                    att_mode=att_mode,
                )
                for j in range(2)
            ]
        )

        # load pretrained model
        self.init_weights()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def init_weights(self):
        if self.pretrained is None:
            print(
                f"No pre-trained weights for "
                f"{self.__class__.__name__}, "
                f"training start from scratch"
            )
            print("init_weighting.....")
            self.apply(self._init_weights)
            print("Time step: {:}".format(self.T))
        else:
            print(f"Loading pre-trained weights from {self.pretrained}")
            ckpt = torch.load(self.pretrained, map_location="cpu")
            _state_dict = ckpt["model"]
            state_dict = {}
            for k, v in _state_dict.items():
                state_dict[k.replace("backbone.", "")] = v
            msg = self.load_state_dict(state_dict, strict=False)
            print("--------------Successfully load pretrained model------------")
            print(f"[warning] {msg}")
            print(f"Spiking Time step: {self.T}")

    def forward_features(self, x):
        x = self.downsample1_1(x)
        for blk in self.ConvBlock1_1:
            x = blk(x)
        if self.return_interm:
            x1 = x.clone()  # [T, B, 32, h/2, w/2]

        x = self.downsample1_2(x)
        for blk in self.ConvBlock1_2:
            x = blk(x)
        if self.return_interm:
            x2 = x.clone()  # [T, B, 64, h/4, w/4]

        x = self.downsample2(x)
        for blk in self.ConvBlock2_1:
            x = blk(x)
        for blk in self.ConvBlock2_2:
            x = blk(x)
        if self.return_interm:
            x3 = x.clone()  # [T, B, 128, h/8, w/8]

        x = self.downsample3(x)
        for blk in self.block3:
            x = blk(x)
        if self.return_interm:
            x4 = x.clone()  # [T, B, 256, h/16, w/16]

        x = self.downsample4(x)
        for blk in self.block4:
            x = blk(x)
        if self.return_interm:
            x5 = x.clone()  # [T, B, 360, h/16, w/16]

        # [x1, x2, x3, x4, x5] -> [T,B,C,N]
        if self.return_interm:
            return [x1, x2, x3, x4, x5]
        else:
            return [x]

    def forward(self, x):
        assert x.dim() == 5, "Input tensor should be 5-dimensional"
        assert x.size(1) == self.T, f"Input tensor should have {self.T} dimension"
        # x [B, T, C, H, W] -> [T, B, C, H, W]
        x = x.transpose(0, 1)
        return self.forward_features(x)


def metaspikformer_8_256(**kwargs):
    # 15M parameters
    model = Spiking_vit_MetaFormer(
        img_size_h=224,
        img_size_w=224,
        patch_size=16,
        embed_dim=[64, 128, 256, 360],
        num_heads=8,
        mlp_ratios=4,
        in_channels=3,
        num_classes=1000,
        qkv_bias=False,
        # norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=8,
        sr_ratios=1,
        **kwargs,
    )
    return model


def metaspikformer_8_384(**kwargs):
    model = Spiking_vit_MetaFormer(
        img_size_h=224,
        img_size_w=224,
        patch_size=16,
        embed_dim=[96, 192, 384, 480],
        num_heads=8,
        mlp_ratios=4,
        in_channels=3,
        num_classes=1000,
        qkv_bias=False,
        # norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=8,
        sr_ratios=1,
        **kwargs,
    )
    return model


def metaspikformer_8_512(**kwargs):
    # 55M parameters
    model = Spiking_vit_MetaFormer(
        img_size_h=224,
        img_size_w=224,
        patch_size=16,
        embed_dim=[128, 256, 512, 640],
        num_heads=8,
        mlp_ratios=4,
        in_channels=3,
        num_classes=1000,
        qkv_bias=False,
        # norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=8,
        sr_ratios=1,
        **kwargs,
    )
    return model


def metaspikformer_8_768(**kwargs):
    model = Spiking_vit_MetaFormer(
        img_size_h=224,
        img_size_w=224,
        patch_size=16,
        embed_dim=[192, 384, 768, 960],
        num_heads=8,
        mlp_ratios=4,
        in_channels=3,
        num_classes=1000,
        qkv_bias=False,
        # norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=8,
        sr_ratios=1,
        **kwargs,
    )
    return model
