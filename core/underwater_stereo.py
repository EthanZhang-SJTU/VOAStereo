"""Underwater stereo depth measurement with validity-aware optical-acoustic fusion.

The stereo backbone is adapted from MonSter: Marry Monodepth to Stereo
Unleashes Power (Cheng et al., CVPR 2025). See LICENSE for the upstream
MonSter Model License and its attribution notice.
"""

from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from core.update import BasicMultiUpdateBlock, BasicMultiUpdateBlock_mix2
from core.geometry import Combined_Geo_Encoding_Volume
from core.submodule import *
from core.refinement import REMP
from core.warp import disp_warp
import matplotlib.pyplot as plt

try:
    autocast = torch.cuda.amp.autocast
except:
    class autocast:
        def __init__(self, enabled):
            pass
        def __enter__(self):
            pass
        def __exit__(self, *args):
            pass
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_depth_module_dir = str(PROJECT_ROOT / "Depth-Anything-V2-list3")
if _depth_module_dir not in sys.path:
    sys.path.insert(0, _depth_module_dir)
from depth_anything_v2.dpt import DepthAnythingV2, DepthAnythingV2_decoder

    
def compute_scale_shift(monocular_depth, gt_depth, mask=None):
    """
    计算 monocular depth 和 ground truth depth 之间的 scale 和 shift.
    
    参数:
    monocular_depth (torch.Tensor): 单目深度图，形状为 (H, W) 或 (N, H, W)
    gt_depth (torch.Tensor): ground truth 深度图，形状为 (H, W) 或 (N, H, W)
    mask (torch.Tensor, optional): 有效区域的掩码，形状为 (H, W) 或 (N, H, W)
    
    返回:
    scale (float): 计算得到的 scale
    shift (float): 计算得到的 shift
    """
    
    flattened_depth_maps = monocular_depth.clone().view(-1).contiguous()
    sorted_depth_maps, _ = torch.sort(flattened_depth_maps)
    percentile_10_index = int(0.2 * len(sorted_depth_maps))
    threshold_10_percent = sorted_depth_maps[percentile_10_index]

    if mask is None:
        mask = (gt_depth > 0) & (monocular_depth > 1e-2) & (monocular_depth > threshold_10_percent)
    
    monocular_depth_flat = monocular_depth[mask]
    gt_depth_flat = gt_depth[mask]
    
    X = torch.stack([monocular_depth_flat, torch.ones_like(monocular_depth_flat)], dim=1)
    y = gt_depth_flat
    
    # 使用最小二乘法计算 [scale, shift]
    A = torch.matmul(X.t(), X) + 1e-6 * torch.eye(2, device=X.device)
    b = torch.matmul(X.t(), y)
    params = torch.linalg.solve(A, b)
    
    scale, shift = params[0].item(), params[1].item()
    
    return scale, shift


class hourglass(nn.Module):
    def __init__(self, in_channels):
        super(hourglass, self).__init__()

        self.conv1 = nn.Sequential(BasicConv(in_channels, in_channels*2, is_3d=True, bn=True, relu=True, kernel_size=3,
                                             padding=1, stride=2, dilation=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, bn=True, relu=True, kernel_size=3,
                                             padding=1, stride=1, dilation=1))
                                    
        self.conv2 = nn.Sequential(BasicConv(in_channels*2, in_channels*4, is_3d=True, bn=True, relu=True, kernel_size=3,
                                             padding=1, stride=2, dilation=1),
                                   BasicConv(in_channels*4, in_channels*4, is_3d=True, bn=True, relu=True, kernel_size=3,
                                             padding=1, stride=1, dilation=1))                             

        self.conv3 = nn.Sequential(BasicConv(in_channels*4, in_channels*6, is_3d=True, bn=True, relu=True, kernel_size=3,
                                             padding=1, stride=2, dilation=1),
                                   BasicConv(in_channels*6, in_channels*6, is_3d=True, bn=True, relu=True, kernel_size=3,
                                             padding=1, stride=1, dilation=1)) 


        self.conv3_up = BasicConv(in_channels*6, in_channels*4, deconv=True, is_3d=True, bn=True,
                                  relu=True, kernel_size=(4, 4, 4), padding=(1, 1, 1), stride=(2, 2, 2))

        self.conv2_up = BasicConv(in_channels*4, in_channels*2, deconv=True, is_3d=True, bn=True,
                                  relu=True, kernel_size=(4, 4, 4), padding=(1, 1, 1), stride=(2, 2, 2))

        self.conv1_up = BasicConv(in_channels*2, 8, deconv=True, is_3d=True, bn=False,
                                  relu=False, kernel_size=(4, 4, 4), padding=(1, 1, 1), stride=(2, 2, 2))

        self.agg_0 = nn.Sequential(BasicConv(in_channels*8, in_channels*4, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*4, in_channels*4, is_3d=True, kernel_size=3, padding=1, stride=1),
                                   BasicConv(in_channels*4, in_channels*4, is_3d=True, kernel_size=3, padding=1, stride=1),)

        self.agg_1 = nn.Sequential(BasicConv(in_channels*4, in_channels*2, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, kernel_size=3, padding=1, stride=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, kernel_size=3, padding=1, stride=1))



        self.feature_att_8 = FeatureAtt(in_channels*2, 64)
        self.feature_att_16 = FeatureAtt(in_channels*4, 192)
        self.feature_att_32 = FeatureAtt(in_channels*6, 160)
        self.feature_att_up_16 = FeatureAtt(in_channels*4, 192)
        self.feature_att_up_8 = FeatureAtt(in_channels*2, 64)

    def forward(self, x, features):
        conv1 = self.conv1(x)
        conv1 = self.feature_att_8(conv1, features[1])

        conv2 = self.conv2(conv1)
        conv2 = self.feature_att_16(conv2, features[2])

        conv3 = self.conv3(conv2)
        conv3 = self.feature_att_32(conv3, features[3])

        conv3_up = self.conv3_up(conv3)
        conv2 = torch.cat((conv3_up, conv2), dim=1)
        conv2 = self.agg_0(conv2)
        conv2 = self.feature_att_up_16(conv2, features[2])

        conv2_up = self.conv2_up(conv2)
        conv1 = torch.cat((conv2_up, conv1), dim=1)
        conv1 = self.agg_1(conv1)
        conv1 = self.feature_att_up_8(conv1, features[1])

        conv = self.conv1_up(conv1)

        return conv

class Feat_transfer_cnet(nn.Module):
    def __init__(self, dim_list, output_dim):
        super(Feat_transfer_cnet, self).__init__()

        self.res_16x = nn.Conv2d(dim_list[0]+192, output_dim, kernel_size=3, padding=1, stride=1)
        self.res_8x = nn.Conv2d(dim_list[0]+96, output_dim, kernel_size=3, padding=1, stride=1)
        self.res_4x = nn.Conv2d(dim_list[0]+48, output_dim, kernel_size=3, padding=1, stride=1)

    def forward(self, features, stem_x_list):
        features_list = []
        feat_16x = self.res_16x(torch.cat((features[2], stem_x_list[0]), 1))
        feat_8x = self.res_8x(torch.cat((features[1], stem_x_list[1]), 1))
        feat_4x = self.res_4x(torch.cat((features[0], stem_x_list[2]), 1))
        features_list.append([feat_4x, feat_4x])
        features_list.append([feat_8x, feat_8x])
        features_list.append([feat_16x, feat_16x])
        return features_list



class Feat_transfer(nn.Module):
    def __init__(self, dim_list):
        super(Feat_transfer, self).__init__()
        self.conv4x = nn.Sequential(
            nn.Conv2d(in_channels=int(48+dim_list[0]), out_channels=48, kernel_size=5, stride=1, padding=2),
            nn.InstanceNorm2d(48), nn.ReLU()
            )
        self.conv8x = nn.Sequential(
            nn.Conv2d(in_channels=int(64+dim_list[0]), out_channels=64, kernel_size=5, stride=1, padding=2),
            nn.InstanceNorm2d(64), nn.ReLU()
            )
        self.conv16x = nn.Sequential(
            nn.Conv2d(in_channels=int(192+dim_list[0]), out_channels=192, kernel_size=5, stride=1, padding=2),
            nn.InstanceNorm2d(192), nn.ReLU()
            )
        self.conv32x = nn.Sequential(
            nn.Conv2d(in_channels=dim_list[0], out_channels=160, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm2d(160), nn.ReLU()
            )
        self.conv_up_32x = nn.ConvTranspose2d(160,
                                192,
                                kernel_size=3,
                                padding=1,
                                output_padding=1,
                                stride=2,
                                bias=False)
        self.conv_up_16x = nn.ConvTranspose2d(192,
                                64,
                                kernel_size=3,
                                padding=1,
                                output_padding=1,
                                stride=2,
                                bias=False)
        self.conv_up_8x = nn.ConvTranspose2d(64,
                                48,
                                kernel_size=3,
                                padding=1,
                                output_padding=1,
                                stride=2,
                                bias=False)
        
        self.res_16x = nn.Conv2d(dim_list[0], 192, kernel_size=1, padding=0, stride=1)
        self.res_8x = nn.Conv2d(dim_list[0], 64, kernel_size=1, padding=0, stride=1)
        self.res_4x = nn.Conv2d(dim_list[0], 48, kernel_size=1, padding=0, stride=1)




    def forward(self, features):
        features_mono_list = []
        feat_32x = self.conv32x(features[3])
        feat_32x_up = self.conv_up_32x(feat_32x)
        feat_16x = self.conv16x(torch.cat((features[2], feat_32x_up), 1)) + self.res_16x(features[2])
        feat_16x_up = self.conv_up_16x(feat_16x)
        feat_8x = self.conv8x(torch.cat((features[1], feat_16x_up), 1)) + self.res_8x(features[1])
        feat_8x_up = self.conv_up_8x(feat_8x)
        feat_4x = self.conv4x(torch.cat((features[0], feat_8x_up), 1)) + self.res_4x(features[0])
        features_mono_list.append(feat_4x)
        features_mono_list.append(feat_8x)
        features_mono_list.append(feat_16x)
        features_mono_list.append(feat_32x)
        return features_mono_list





class UnderwaterStereo(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        
        context_dims = args.hidden_dims

        self.intermediate_layer_idx = {
            'vits': [2, 5, 8, 11],
            'vitb': [2, 5, 8, 11], 
            'vitl': [4, 11, 17, 23], 
            'vitg': [9, 19, 29, 39]
        }
        mono_model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        dim_list_ = mono_model_configs[self.args.encoder]['features']
        dim_list = []
        dim_list.append(dim_list_)
        self.update_block = BasicMultiUpdateBlock(self.args, hidden_dims=args.hidden_dims)

        self.context_zqr_convs = nn.ModuleList([nn.Conv2d(context_dims[i], args.hidden_dims[i]*3, 3, padding=3//2) for i in range(self.args.n_gru_layers)])

        self.feat_transfer = Feat_transfer(dim_list)
        self.feat_transfer_cnet = Feat_transfer_cnet(dim_list, output_dim=args.hidden_dims[0])
        self.semantic_decoder = SemanticDecoder(num_classes=2)
        self.compact_vas_head = None
        self.vas_enabled = False
        self.vas_variant = str(getattr(args, "vas_variant", "VAS")).upper()
        self.vas_checkpoint_metadata = None
        self.vgci_enabled = bool(getattr(args, "vgci_enabled", False))
        self.vgci_strength = float(getattr(args, "vgci_strength", 0.75))
        self.vgci_gamma = float(getattr(args, "vgci_gamma", 0.5))
        if bool(getattr(args, "vas_enabled", False)):
            vas_checkpoint = getattr(args, "vas_checkpoint", None)
            if vas_checkpoint is None:
                raise ValueError(
                    "vas_enabled=True requires args.vas_checkpoint to point to "
                    "a compact VAS variant checkpoint"
                )
            self.load_compact_vas_checkpoint(
                vas_checkpoint,
                variant=self.vas_variant,
            )
        self.vas_msc = None
        if bool(getattr(args, "msc_enabled", False)):
            # Optional by design: legacy UW/BCA checkpoints retain their exact
            # behaviour unless a VAS+MSC training/evaluation entry point opts in.
            from core.uw.msc import VASMSCRefinement

            self.vas_msc = VASMSCRefinement(
                max_disp=float(args.max_disp),
                vas_hidden_channels=int(getattr(args, "msc_vas_hidden_channels", 32)),
                vas_num_blocks=int(getattr(args, "msc_vas_num_blocks", 3)),
                vas_prior_valid=float(getattr(args, "msc_vas_prior_valid", 0.9)),
                msc_hidden_channels=int(getattr(args, "msc_hidden_channels", 32)),
                msc_num_blocks=int(getattr(args, "msc_num_blocks", 3)),
                msc_variant=str(getattr(args, "msc_variant", "legacy")),
                msc_safe_invalid_power=float(
                    getattr(args, "msc_safe_invalid_power", 2.0)
                ),
                msc_safe_max_suppression=float(
                    getattr(args, "msc_safe_max_suppression", 1.0)
                ),
                msc_phi_max_logit_delta=float(
                    getattr(args, "msc_phi_max_logit_delta", 6.0)
                ),
                min_disp=float(getattr(args, "msc_min_disp", 1e-3)),
                cue_max_depth_m=float(getattr(args, "msc_cue_max_depth_m", 50.0)),
                depth_grad_scale_m=float(getattr(args, "msc_depth_grad_scale_m", 0.25)),
                pvis_boundary_scale=float(getattr(args, "msc_pvis_boundary_scale", 0.25)),
                acoustic_residual_scale_m=float(
                    getattr(args, "msc_acoustic_residual_scale_m", 0.25)
                ),
                expand_membership_by=float(getattr(args, "msc_expand_membership_by", 0.0)),
                detach_guidance=bool(getattr(args, "msc_detach_guidance", True)),
            )

        self.stem_2 = nn.Sequential(
            BasicConv_IN(3, 32, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(32), nn.ReLU()
            )
        self.stem_4 = nn.Sequential(
            BasicConv_IN(32, 48, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(48, 48, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(48), nn.ReLU()
            )

        self.stem_8 = nn.Sequential(
            BasicConv_IN(48, 96, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(96, 96, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(96), nn.ReLU()
            )

        self.stem_16 = nn.Sequential(
            BasicConv_IN(96, 192, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(192, 192, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(192), nn.ReLU()
            )

        self.spx = nn.Sequential(nn.ConvTranspose2d(2*32, 9, kernel_size=4, stride=2, padding=1),)
        self.spx_2 = Conv2x_IN(24, 32, True)
        self.spx_4 = nn.Sequential(
            BasicConv_IN(96, 24, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(24, 24, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(24), nn.ReLU()
            )

        self.spx_2_gru = Conv2x(32, 32, True)
        self.spx_gru = nn.Sequential(nn.ConvTranspose2d(2*32, 9, kernel_size=4, stride=2, padding=1),)

        self.conv = BasicConv_IN(96, 96, kernel_size=3, padding=1, stride=1)
        self.desc = nn.Conv2d(96, 96, kernel_size=1, padding=0, stride=1)

        self.corr_stem = BasicConv(8, 8, is_3d=True, kernel_size=3, stride=1, padding=1)
        self.corr_feature_att = FeatureAtt(8, 96)
        self.cost_agg = hourglass(8)
        self.classifier = nn.Conv3d(8, 1, 3, 1, 1, bias=False)

        depth_anything = DepthAnythingV2(**mono_model_configs[args.encoder])
        depth_anything_decoder = DepthAnythingV2_decoder(**mono_model_configs[args.encoder])
        state_dict_dpt = torch.load(
            PROJECT_ROOT / "pretrained" / f"depth_anything_v2_{args.encoder}.pth",
            map_location="cpu",
        )
        depth_anything.load_state_dict(state_dict_dpt, strict=True)
        depth_anything_decoder.load_state_dict(state_dict_dpt, strict=False)
        self.mono_encoder = depth_anything.pretrained
        self.mono_decoder = depth_anything.depth_head
        self.feat_decoder = depth_anything_decoder.depth_head
        self.mono_encoder.requires_grad_(False)
        self.mono_decoder.requires_grad_(False)

        del depth_anything, state_dict_dpt, depth_anything_decoder
        self.REMP = REMP()


        self.update_block_mix_stereo = BasicMultiUpdateBlock_mix2(self.args, hidden_dims=args.hidden_dims)
        self.update_block_mix_mono = BasicMultiUpdateBlock_mix2(self.args, hidden_dims=args.hidden_dims)


        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        self.mean = torch.tensor(mean)
        self.std = torch.tensor(std)

    def infer_mono(self, image1, image2):
        height_ori, width_ori = image1.shape[2:]
        resize_image1 = F.interpolate(image1, scale_factor=14 / 16, mode='bilinear', align_corners=True)
        resize_image2 = F.interpolate(image2, scale_factor=14 / 16, mode='bilinear', align_corners=True)

        patch_h, patch_w = resize_image1.shape[-2] // 14, resize_image1.shape[-1] // 14
        features_left_encoder = self.mono_encoder.get_intermediate_layers(resize_image1, self.intermediate_layer_idx[self.args.encoder], return_class_token=True)
        features_right_encoder = self.mono_encoder.get_intermediate_layers(resize_image2, self.intermediate_layer_idx[self.args.encoder], return_class_token=True)
        depth_mono = self.mono_decoder(features_left_encoder, patch_h, patch_w)
        depth_mono = F.relu(depth_mono)
        depth_mono = F.interpolate(depth_mono, size=(height_ori, width_ori), mode='bilinear', align_corners=False)
        features_left_4x, features_left_8x, features_left_16x, features_left_32x = self.feat_decoder(features_left_encoder, patch_h, patch_w)
        features_right_4x, features_right_8x, features_right_16x, features_right_32x = self.feat_decoder(features_right_encoder, patch_h, patch_w)

        return depth_mono, [features_left_4x, features_left_8x, features_left_16x, features_left_32x], [features_right_4x, features_right_8x, features_right_16x, features_right_32x]

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
            if isinstance(m, nn.SyncBatchNorm):
                m.eval()

    def upsample_disp(self, disp, mask_feat_4, stem_2x):

        # with autocast(enabled=self.args.mixed_precision):
        xspx = self.spx_2_gru(mask_feat_4, stem_2x)
        spx_pred = self.spx_gru(xspx)
        spx_pred = F.softmax(spx_pred, 1)
        up_disp = context_upsample(disp*4., spx_pred).unsqueeze(1)

        return up_disp

    def refine_with_vas_msc(
        self,
        disp_raw,
        semantic_logits,
        K_left,
        baseline_m,
        ultrasonic=None,
        return_debug=False,
    ):
        """Refine a pre-MSC disparity through the attached VAS+MSC module.

        ``disp_raw`` and ``semantic_logits`` must share their spatial frame
        with ``K_left``.  Training uses this method after removing InputPadder
        padding, which preserves the cue distribution used to train VAS-1.
        """
        if self.vas_msc is None:
            raise RuntimeError(
                "VAS+MSC is disabled; construct UnderwaterStereo with args.msc_enabled=True"
            )
        return self.vas_msc(
            disp_raw,
            semantic_logits,
            K_left,
            baseline_m,
            cones=ultrasonic,
            return_debug=return_debug,
        )

    def load_compact_vas_checkpoint(self, checkpoint=None, variant=None, strict=True):
        """Attach the paper-facing three-cue VAS head to this backbone."""
        from core.uw.vas_head import VASHead, load_compact_vas_checkpoint

        if variant is not None:
            self.vas_variant = str(variant).upper()
        if self.compact_vas_head is None:
            self.compact_vas_head = VASHead(
                in_channels=3,
                hidden_channels=int(getattr(self.args, "vas_hidden_channels", 32)),
                num_blocks=int(getattr(self.args, "vas_num_blocks", 3)),
                dropout=float(getattr(self.args, "vas_dropout", 0.0)),
                prior_valid=float(getattr(self.args, "vas_prior_valid", 0.9)),
            )
        metadata = None
        if checkpoint is not None:
            metadata = load_compact_vas_checkpoint(
                self.compact_vas_head,
                checkpoint,
                variant=self.vas_variant,
                strict=bool(strict),
            )
        self.compact_vas_head.eval()
        for parameter in self.compact_vas_head.parameters():
            parameter.requires_grad_(False)
        self.vas_enabled = True
        self.vas_checkpoint_metadata = metadata
        return metadata

    @torch.no_grad()
    def infer_with_vgci(
        self,
        image1,
        image2,
        iters=12,
        flow_init=None,
        ultrasonic_maps=None,
        ultrasonic=None,
        K_left=None,
        baseline_m=None,
        strength=None,
        gamma=None,
        return_debug=False,
        return_raw=True,
    ):
        """Run the production VAS-guided cost-isolation inference path.

        The validity head remains a frozen upstream component. VGCI receives
        its detached validity probability explicitly and only changes the GWC
        volume before the existing aggregation/refinement stack.
        """
        if self.compact_vas_head is None or not self.vas_enabled:
            raise RuntimeError(
                "infer_with_vgci requires a loaded compact VAS checkpoint"
            )
        strength = self.vgci_strength if strength is None else float(strength)
        gamma = self.vgci_gamma if gamma is None else float(gamma)
        vas_output = self.forward(
            image1,
            image2,
            iters=iters,
            flow_init=flow_init,
            test_mode=True,
            ultrasonic_maps=ultrasonic_maps,
            ultrasonic=ultrasonic,
            K_left=K_left,
            baseline_m=baseline_m,
            return_debug=False,
            return_reliability=False,
            apply_vas=True,
            apply_msc=False,
        )
        validity = vas_output["validity_prob"].detach()
        vgci_output = self.forward(
            image1,
            image2,
            iters=iters,
            flow_init=flow_init,
            test_mode=True,
            ultrasonic_maps=ultrasonic_maps,
            ultrasonic=ultrasonic,
            K_left=K_left,
            baseline_m=baseline_m,
            return_debug=return_debug,
            return_reliability=False,
            apply_vas=False,
            apply_msc=False,
            vgci_validity=validity,
            vgci_strength=strength,
            vgci_gamma=gamma,
            return_cost_diagnostics=return_debug,
        )
        output = dict(vgci_output)
        output["validity_logits"] = vas_output["validity_logits"]
        output["validity_prob"] = vas_output["validity_prob"]
        output["validity_boundary"] = vas_output["validity_boundary"]
        output["vas_cues"] = vas_output["vas_cues"]
        output["vas_cue_maps"] = vas_output["vas_cue_maps"]
        output["vas_variant"] = vas_output["vas_variant"]
        output["vas_checkpoint_metadata"] = vas_output["vas_checkpoint_metadata"]
        output["disp_vgci"] = vgci_output["disp_preds"][-1]
        output["vgci_config"] = {"strength": strength, "gamma": gamma}
        if return_raw:
            output["disp_raw"] = vas_output["disp_preds"][-1]
        return output

    @torch.no_grad()
    def _forward_compact_vas(
        self,
        disp_raw,
        semantic_logits,
        stereo_feature_residual_l1,
        K_left,
        baseline_m,
        ultrasonic=None,
    ):
        """Run compact ``[V_sem, A, S]`` VAS without changing disparity."""
        if self.compact_vas_head is None:
            raise RuntimeError(
                "compact VAS is not attached; call load_compact_vas_checkpoint()"
            )
        if K_left is None or baseline_m is None:
            raise ValueError("compact VAS requires K_left and baseline_m")
        from core.uw.vas_features import (
            build_compact_vas_feature_tensor,
            disparity_to_depth,
            pvis_valid_from_logits,
            pvis_boundary_score,
        )

        batch_size = int(disp_raw.shape[0])
        if ultrasonic is None:
            ultrasonic = [[] for _ in range(batch_size)]
        pvis_valid = pvis_valid_from_logits(semantic_logits).float()
        depth = disparity_to_depth(
            disp_raw.float(),
            K_left,
            baseline_m,
            min_disp=float(getattr(self.args, "vas_min_disp", 1e-3)),
            max_depth_m=float(getattr(self.args, "vas_max_depth_m", 50.0)),
        ).float()
        residual = torch.nan_to_num(
            stereo_feature_residual_l1.float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        features, maps = build_compact_vas_feature_tensor(
            P_vis_valid=pvis_valid,
            D=depth,
            K_left=K_left,
            cones=ultrasonic,
            stereo_feature_residual_l1=residual,
            cone_proj_depth=depth,
            acoustic_residual_scale_m=float(
                getattr(self.args, "vas_acoustic_residual_scale_m", 0.25)
            ),
            stereo_residual_quantile=float(
                getattr(self.args, "vas_stereo_residual_quantile", 0.95)
            ),
            max_depth_m=float(getattr(self.args, "vas_max_depth_m", 50.0)),
            expand_membership_by=float(
                getattr(self.args, "vas_expand_membership_by", 0.0)
            ),
            variant=self.vas_variant,
            return_maps=True,
        )
        logits, validity = self.compact_vas_head(features.float(), return_prob=True)
        boundary = pvis_boundary_score(validity.float(), scale=0.25)
        return {
            "validity_logits": logits,
            "validity_prob": validity,
            "validity_boundary": boundary,
            "vas_cues": features,
            "vas_cue_maps": maps,
            "pvis_valid": pvis_valid,
            "depth_for_vas": depth,
            "vas_variant": self.vas_variant,
            "vas_checkpoint_metadata": self.vas_checkpoint_metadata,
        }


    def forward(
        self,
        image1,
        image2,
        iters=12,
        flow_init=None,
        test_mode=False,
        ultrasonic_maps=None,
        ultrasonic=None,            # List[List[dict]] of length B with cone parameters
        K_left=None,                # [B,3,3] rectified left intrinsics
        baseline_m=None,            # [B] float tensor of metric stereo baselines
        return_debug=False,
        return_reliability=False,
        apply_vas=None,
        apply_msc=None,
        diagnostic_iters=None,
        cost_control=None,
        cost_validity_gt=None,
        cost_validity_external=None,
        vgci_validity=None,
        vgci_strength=None,
        vgci_gamma=None,
        return_cost_diagnostics=False,
        cost_stop_after_init=False,
    ):
        """ Estimate disparity between pair of frames.

        When ``ultrasonic`` is provided together with ``K_left``/``baseline_m``
        and ``self.args.uw_mode`` is set, the per-frame mono scale--shift
        anchor is solved with the hybrid acoustic + percentile-stereo fit of
        Eq.~(5). Otherwise the inherited self-referential
        ``compute_scale_shift`` path is used. Compact VAS is optional and is
        enabled by ``apply_vas`` or ``args.vas_enabled``. It predicts a
        continuous validity field from the final raw disparity and never
        changes ``disp_preds``. Production VGCI inference is exposed by
        ``infer_with_vgci``; the legacy output-space refiner remains separately
        controlled by ``apply_msc`` for checkpoint compatibility only.
        ``diagnostic_iters`` optionally captures dedicated full-resolution
        stereo predictions without changing the normal ``disp_preds`` contract.
        ``return_reliability`` exposes compact diagnostic confidence maps only;
        it does not alter disparity inference or retain the full correlation
        volume in the returned output. ``vgci_validity`` activates the
        production pre-aggregation operator. ``cost_control`` is a separate,
        default-disabled counterfactual diagnostic that may perturb or isolate
        water-side GWC evidence before 3-D aggregation. It never defines the
        final invalid-pixel policy or constrains water disparity.
        """

        image1 = (2 * (image1 / 255.0) - 1.0).contiguous()
        image2 = (2 * (image2 / 255.0) - 1.0).contiguous()
        with torch.autocast(device_type='cuda', dtype=torch.float32): 
            depth_mono, features_mono_left,  features_mono_right = self.infer_mono(image1, image2)

        scale_factor = 0.25
        size = (int(depth_mono.shape[-2] * scale_factor), int(depth_mono.shape[-1] * scale_factor))

        disp_mono_4x = F.interpolate(depth_mono, size=size, mode='bilinear', align_corners=False)

        features_left = self.feat_transfer(features_mono_left)
        features_right = self.feat_transfer(features_mono_right)

        # 提取语义 4x 的 Logits
        semantic_logits_4x = self.semantic_decoder(features_left)

        stem_2x = self.stem_2(image1)
        stem_4x = self.stem_4(stem_2x)
        stem_8x = self.stem_8(stem_4x)
        stem_16x = self.stem_16(stem_8x)
        stem_2y = self.stem_2(image2)
        stem_4y = self.stem_4(stem_2y)

        stem_x_list = [stem_16x, stem_8x, stem_4x]
        features_left[0] = torch.cat((features_left[0], stem_4x), 1)
        features_right[0] = torch.cat((features_right[0], stem_4y), 1)

        match_left = self.desc(self.conv(features_left[0]))
        match_right = self.desc(self.conv(features_right[0]))
        gwc_volume = build_gwc_volume(match_left, match_right, self.args.max_disp//4, 8)
        cost_diagnostics = None
        if cost_control is not None and vgci_validity is not None:
            raise ValueError("cost_control and vgci_validity are mutually exclusive")
        if vgci_validity is not None:
            from core.uw.cost_barrier import apply_vgci

            vgci_strength = (
                self.vgci_strength if vgci_strength is None else float(vgci_strength)
            )
            vgci_gamma = self.vgci_gamma if vgci_gamma is None else float(vgci_gamma)
            gwc_volume, vgci_info = apply_vgci(
                gwc_volume,
                vgci_validity,
                strength=vgci_strength,
                gamma=vgci_gamma,
            )
            cost_diagnostics = {
                "guide": "vgci",
                "perturbation": "none",
                "eligible_water_cells": 0.0,
                "perturbed_cells": 0.0,
                "perturbed_fraction": 0.0,
                "validity_lowres": vgci_info["validity"].detach(),
                "replacement_weight_lowres": vgci_info["replacement_weight"].detach(),
                "replacement_mean": float(vgci_info["replacement_weight"].mean().item()),
                "strength": float(vgci_strength),
                "gamma": float(vgci_gamma),
            }
        elif cost_control is not None:
            from core.uw.cost_barrier import apply_cost_control

            gwc_volume, cost_info = apply_cost_control(
                gwc_volume,
                semantic_logits_4x,
                control=cost_control,
                oracle_validity=cost_validity_gt,
                external_validity=cost_validity_external,
            )
            cost_diagnostics = {
                "guide": cost_info["guide"],
                "perturbation": cost_info["perturbation"],
                "eligible_water_cells": cost_info["eligible_water_cells"],
                "perturbed_cells": cost_info["perturbed_cells"],
                "perturbed_fraction": cost_info["perturbed_fraction"],
                "pvis_validity_lowres": cost_info["pvis_validity"].detach(),
            }
            if cost_info.get("oracle_validity") is not None:
                cost_diagnostics["oracle_validity_lowres"] = (
                    cost_info["oracle_validity"].detach()
                )
            if cost_info.get("external_validity") is not None:
                cost_diagnostics["external_validity_lowres"] = (
                    cost_info["external_validity"].detach()
                )
            if cost_info.get("replacement_weight") is not None:
                replacement = cost_info["replacement_weight"].detach()
                cost_diagnostics["replacement_weight_lowres"] = replacement
                cost_diagnostics["replacement_mean"] = float(replacement.float().mean())
        gwc_volume = self.corr_stem(gwc_volume)
        gwc_volume = self.corr_feature_att(gwc_volume, features_left[0])
        geo_encoding_volume = self.cost_agg(gwc_volume, features_left)

        # Init disp from geometry encoding volume
        prob = F.softmax(self.classifier(geo_encoding_volume).squeeze(1), dim=1)
        init_disp = disparity_regression(prob, self.args.max_disp//4)
        if cost_diagnostics is not None:
            cost_diagnostics["init_disp_lowres"] = init_disp.detach()
        elif return_cost_diagnostics:
            from core.uw.cost_barrier import pvis_validity

            cost_diagnostics = {
                "guide": "none",
                "perturbation": "none",
                "eligible_water_cells": 0.0,
                "perturbed_cells": 0.0,
                "perturbed_fraction": 0.0,
                "pvis_validity_lowres": pvis_validity(semantic_logits_4x).detach(),
                "init_disp_lowres": init_disp.detach(),
            }
        if cost_stop_after_init:
            if not return_cost_diagnostics:
                raise ValueError(
                    "cost_stop_after_init requires return_cost_diagnostics=True"
                )
            return {
                "cost_diagnostics": cost_diagnostics,
                "semantic_logits_lowres": semantic_logits_4x,
            }
        vas_requested = bool(self.vas_enabled if apply_vas is None else apply_vas)
        if vas_requested and self.compact_vas_head is None:
            raise RuntimeError(
                "apply_vas=True but no compact VAS checkpoint is attached"
            )
        debug_outputs = None
        reliability_outputs = None
        if return_debug or return_reliability or vas_requested:
            eps = 1e-8
            disp_bins = prob.shape[1]
            h_cost = -(prob * torch.log(prob.clamp_min(eps))).sum(dim=1, keepdim=True)
            h_cost = h_cost / max(math.log(float(disp_bins)), eps)
            top2_prob, top2_idx = torch.topk(prob, k=2, dim=1)
            e_bi = (
                top2_prob[:, 1:2]
                / (top2_prob[:, 0:1] + eps)
                * (top2_idx[:, 0:1].float() - top2_idx[:, 1:2].float()).abs()
                / max(float(disp_bins), 1.0)
                * h_cost
            )
            if return_reliability or vas_requested:
                reliability_outputs = {
                    "cost_entropy": h_cost.detach(),
                    "cost_peak": top2_prob[:, 0:1].detach(),
                    "cost_bimodality": e_bi.detach(),
                }
            if return_debug:
                debug_outputs = {
                    "prob": prob.detach(),
                    "H_cost": h_cost.detach(),
                    "E_bi": e_bi.detach(),
                    "init_disp_lowres": init_disp.detach(),
                    "depth_mono": depth_mono.detach(),
                }
                if ultrasonic_maps is not None:
                    debug_outputs["ultrasonic_maps"] = (
                        ultrasonic_maps.detach()
                        if torch.is_tensor(ultrasonic_maps)
                        else ultrasonic_maps
                    )
        
        del prob, gwc_volume

        if not test_mode:
            xspx = self.spx_4(features_left[0])
            xspx = self.spx_2(xspx, stem_2x)
            spx_pred = self.spx(xspx)
            spx_pred = F.softmax(spx_pred, 1)

        # cnet_list = self.cnet(image1, num_layers=self.args.n_gru_layers)
        cnet_list = self.feat_transfer_cnet(features_mono_left, stem_x_list)
        net_list = [torch.tanh(x[0]) for x in cnet_list]
        inp_list = [torch.relu(x[1]) for x in cnet_list]
        inp_list = [torch.relu(x) for x in inp_list]
        inp_list = [list(conv(i).split(split_size=conv.out_channels//3, dim=1)) for i,conv in zip(inp_list, self.context_zqr_convs)]
        net_list_mono = [x.clone() for x in net_list]

        geo_block = Combined_Geo_Encoding_Volume
        geo_fn = geo_block(match_left.float(), match_right.float(), geo_encoding_volume.float(), radius=self.args.corr_radius, num_levels=self.args.corr_levels)
        b, c, h, w = match_left.shape
        coords = torch.arange(w).float().to(match_left.device).reshape(1,1,w,1).repeat(b, h, 1, 1).contiguous()
        disp = init_disp
        disp_preds = []
        final_flaw_stereo = None
        diagnostic_iter_set = None
        diagnostic_disp_preds = None
        if diagnostic_iters is not None:
            if isinstance(diagnostic_iters, int):
                diagnostic_iters = [diagnostic_iters]
            requested = [int(value) for value in diagnostic_iters]
            invalid = [value for value in requested if value < 1 or value > int(iters)]
            if invalid:
                raise ValueError(
                    f"diagnostic_iters must lie in [1, {int(iters)}]; got {invalid}"
                )
            diagnostic_iter_set = set(requested)
            diagnostic_disp_preds = {}
        # Resolve uw-mode acoustic anchoring flags once.
        uw_mode = bool(getattr(self.args, "uw_mode", False))
        use_acoustic_anchor = (
            uw_mode and ultrasonic is not None
            and K_left is not None and baseline_m is not None
        )
        debug_uw_alpha = None
        debug_uw_beta = None
        debug_uw_status = None

        for itr in range(iters):
            disp = disp.detach()
            if itr >= int(1):
                disp_mono_4x = disp_mono_4x.detach()
            geo_feat = geo_fn(disp, coords)
            if itr > int(iters-8):
                if itr == int(iters-7):
                    bs, _, _, _ = disp.shape
                    if use_acoustic_anchor:
                        from core.uw.beam_cone import hybrid_acoustic_scale_fit  # local import to avoid circular deps
                        # ------------------------------------------------------------
                        # Unit convention at this point of the forward:
                        #
                        # * `disp` is the current stereo disparity at 1/4 resolution
                        #   in 1/4-resolution pixel units. Converting to metric depth
                        #   uses fx_4x = fx_full / 4 and the rectified baseline.
                        # * `disp_mono_4x` is DAV2's raw output, bilinearly
                        #   downsampled by F.interpolate(depth_mono, scale=0.25).
                        #   The values are unchanged by interpolation, so it shares
                        #   the same scale as `depth_mono` at full resolution. DAV2
                        #   returns a *scale-free disparity-like* field whose
                        #   relation to metric depth is `D = fx_full * b / mono`
                        #   (this was verified offline on 565 OceanSim frames).
                        #
                        # That asymmetry means stereo uses fx_4x and mono uses
                        # fx_full when converting to metric depth here. After the
                        # affine fit in depth space, we convert the calibrated mono
                        # depth back to 1/4-resolution disparity via fx_4x, matching
                        # the contract that the downstream warping/cost code
                        # expects.
                        # ------------------------------------------------------------
                        K_left_t = K_left.to(disp.device).to(disp.dtype)
                        baseline_t = baseline_m.to(disp.device).to(disp.dtype)
                        K_4x = K_left_t.clone()
                        K_4x[:, 0, 0] = K_left_t[:, 0, 0] * 0.25
                        K_4x[:, 1, 1] = K_left_t[:, 1, 1] * 0.25
                        K_4x[:, 0, 2] = K_left_t[:, 0, 2] * 0.25
                        K_4x[:, 1, 2] = K_left_t[:, 1, 2] * 0.25
                        fx_full_val = K_left_t[:, 0, 0].view(bs, 1, 1, 1)
                        fx_4x_val = fx_full_val * 0.25
                        b_per = baseline_t.view(bs, 1, 1, 1)
                        eps = 1e-3
                        with torch.autocast(device_type=disp.device.type, dtype=torch.float32):
                            disp_mono_safe = disp_mono_4x.float().clamp_min(eps)
                            disp_stereo_safe = disp.float().clamp_min(eps)
                            # mono uses fx_full (scale-free DAV2 output)
                            depth_mono_4x = (fx_full_val * b_per) / disp_mono_safe
                            # stereo uses fx_4x (1/4-res pixel disparity)
                            depth_stereo_4x = (fx_4x_val * b_per) / disp_stereo_safe
                            alpha, beta, fit_info = hybrid_acoustic_scale_fit(
                                D_mono=depth_mono_4x,
                                D_stereo=depth_stereo_4x,
                                K_left=K_4x,
                                cones=ultrasonic,
                                cone_proj_depth=depth_stereo_4x,
                                W_a=float(getattr(self.args, "W_a", 0.95)),
                                tau=float(getattr(self.args, "uw_tau", 4.0)),
                                huber_delta=float(getattr(self.args, "uw_huber_delta", 0.1)),
                                irls_iters=int(getattr(self.args, "uw_irls_iters", 2)),
                            )
                            depth_mono_calib = (alpha.view(bs, 1, 1, 1) * depth_mono_4x
                                                + beta.view(bs, 1, 1, 1))
                            depth_mono_calib = depth_mono_calib.clamp_min(eps)
                            # Convert calibrated mono depth (metres) back to
                            # 1/4-resolution disparity in pixel units, matching the
                            # unit `disp` already lives in. Use fx_4x here.
                            disp_mono_4x_new = ((fx_4x_val * b_per) / depth_mono_calib
                                                ).to(disp_mono_4x.dtype)
                        disp_mono_4x = disp_mono_4x_new
                        debug_uw_alpha = alpha.detach()
                        debug_uw_beta = beta.detach()
                        debug_uw_status = list(fit_info.get("fit_status", []))
                    else:
                        for i in range(bs):
                            with torch.autocast(device_type='cuda', dtype=torch.float32):
                                scale, shift = compute_scale_shift(disp_mono_4x[i].clone().squeeze(1).to(torch.float32), disp[i].clone().squeeze(1).to(torch.float32))
                            disp_mono_4x[i] = scale * disp_mono_4x[i] + shift

                warped_right_mono = disp_warp(features_right[0], disp_mono_4x.clone().to(features_right[0].dtype))[0]
                flaw_mono = warped_right_mono - features_left[0]

                warped_right_stereo = disp_warp(features_right[0], disp.clone().to(features_right[0].dtype))[0]
                flaw_stereo = warped_right_stereo - features_left[0]
                geo_feat_mono = geo_fn(disp_mono_4x, coords)

            if itr <= int(iters-8):
                net_list, mask_feat_4, delta_disp = self.update_block(net_list, inp_list, geo_feat, disp, iter16=self.args.n_gru_layers==3, iter08=self.args.n_gru_layers>=2)
            else:
                net_list, mask_feat_4, delta_disp = self.update_block_mix_stereo(net_list, inp_list, flaw_stereo, disp, geo_feat, flaw_mono, disp_mono_4x, geo_feat_mono, iter16=self.args.n_gru_layers==3, iter08=self.args.n_gru_layers>=2)
                net_list_mono, mask_feat_4_mono, delta_disp_mono = self.update_block_mix_mono(net_list_mono, inp_list, flaw_mono, disp_mono_4x, geo_feat_mono, flaw_stereo, disp, geo_feat, iter16=self.args.n_gru_layers==3, iter08=self.args.n_gru_layers>=2)
                disp_mono_4x = disp_mono_4x + delta_disp_mono
                disp_mono_4x_up = self.upsample_disp(disp_mono_4x, mask_feat_4_mono, stem_2x)
                disp_preds.append(disp_mono_4x_up)

            disp = disp + delta_disp
            if (return_reliability or vas_requested) and itr == iters - 1:
                final_warped_right = disp_warp(
                    features_right[0], disp.to(features_right[0].dtype)
                )[0]
                final_flaw_stereo = (final_warped_right - features_left[0]).detach()
                del final_warped_right
            capture_diagnostic = (
                diagnostic_iter_set is not None and (itr + 1) in diagnostic_iter_set
            )
            if test_mode and itr < iters-1 and not capture_diagnostic:
                continue

            disp_up = self.upsample_disp(disp, mask_feat_4, stem_2x)

            if capture_diagnostic:
                diagnostic_disp_preds[f"iter_{itr + 1:02d}_pre_remp"] = disp_up.detach()

            if itr == iters - 1:
                disp_pre_remp = disp_up
                refine_value = self.REMP(disp_mono_4x_up, disp_up, image1, image2)
                disp_up = disp_up + refine_value
                if reliability_outputs is not None:
                    target_size = image1.shape[-2:]
                    for key in ("cost_entropy", "cost_peak", "cost_bimodality"):
                        reliability_outputs[key] = F.interpolate(
                            reliability_outputs[key],
                            size=target_size,
                            mode="bilinear",
                            align_corners=False,
                        )
                    if final_flaw_stereo is not None:
                        flaw_l1 = final_flaw_stereo.float().abs().mean(dim=1, keepdim=True)
                        flaw_l2 = final_flaw_stereo.float().square().mean(dim=1, keepdim=True).sqrt()
                        reliability_outputs["feature_residual_l1"] = F.interpolate(
                            flaw_l1, size=target_size, mode="bilinear", align_corners=False
                        )
                        reliability_outputs["feature_residual_l2"] = F.interpolate(
                            flaw_l2, size=target_size, mode="bilinear", align_corners=False
                        )
                    gru_hidden = net_list[0].float()
                    reliability_outputs["gru_abs_mean"] = F.interpolate(
                        gru_hidden.abs().mean(dim=1, keepdim=True),
                        size=target_size,
                        mode="bilinear",
                        align_corners=False,
                    )
                    reliability_outputs["gru_channel_std"] = F.interpolate(
                        gru_hidden.std(dim=1, keepdim=True, unbiased=False),
                        size=target_size,
                        mode="bilinear",
                        align_corners=False,
                    )
                    reliability_outputs["mono_stereo_gap"] = (
                        disp_mono_4x_up.detach().float() - disp_pre_remp.detach().float()
                    ).abs()
                    reliability_outputs["remp_abs"] = refine_value.detach().float().abs()
                if diagnostic_disp_preds is not None:
                    diagnostic_disp_preds["final_post_remp"] = disp_up.detach()
            if not (test_mode and itr < iters - 1):
                disp_preds.append(disp_up)

        # 把预测的上采样4倍到原图分辨率
        semantic_logits_up = F.interpolate(semantic_logits_4x, size=(image1.shape[-2], image1.shape[-1]), mode='bilinear', align_corners=True)
        vas_outputs = None
        if vas_requested:
            vas_outputs = self._forward_compact_vas(
                disp_up,
                semantic_logits_up,
                reliability_outputs["feature_residual_l1"],
                K_left,
                baseline_m,
                ultrasonic=ultrasonic,
            )
        if apply_msc is None:
            apply_msc = bool(getattr(self.args, "msc_apply_in_forward", False))
        msc_outputs = None
        disp_raw_up = disp_up
        if apply_msc:
            msc_outputs = self.refine_with_vas_msc(
                disp_raw_up,
                semantic_logits_up,
                K_left,
                baseline_m,
                ultrasonic=ultrasonic,
                return_debug=return_debug,
            )
            disp_up = msc_outputs["disp_msc"]
            if not test_mode:
                disp_preds.append(disp_up)

        if test_mode:
            if return_debug:
                debug_outputs["final_disp"] = disp_up.detach()
                debug_outputs["disp_mono_4x"] = disp_mono_4x.detach()
                debug_outputs["gru_hidden"] = [net.detach() for net in net_list]
                debug_outputs["uw_alpha"] = debug_uw_alpha
                debug_outputs["uw_beta"] = debug_uw_beta
                debug_outputs["uw_fit_status"] = debug_uw_status
                output = {"disp_preds": [disp_up], "semantic_logits": semantic_logits_up,
                        "debug_outputs": debug_outputs,
                        "uw_alpha": debug_uw_alpha, "uw_beta": debug_uw_beta,
                        "uw_fit_status": debug_uw_status}
                if msc_outputs is not None:
                    output.update(msc_outputs)
                if vas_outputs is not None:
                    output.update(vas_outputs)
                if diagnostic_disp_preds is not None:
                    output["iter_disp_preds"] = diagnostic_disp_preds
                if reliability_outputs is not None:
                    output["reliability_outputs"] = reliability_outputs
                if return_cost_diagnostics and cost_diagnostics is not None:
                    output["cost_diagnostics"] = cost_diagnostics
                return output
            output = {"disp_preds": [disp_up], "semantic_logits": semantic_logits_up,
                    "uw_alpha": debug_uw_alpha, "uw_beta": debug_uw_beta,
                    "uw_fit_status": debug_uw_status}
            if msc_outputs is not None:
                output.update(msc_outputs)
            if vas_outputs is not None:
                output.update(vas_outputs)
            if diagnostic_disp_preds is not None:
                output["iter_disp_preds"] = diagnostic_disp_preds
            if reliability_outputs is not None:
                output["reliability_outputs"] = reliability_outputs
            if return_cost_diagnostics and cost_diagnostics is not None:
                output["cost_diagnostics"] = cost_diagnostics
            return output

        init_disp = context_upsample(init_disp*4., spx_pred.float()).unsqueeze(1)
        if return_debug:
            debug_outputs["init_disp"] = init_disp.detach()
            debug_outputs["final_disp"] = disp_preds[-1].detach() if disp_preds else None
            debug_outputs["disp_mono_4x"] = disp_mono_4x.detach()
            debug_outputs["gru_hidden"] = [net.detach() for net in net_list]
            debug_outputs["uw_alpha"] = debug_uw_alpha
            debug_outputs["uw_beta"] = debug_uw_beta
            debug_outputs["uw_fit_status"] = debug_uw_status
            output = {"init_disp": init_disp, "disp_preds": disp_preds,
                    "depth_mono": depth_mono, "semantic_logits": semantic_logits_up,
                    "debug_outputs": debug_outputs,
                    "uw_alpha": debug_uw_alpha, "uw_beta": debug_uw_beta,
                    "uw_fit_status": debug_uw_status}
            if msc_outputs is not None:
                output.update(msc_outputs)
            if vas_outputs is not None:
                output.update(vas_outputs)
            if diagnostic_disp_preds is not None:
                output["iter_disp_preds"] = diagnostic_disp_preds
            if return_cost_diagnostics and cost_diagnostics is not None:
                output["cost_diagnostics"] = cost_diagnostics
            return output

        output = {"init_disp": init_disp, "disp_preds": disp_preds,
                "depth_mono": depth_mono, "semantic_logits": semantic_logits_up,
                "uw_alpha": debug_uw_alpha, "uw_beta": debug_uw_beta,
                "uw_fit_status": debug_uw_status}
        if msc_outputs is not None:
            output.update(msc_outputs)
        if vas_outputs is not None:
            output.update(vas_outputs)
        if diagnostic_disp_preds is not None:
            output["iter_disp_preds"] = diagnostic_disp_preds
        if return_cost_diagnostics and cost_diagnostics is not None:
            output["cost_diagnostics"] = cost_diagnostics
        return output
