import os
import argparse
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='synapse')
parser.add_argument('--exp', type=str, default='fully/fold1')
parser.add_argument('--split', type=str, default='test')
parser.add_argument('--speed', type=int, default=0)
parser.add_argument('-g', '--gpu', type=str,  default='3')
parser.add_argument('--cps', type=str, default="A")
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import torch

from models.DTE import VNet_Decouple
import math
def test_single_case_d(net, image, stride_xy, stride_z, patch_size, num_classes=1):


    device = image.device
    _, _, w, h, d = image.shape

    # if the size of image is less than patch_size, then padding it
    add_pad = False
    if w < patch_size[0]:
        w_pad = patch_size[0]-w
        add_pad = True
    else:
        w_pad = 0
    if h < patch_size[1]:
        h_pad = patch_size[1]-h
        add_pad = True
    else:
        h_pad = 0
    if d < patch_size[2]:
        d_pad = patch_size[2]-d
        add_pad = True
    else:
        d_pad = 0
    wl_pad, wr_pad = w_pad//2, w_pad-w_pad//2
    hl_pad, hr_pad = h_pad//2, h_pad-h_pad//2
    dl_pad, dr_pad = d_pad//2, d_pad-d_pad//2

    if add_pad:
        image = F.pad(
            image,
            pad=(dl_pad, dr_pad, hl_pad, hr_pad, wl_pad, wr_pad),
            mode="constant",
            value=0
        )

    _, _, ww, hh, dd = image.shape

    sx = math.ceil((ww - patch_size[0]) / stride_z) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_xy) + 1
    sz = math.ceil((dd - patch_size[2]) / stride_xy) + 1
    # print("{}, {}, {}".format(sx, sy, sz))
    score_map = torch.zeros(
        (num_classes, ww, hh, dd),
        dtype=torch.float32,
        device=device
    )

    cnt = torch.zeros(
        (ww, hh, dd),
        dtype=torch.float32,
        device=device
    )

    net.eval()

    with torch.no_grad():
        for x in range(sx):
            xs = min(stride_xy * x, ww - patch_size[0])

            for y in range(sy):
                ys = min(stride_xy * y, hh - patch_size[1])

                for z in range(sz):
                    zs = min(stride_z * z, dd - patch_size[2])

                    # =========================
                    # 修改位置 5：直接从 5D Tensor 中切 patch
                    # 原来 test_patch 是 3D numpy，再 expand 成 5D
                    # 现在直接保持为 (1, 1, patch_W, patch_H, patch_D)
                    # =========================
                    test_patch = image[
                        :,
                        :,
                        xs:xs + patch_size[0],
                        ys:ys + patch_size[1],
                        zs:zs + patch_size[2]
                    ]

                    y1,_ = net(test_patch, pred_type="unlabeled")


                    # 如果你的模型输出是 tuple/list，这里取第一个
                    if isinstance(y1, (tuple, list)):
                        y1 = y1[0]

                    # =========================
                    # 修改位置 6：根据输出通道选择 softmax 或 sigmoid
                    # 多类分割：softmax
                    # 单通道二分类：sigmoid
                    # =========================
                    if y1.shape[1] == 1:
                        y_pred = torch.sigmoid(y1)
                    else:
                        y_pred = torch.softmax(y1, dim=1)

                    # y_pred: (1, C, patch_W, patch_H, patch_D)
                    y_pred = y_pred[0]

                    score_map[
                        :,
                        xs:xs + patch_size[0],
                        ys:ys + patch_size[1],
                        zs:zs + patch_size[2]
                    ] += y_pred

                    cnt[
                        xs:xs + patch_size[0],
                        ys:ys + patch_size[1],
                        zs:zs + patch_size[2]
                    ] += 1
    score_map = score_map / cnt.unsqueeze(0).clamp_min(1e-6)

    if add_pad:
        score_map = score_map[
                    :,
                    wl_pad:wl_pad + w,
                    hl_pad:hl_pad + h,
                    dl_pad:dl_pad + d
                    ]
    score_map = score_map.unsqueeze(0)
    return score_map
def test_single_case(net, image, stride_xy, stride_z, patch_size, num_classes=1):


    device = image.device
    _, _, w, h, d = image.shape

    # if the size of image is less than patch_size, then padding it
    add_pad = False
    if w < patch_size[0]:
        w_pad = patch_size[0]-w
        add_pad = True
    else:
        w_pad = 0
    if h < patch_size[1]:
        h_pad = patch_size[1]-h
        add_pad = True
    else:
        h_pad = 0
    if d < patch_size[2]:
        d_pad = patch_size[2]-d
        add_pad = True
    else:
        d_pad = 0
    wl_pad, wr_pad = w_pad//2, w_pad-w_pad//2
    hl_pad, hr_pad = h_pad//2, h_pad-h_pad//2
    dl_pad, dr_pad = d_pad//2, d_pad-d_pad//2

    if add_pad:
        image = F.pad(
            image,
            pad=(dl_pad, dr_pad, hl_pad, hr_pad, wl_pad, wr_pad),
            mode="constant",
            value=0
        )

    _, _, zz, yy, xx = image.shape

    patch_z, patch_y, patch_x = patch_size

    # 计算每个方向需要滑窗几次
    sz = math.ceil((zz - patch_z) / stride_z) + 1
    sy = math.ceil((yy - patch_y) / stride_xy) + 1
    sx = math.ceil((xx - patch_x) / stride_xy) + 1
    # print("{}, {}, {}".format(sx, sy, sz))
    score_map = torch.zeros(
        (num_classes, zz, yy, xx),
        dtype=torch.float32,
        device=device
    )

    cnt = torch.zeros(
        (zz, yy, xx),
        dtype=torch.float32,
        device=device
    )

    net.eval()

    with torch.no_grad():
        for z in range(sz):
            zs = min(stride_z * z, zz - patch_z)

            for y in range(sy):
                ys = min(stride_xy * y, yy - patch_y)

                for x in range(sx):
                    xs = min(stride_xy * x, xx - patch_x)

                    # image: [B, C, Z, Y, X]
                    test_patch = image[
                                 :,
                                 :,
                                 zs:zs + patch_z,
                                 ys:ys + patch_y,
                                 xs:xs + patch_x
                                 ]

                    y1 = net(test_patch, pred_type="unlabeled")

                    if isinstance(y1, (tuple, list)):
                        y1 = y1[0]

                    if y1.shape[1] == 1:
                        y_pred = torch.sigmoid(y1)
                    else:
                        y_pred = torch.softmax(y1, dim=1)

                    # y_pred: [1, C, patch_z, patch_y, patch_x]
                    y_pred = y_pred[0]

                    score_map[
                    :,
                    zs:zs + patch_z,
                    ys:ys + patch_y,
                    xs:xs + patch_x
                    ] += y_pred

                    cnt[
                    zs:zs + patch_z,
                    ys:ys + patch_y,
                    xs:xs + patch_x
                    ] += 1
    score_map = score_map / cnt.unsqueeze(0).clamp_min(1e-6)

    if add_pad:
        score_map = score_map[
                    :,
                    wl_pad:wl_pad + w,
                    hl_pad:hl_pad + h,
                    dl_pad:dl_pad + d
                    ]
    score_map = score_map.unsqueeze(0)
    return score_map


from utils import test_all_case, read_list, maybe_mkdir, test_all_case_AB
from utils.config import Config
config = Config(args.task)



import numpy as np
from medpy import metric


def safe_dc(pred_mask, gt_mask):
    pred_mask = pred_mask.astype(bool)
    gt_mask = gt_mask.astype(bool)

    if pred_mask.sum() == 0 and gt_mask.sum() == 0:
        return 1

    return metric.binary.dc(pred_mask, gt_mask)


def safe_asd(pred_mask, gt_mask):
    pred_mask = pred_mask.astype(bool)
    gt_mask = gt_mask.astype(bool)

    if pred_mask.sum() == 0 and gt_mask.sum() == 0:
        return 0

    if pred_mask.sum() == 0 or gt_mask.sum() == 0:
        return 128

    return metric.binary.asd(pred_mask, gt_mask)