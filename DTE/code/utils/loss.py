import torch
import numpy as np
from torch import nn
import torch.nn.functional as F


softmax_helper = lambda x: F.softmax(x, 1)


def sum_tensor(inp, axes, keepdim=False):
    axes = np.unique(axes).astype(int)
    if keepdim:
        for ax in axes:
            inp = inp.sum(int(ax), keepdim=True)
    else:
        for ax in sorted(axes, reverse=True):
            inp = inp.sum(int(ax))
    return inp


def get_tp_fp_fn_tn(net_output, gt, axes=None, mask=None, square=False):
    """
    net_output must be (b, c, x, y(, z)))
    gt must be a label map (shape (b, 1, x, y(, z)) OR shape (b, x, y(, z))) or one hot encoding (b, c, x, y(, z))
    if mask is provided it must have shape (b, 1, x, y(, z)))
    :param net_output:
    :param gt:
    :param axes: can be (, ) = no summation
    :param mask: mask must be 1 for valid pixels and 0 for invalid pixels
    :param square: if True then fp, tp and fn will be squared before summation
    :return:
    """
    if axes is None:
        axes = tuple(range(2, len(net_output.size())))

    shp_x = net_output.shape
    shp_y = gt.shape

    with torch.no_grad():
        if len(shp_x) != len(shp_y):
            gt = gt.view((shp_y[0], 1, *shp_y[1:]))

        if all([i == j for i, j in zip(net_output.shape, gt.shape)]):
            # if this is the case then gt is probably already a one hot encoding
            y_onehot = gt
        else:
            gt = gt.long()
            y_onehot = torch.zeros(shp_x)
            if net_output.device.type == "cuda":
                y_onehot = y_onehot.cuda(net_output.device.index)
            y_onehot.scatter_(1, gt, 1)
    # print(y_onehot.size())

    tp = net_output * y_onehot
    fp = net_output * (1 - y_onehot)
    fn = (1 - net_output) * y_onehot
    tn = (1 - net_output) * (1 - y_onehot)

    if mask is not None:
        tp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tp, dim=1)), dim=1)
        fp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fp, dim=1)), dim=1)
        fn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fn, dim=1)), dim=1)
        tn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tn, dim=1)), dim=1)

    if square:
        tp = tp ** 2
        fp = fp ** 2
        fn = fn ** 2
        tn = tn ** 2

    if len(axes) > 0:
        tp = sum_tensor(tp, axes, keepdim=False)
        fp = sum_tensor(fp, axes, keepdim=False)
        fn = sum_tensor(fn, axes, keepdim=False)
        tn = sum_tensor(tn, axes, keepdim=False)
    
    return tp, fp, fn, tn


class SoftDiceLoss(nn.Module):
    def __init__(self, weight=None, apply_nonlin=None, batch_dice=True, do_bg=False, smooth=1.):
        """
        """
        super(SoftDiceLoss, self).__init__()
        if weight is not None:
            weight = torch.FloatTensor(weight).cuda()

        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.weight = weight

    def forward(self, x, y, loss_mask=None, is_training=True):
        shp_x = x.shape

        if self.batch_dice:
            axes = [0] + list(range(2, len(shp_x)))
        else:
            axes = list(range(2, len(shp_x)))

        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        tp, fp, fn, _ = get_tp_fp_fn_tn(x, y, axes, loss_mask, False)

        nominator = 2 * tp + self.smooth
        denominator = 2 * tp + fp + fn + self.smooth

        dc = nominator / (denominator + 1e-8)

        if not self.do_bg:
            if self.batch_dice:
                dc = dc[1:]
            else:
                dc = dc[:, 1:]
        
        if self.weight is not None: # <--
            if not self.do_bg and self.batch_dice:
                dc *= self.weight[1:]

            else:
                raise NotImplementedError


        
        if not is_training:
            return dc
        else:
            return 1-dc.mean()


class RobustCrossEntropyLoss(nn.CrossEntropyLoss):
    """
    this is just a compatibility layer because my target tensor is float and has an extra dimension
    """
    def __init__(self, weight=None):
        if weight is not None:
            weight = torch.FloatTensor(weight).cuda()
        super().__init__(weight=weight)
    
    def forward(self, input, target):
        if len(target.shape) == len(input.shape):
            assert target.shape[1] == 1
            target = target[:, 0]
        return super().forward(input, target.long())

    def update_weight(self, weight):
        self.weight = weight


class DC_and_CE_loss(nn.Module):
    def __init__(self, w_dc=None, w_ce=None, aggregate="sum", weight_ce=1, weight_dice=1,
                 log_dice=False, ignore_label=None):
        """
        CAREFUL. Weights for CE and Dice do not need to sum to one. You can set whatever you want.
        :param aggregate:
        :param square_dice:
        :param weight_ce:
        :param weight_dice:
        """
        super().__init__()

        ce_kwargs = {'weight': w_ce}
        if ignore_label is not None:
            ce_kwargs['reduction'] = 'none'
        
        self.log_dice = log_dice
        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        self.aggregate = aggregate
        self.ce = RobustCrossEntropyLoss(**ce_kwargs)

        self.ignore_label = ignore_label
        self.dc = SoftDiceLoss(weight=w_dc, apply_nonlin=softmax_helper)

    def forward(self, net_output, target):
        """
        target must be b, c, x, y(, z) with c=1
        :param net_output:
        :param target:
        :return:
        """
        if self.ignore_label is not None:
            assert target.shape[1] == 1, 'not implemented for one hot encoding'
            mask = target != self.ignore_label
            target[~mask] = 0
            mask = mask.float()
        else:
            mask = None

        dc_loss = self.dc(net_output, target, loss_mask=mask) if self.weight_dice != 0 else 0
        if self.log_dice:
            dc_loss = -torch.log(-dc_loss)

        ce_loss = self.ce(net_output, target[:, 0].long()) if self.weight_ce != 0 else 0
        if self.ignore_label is not None:
            ce_loss *= mask[:, 0]
            ce_loss = ce_loss.sum() / mask.sum()

        if self.aggregate == "sum":
            result = self.weight_ce * ce_loss + self.weight_dice * dc_loss

        else:
            raise NotImplementedError("nah son") # reserved for other stuff (later)
        return result

    def update_weight(self, weight):
        self.dc.weight = weight
        self.ce.weight = weight



class WeightedCrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(self, weight=None):
        if weight is not None:
            weight = torch.FloatTensor(weight).cuda()
        super().__init__(weight=weight, reduction='none')

    def forward(self, input, target, weight_map=None):
        '''
        - input: B, C, [WHD]
        - target: B, [WHD] / B, 1, [WHD]
        '''
        b = input.shape[0]

        if len(target.shape) == len(input.shape):
            assert target.shape[1] == 1
            target = target[:, 0]

        # print("\n",input.size(), target.size())
        loss = super().forward(input, target.long()) # B, [WHD]
        loss = loss.view(b, -1)

        if weight_map is not None:
            weight = weight_map.view(b, -1).detach()
            loss = loss * weight
        return torch.mean(loss)

    def update_weight(self, weight):
        self.weight = weight


class ClassDependent_WeightedCrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(self, weight=None, reduction='none'):
        if weight is not None:
            weight = torch.FloatTensor(weight).cuda()
        super().__init__(weight=weight)
        self.reduction = reduction

    def forward(self, input, target, weight_map=None):
        '''
        - input: B, C, [WHD]
        - target: B, [WHD] / B, 1, [WHD]
        '''
        b, c = input.shape[0], input.shape[1]

        if len(target.shape) == len(input.shape):
            assert target.shape[1] == 1
            target = target[:, 0]

        if weight_map is not None:
            loss = super().forward(input*weight_map.detach(), target.long()) # B, [WHD]
        else:
            loss = super().forward(input, target.long())

        loss = loss.view(b,  -1)

        return torch.mean(loss)

    def update_weight(self, weight):
        self.weight = weight



class Onehot_WeightedCrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(self, weight=None):
        if weight is not None:
            weight = torch.FloatTensor(weight).cuda()
        super().__init__(weight=weight, reduction='none')

    def forward(self, input, target, weight_map=None):
        '''
        - input: B, C, [WHD]
        - target: B, [WHD] / B, 1, [WHD]
        '''
        b = input.shape[0]

        # print("\n",input.size(), target.size())
        loss = super().forward(input, target) # B, [WHD]
        loss = loss.view(b, -1)

        if weight_map is not None:
            weight = weight_map.view(b, -1).detach()
            loss = loss * weight
        return torch.mean(loss)

    def update_weight(self, weight):
        self.weight = weight



import math
def foreground_js_divergence(logits_l, logits_u, eps=1e-6):
    """
    logits_l: labeled decoder 对 x_u 的输出, shape [B, C, D, H, W]
    logits_u: unlabeled decoder 对 x_u 的输出, shape [B, C, D, H, W]
    """

    prob_l = torch.softmax(logits_l, dim=1)
    prob_u = torch.softmax(logits_u, dim=1)

    m = 0.5 * (prob_l + prob_u)

    kl_l = (prob_l * (torch.log(prob_l + eps) - torch.log(m + eps))).sum(dim=1)
    kl_u = (prob_u * (torch.log(prob_u + eps) - torch.log(m + eps))).sum(dim=1)

    js_map = 0.5 * (kl_l + kl_u)

    pred_l = torch.argmax(prob_l, dim=1)
    pred_u = torch.argmax(prob_u, dim=1)

    # 只看前景区域，避免背景体素太多导致 JS 偏低
    fg_mask = (pred_l > 0) | (pred_u > 0)

    if fg_mask.sum() > 0:
        js_value = js_map[fg_mask].mean()
    else:
        js_value = js_map.mean()

    # 使用自然对数时，JS 最大为 ln(2)，归一化到 [0, 1]
    js_norm = js_value / math.log(2)

    return torch.clamp(js_norm, 0.0, 1.0)




class CentroidCovarianceLoss(nn.Module):
    """
    Centroid + diagonal covariance / std loss for small-object segmentation.

    Args:
        num_class: number of segmentation classes, including background.
        small_classes: target classes to apply this loss.
                       If None, use all foreground classes: [1, ..., num_class - 1].
        lambda_std: weight for std / diagonal covariance consistency.
        include_background: whether to include background class.
        min_voxels: skip class if its GT voxel number is smaller than this value.
        eps: numerical stability.
        reduction: "mean" or "sum".
    """

    def __init__(
        self,
        num_class: int,
        small_classes=None,
        lambda_std: float = 0.2,
        include_background: bool = False,
        min_voxels: int = 5,
        need_centroid=False,
        eps: float = 1e-6,
        reduction: str = "mean",
    ):
        super().__init__()
        self.need_centroid = need_centroid
        self.num_class = num_class
        self.lambda_std = lambda_std
        self.include_background = include_background
        self.min_voxels = min_voxels
        self.eps = eps
        self.reduction = reduction

        if small_classes is None:
            start_cls = 0 if include_background else 1
            self.small_classes = list(range(start_cls, num_class))
        else:
            self.small_classes = list(small_classes)

    def _make_coords(self, spatial_shape, device, dtype):
        """
        Generate normalized coordinate grid in [-1, 1].

        For 3D:
            coords shape: [D, H, W, 3]
            coordinate order: z, y, x
        """
        axes = [
            torch.linspace(-1.0, 1.0, steps=s, device=device, dtype=dtype)
            for s in spatial_shape
        ]

        mesh = torch.meshgrid(*axes, indexing="ij")
        coords = torch.stack(mesh, dim=-1)

        return coords

    def _compute_centroid_and_std(self, weight_map, coords):
        """
        Args:
            weight_map: [D, H, W] or [H, W], soft probability or hard mask.
            coords: [D, H, W, ndim] or [H, W, ndim]

        Returns:
            centroid: [ndim]
            std: [ndim], sqrt of diagonal covariance
        """
        spatial_dims = tuple(range(weight_map.ndim))

        mass = weight_map.sum() + self.eps

        centroid = (weight_map.unsqueeze(-1) * coords).sum(dim=spatial_dims) / mass

        centered = coords - centroid
        var = (weight_map.unsqueeze(-1) * centered.pow(2)).sum(dim=spatial_dims) / mass

        std = torch.sqrt(var + self.eps)

        return centroid, std

    def forward(self, logits, target):
        """
        Args:
            logits: [B, C, D, H, W] or [B, C, H, W]
            target: [B, D, H, W] / [B, H, W]
                    or [B, 1, D, H, W]
                    or one-hot [B, C, D, H, W]

        Returns:
            loss: scalar tensor
        """
        assert logits.dim() in (4, 5), \
            f"logits should be 2D or 3D segmentation output, got shape {logits.shape}"

        B, C = logits.shape[:2]
        assert C == self.num_class, \
            f"logits channel {C} does not match num_class {self.num_class}"

        prob = torch.softmax(logits, dim=1)
        spatial_shape = logits.shape[2:]

        coords = self._make_coords(
            spatial_shape=spatial_shape,
            device=logits.device,
            dtype=logits.dtype,
        )

        # Handle target shape
        if target.dim() == logits.dim() and target.shape[1] == self.num_class:
            # one-hot target: [B, C, ...]
            target_onehot = target.float()
            target_label = None
        else:
            # label target: [B, ...] or [B, 1, ...]
            if target.dim() == logits.dim() and target.shape[1] == 1:
                target = target[:, 0]
            target_label = target.long()
            target_onehot = None

        total_loss = logits.new_tensor(0.0)
        valid_count = 0

        for b in range(B):
            for c in self.small_classes:
                if c == 0 and not self.include_background:
                    continue

                pred_map = prob[b, c]

                if target_onehot is not None:
                    gt_map = target_onehot[b, c].to(dtype=logits.dtype)
                else:
                    gt_map = (target_label[b] == c).to(dtype=logits.dtype)

                # Skip absent or extremely tiny class in current crop
                if gt_map.sum() < self.min_voxels:
                    continue

                mu_pred, std_pred = self._compute_centroid_and_std(pred_map, coords)
                mu_gt, std_gt = self._compute_centroid_and_std(gt_map, coords)

                if self.need_centroid:
                    loss_centroid = F.smooth_l1_loss(mu_pred, mu_gt, reduction="mean")

                lower = 0.9 * std_gt.detach()
                upper = 1.1 * std_gt.detach()

                loss_low = torch.relu(lower - std_pred)
                loss_high = torch.relu(std_pred - upper)

                loss_std = (loss_low +  loss_high).mean()

                if self.need_centroid:
                    loss_c = loss_centroid +  loss_std
                else:
                    loss_c = loss_std


                total_loss = total_loss + loss_c
                valid_count += 1

        if valid_count == 0:
            return logits.sum() * 0.0

        if self.reduction == "mean":
            return total_loss / valid_count
        elif self.reduction == "sum":
            return total_loss
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")





import numpy as np
from scipy.ndimage import distance_transform_edt as distance
from skimage import segmentation as skimage_seg


def compute_sdf_dtc_binary(img_gt, out_shape, eps=1e-6):
    """
    DTC-style signed distance map for binary masks.

    Args:
        img_gt: [B, D, H, W], binary mask.
        out_shape: same as img_gt shape.
    Returns:
        normalized_sdf: [B, D, H, W], inside negative, outside positive.
    """
    img_gt = img_gt.astype(np.uint8)
    normalized_sdf = np.zeros(out_shape, dtype=np.float32)

    for b in range(out_shape[0]):
        posmask = img_gt[b].astype(bool)

        if posmask.any():
            negmask = ~posmask

            posdis = distance(posmask)
            negdis = distance(negmask)

            pos_min, pos_max = np.min(posdis), np.max(posdis)
            neg_min, neg_max = np.min(negdis), np.max(negdis)

            pos_norm = (posdis - pos_min) / (pos_max - pos_min + eps)
            neg_norm = (negdis - neg_min) / (neg_max - neg_min + eps)

            sdf = neg_norm - pos_norm

            boundary = skimage_seg.find_boundaries(
                posmask, mode="inner"
            ).astype(np.uint8)

            sdf[boundary == 1] = 0
            normalized_sdf[b] = sdf.astype(np.float32)

    return normalized_sdf


def batch_label_to_all_sdf_dtc(label_batch, num_class, include_background=False):
    """
    Args:
        label_batch: torch.Tensor or np.ndarray
            shape = [B, 1, D, W, H]
            integer label, not one-hot.

        num_class: total class number, including background.

        include_background:
            False means only generate class 1 ~ num_class-1.

    Returns:
        sdf_maps: [B, K, D, W, H]
        valid:    [B, K]
    """
    import torch

    if torch.is_tensor(label_batch):
        label_np = label_batch.detach().cpu().numpy()
    else:
        label_np = label_batch

    assert label_np.ndim == 5, f"Expected [B,1,D,W,H], got {label_np.shape}"
    assert label_np.shape[1] == 1, f"Expected channel dim = 1, got {label_np.shape}"

    B = label_np.shape[0]

    if include_background:
        class_ids = list(range(num_class))
    else:
        class_ids = list(range(1, num_class))

    batch_sdf_list = []
    batch_valid_list = []

    for b in range(B):
        label_b = label_np[b, 0].astype(np.int16)  # [D, W, H]

        sdf_list = []
        valid_list = []

        for c in class_ids:
            mask_c = (label_b == c).astype(np.uint8)  # [D, W, H]

            valid_list.append(mask_c.sum() > 0)

            mask_c_batched = mask_c[None, ...]  # [1, D, W, H]

            sdf_c = compute_sdf_dtc_binary(
                img_gt=mask_c_batched,
                out_shape=mask_c_batched.shape,
            )[0]  # [D, W, H]

            sdf_list.append(sdf_c)

        sdf_b = np.stack(sdf_list, axis=0).astype(np.float32)      # [K, D, W, H]
        valid_b = np.array(valid_list, dtype=bool)                 # [K]

        batch_sdf_list.append(sdf_b)
        batch_valid_list.append(valid_b)

    sdf_maps = np.stack(batch_sdf_list, axis=0).astype(np.float32)  # [B, K, D, W, H]
    valid = np.stack(batch_valid_list, axis=0).astype(bool)         # [B, K]

    return sdf_maps, valid



class ValidMSELoss(nn.Module):
    """
    Valid-based MSE loss for level-set / SDF regression.

    pred_sdf: [B, K, D, W, H]
    gt_sdf:   [B, K, D, W, H]
    valid:    [B, K]
              valid[b, k] = True means this class exists in this sample.

    K = num_cls - 1 if background is excluded.
    """

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred_sdf, gt_sdf, valid):
        assert pred_sdf.shape == gt_sdf.shape, \
            f"pred_sdf shape {pred_sdf.shape} != gt_sdf shape {gt_sdf.shape}"

        B, K = pred_sdf.shape[:2]

        if not torch.is_tensor(valid):
            valid = torch.from_numpy(valid)

        valid = valid.to(device=pred_sdf.device, dtype=pred_sdf.dtype)

        assert valid.shape == (B, K), \
            f"valid shape should be [B, K], got {valid.shape}, expected {(B, K)}"

        # [B, K, D, W, H]
        loss_map = (pred_sdf - gt_sdf.detach()) ** 2

        # 每个样本、每个类别，先对空间维度求平均
        loss_per_class = loss_map.mean(dim=(2, 3, 4))  # [B, K]

        valid_sum = valid.sum()

        if valid_sum < 1:
            return pred_sdf.sum() * 0.0

        loss = (loss_per_class * valid).sum() / (valid_sum + self.eps)

        return loss




def compute_sdf_class_weight(
    seg_logits,
    sdf_maps,
    valid,
    num_cls,
    alpha=0.5,
    w_min=0.5,
    w_max=3.0,
    eps=1e-6,
):
    """
    seg_logits: [B, num_cls, D, W, H]
    sdf_maps:   [B, num_cls-1, D, W, H]
    valid:      [B, num_cls-1]

    return:
        w_fg:  [num_cls-1], foreground-only weight
        w_all: [num_cls], background + foreground weight
    """

    prob_fg = torch.softmax(seg_logits, dim=1)[:, 1:, ...]  # [B, K, D, W, H]

    if isinstance(sdf_maps, np.ndarray):
        sdf_maps = torch.from_numpy(sdf_maps).to(device=seg_logits.device, dtype=seg_logits.dtype)
    else:
        sdf_maps = sdf_maps.to(device=seg_logits.device, dtype=seg_logits.dtype)

    if isinstance(valid, np.ndarray):
        valid = torch.from_numpy(valid).to(device=seg_logits.device, dtype=seg_logits.dtype)
    else:
        valid = valid.to(device=seg_logits.device, dtype=seg_logits.dtype)

    outside_dist = torch.clamp(sdf_maps, min=0.0)
    inside_dist = torch.clamp(-sdf_maps, min=0.0)

    spatial_dims = tuple(range(2, prob_fg.dim()))

    # FP difficulty: 预测概率落在真实目标外部越远，越困难
    fp_score = (prob_fg * outside_dist).sum(dim=spatial_dims) / (
        prob_fg.sum(dim=spatial_dims) + eps
    )
    # FN difficulty: 真实目标内部概率越低，越困难
    fn_score = ((1.0 - prob_fg) * inside_dist).sum(dim=spatial_dims) / (
        inside_dist.sum(dim=spatial_dims) + eps
    )

    difficulty =  fp_score +  fn_score  # [B, K]

    # 只统计当前 batch 中存在的类别
    difficulty = (difficulty * valid).sum(dim=0) / (valid.sum(dim=0) + eps)  # [K]

    present = valid.sum(dim=0) > 0

    if present.any():
        mean_diff = difficulty[present].mean()
        difficulty_norm = difficulty / (mean_diff + eps)
    else:
        difficulty_norm = torch.ones_like(difficulty)

    # 权重围绕 1 波动
    w_fg = 1.0 +  (difficulty_norm - 1.0)

    # 当前 batch 没出现的类别，不更新为大权重
    w_fg = torch.where(present, w_fg, torch.ones_like(w_fg))

    w_fg = torch.clamp(w_fg, min=w_min, max=w_max)

    # CE 需要背景占位，背景权重设为 1
    w_bg = torch.ones(1, device=seg_logits.device, dtype=seg_logits.dtype)
    w_all = torch.cat([w_bg, w_fg], dim=0)

    return w_fg.detach(), w_all.detach()