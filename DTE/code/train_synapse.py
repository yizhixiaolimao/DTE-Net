import os
import sys
import logging
import csv
from tqdm import tqdm
import argparse
#skcdf
from test import safe_asd, safe_dc, test_single_case

parser = argparse.ArgumentParser()
parser.add_argument('--beta', type=float,  default=0.4,
                    help='balance factor to control regional and sdm loss')
parser.add_argument('--task', type=str, default='synapse')
parser.add_argument('--exp', type=str, default='synapse_10p')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('-sl', '--split_labeled', type=str, default='labeled_10p')
parser.add_argument('-su', '--split_unlabeled', type=str, default='unlabeled_10p')
parser.add_argument('-se', '--split_eval', type=str, default='eval')
parser.add_argument('-m', '--mixed_precision', action='store_true', default=True)  # <--
parser.add_argument('-ep', '--max_epoch', type=int, default=2125)
parser.add_argument('--cps_loss', type=str, default='w_ce+dice')
parser.add_argument('--sup_loss', type=str, default='w_ce+dice')
parser.add_argument('--batch_size', type=int, default=2)
parser.add_argument('--num_workers', type=int, default=2)
#原0.3
parser.add_argument('--base_lr', type=float, default=0.05)

parser.add_argument('-s', '--ema_w', type=float, default=0.99)

parser.add_argument('-g', '--gpu', type=str, default='0')
parser.add_argument('-w', '--cps_w', type=float, default=10)

parser.add_argument('-r', '--cps_rampup', action='store_true', default=True)  # <--
parser.add_argument('-cr', '--consistency_rampup', type=float, default=None)
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch
from torch import nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from models.DTE import VNet_Decouple_Attention_tri
from utils import maybe_mkdir, get_lr, fetch_data, seed_worker, poly_lr,count_model_parameters
from utils.loss import DC_and_CE_loss, RobustCrossEntropyLoss, SoftDiceLoss, foreground_js_divergence, \
    CentroidCovarianceLoss, batch_label_to_all_sdf_dtc, ValidMSELoss, compute_sdf_class_weight
from data.transforms import RandomCrop, CenterCrop, ToTensor, RandomFlip_X, RandomFlip_Y, RandomGamma, RandomScale, \
    RandomGaussianNoise

from batchgenerators.transforms.noise_transforms import GaussianBlurTransform
from data.data_loaders import Synapse_AMOS
from utils.config import Config

config = Config(args.task)




def sigmoid_rampup(current, rampup_length):
    '''Exponential rampup from https://arxiv.org/abs/1610.02242'''
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))

def get_current_consistency_weight(epoch):
    if args.cps_rampup:
        # Consistency ramp-up from https://arxiv.org/abs/1610.02242
        if args.consistency_rampup is None:
            args.consistency_rampup = args.max_epoch
        return args.cps_w * sigmoid_rampup(epoch, args.consistency_rampup)
    else:
        return args.cps_w

def get_current_beta(epoch):
    if args.cps_rampup:
        # Consistency ramp-up from https://arxiv.org/abs/1610.02242
        if args.consistency_rampup is None:
            args.consistency_rampup = args.max_epoch
        return args.beta * sigmoid_rampup(epoch, args.consistency_rampup)
    else:
        return args.beta

def xavier_normal_init_weight(model):
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            torch.nn.init.xavier_normal_(m.weight)
        elif isinstance(m, nn.BatchNorm3d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return model

def make_loss_function(name, weight=None):
    if name == 'ce':
        return RobustCrossEntropyLoss()
    elif name == 'wce':
        return RobustCrossEntropyLoss(weight=weight)
    elif name == 'ce+dice':
        return DC_and_CE_loss()
    elif name == 'wce+dice':
        return DC_and_CE_loss(w_ce=weight)
    elif name == 'w_ce+dice':
        return DC_and_CE_loss(w_dc=weight, w_ce=weight)
    elif name == 'dice':
        return SoftDiceLoss()
    else:
        raise ValueError(name)

def make_loader(split, dst_cls=Synapse_AMOS, repeat=None, is_training=True, unlabeled=False):
    if is_training:
        dst = dst_cls(
            task=args.task,
            split=split,
            repeat=repeat,
            unlabeled=unlabeled,
            num_cls=config.num_cls,
            transform=transforms.Compose([
                RandomCrop(config.patch_size),
                RandomFlip_X(),
                RandomFlip_Y(),
                RandomScale(scale=(0.9, 1), prob=0.3),
                RandomGamma(gamma_range=(0.9, 1.1), per_channel=True, retain_stats=True, prob=0.3),
                # GaussianBlurTransform((0.5, 0.8), p_per_sample=0.3),
                # RandomGaussianNoise(std=(0.0, 0.03), prob=0.3),
                ToTensor()
            ])

        )
        g = torch.Generator()
        current_seed = args.seed + (1 if unlabeled else 0)
        g.manual_seed(current_seed)

        return DataLoader(
            dst,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=g,
            drop_last=True
        )
    else:
        dst = dst_cls(
            task=args.task,
            split=split,
            is_val=True,
            num_cls=config.num_cls,
            transform=transforms.Compose([
                ToTensor()
            ])
        )
        return DataLoader(dst, pin_memory=True)

def make_vnet_decouple():
    model = VNet_Decouple_Attention_tri(
        n_channels=config.num_channels,
        n_classes=config.num_cls,
        n_filters=config.n_filters,
        normalization='batchnorm',
        has_dropout=True
    ).cuda()


    optimizer = optim.SGD(
        model.parameters(),
        lr=args.base_lr,
        momentum=0.9,
        weight_decay=3e-5,
        nesterov=True
    )
    return model, optimizer





if __name__ == '__main__':
    import random

    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.use_deterministic_algorithms(True, warn_only=True)

    # make logger file
    snapshot_path = f'/FM_data/cyf/CPS/output/Ours_96/dhg/{args.exp}/{args.seed}'
    #snapshot_path = f'/data/cyf/codes/CPS/output/Ours_f_96/{args.exp}/{args.seed}'
    maybe_mkdir(snapshot_path)
    maybe_mkdir(os.path.join(snapshot_path, 'ckpts'))

    gamma_csv_dir = os.path.join(snapshot_path, str(args.seed))
    maybe_mkdir(gamma_csv_dir)

    gamma_csv_path = os.path.join(gamma_csv_dir, 'gamma_epoch.csv')

    with open(gamma_csv_path, mode='w', newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([
            'epoch',
            'gamma_keep_mean',
            'gamma_keep_std',
            'gamma_keep_min',
            'gamma_keep_max',
            'js_mean',
            'gate_mean'
        ])

    # make logger
    writer = SummaryWriter(os.path.join(snapshot_path, 'tensorboard'))
    logging.basicConfig(
        filename=os.path.join(snapshot_path, 'train.log'),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S'
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    # make data loader
    unlabeled_loader = make_loader(args.split_unlabeled, unlabeled=True)  # 16
    labeled_loader = make_loader(args.split_labeled, repeat=len(unlabeled_loader.dataset))  # 4
    eval_loader = make_loader(args.split_eval, is_training=False)  # 4

    logging.info(f'{len(labeled_loader)} itertations per epoch (labeled)')
    logging.info(f'{len(unlabeled_loader)} itertations per epoch (unlabeled)')

    model, optimizer = make_vnet_decouple()
    model = xavier_normal_init_weight(model)

    parameter_info = count_model_parameters(model)


    logging.info(optimizer)

    num_cls = config.num_cls



    sup_loss_func = make_loss_function(args.sup_loss)
    unsup_loss_func = make_loss_function(args.cps_loss)


    MSE_Loss = ValidMSELoss().cuda()

    cps_w = get_current_consistency_weight(0)
    beta = get_current_beta(0)

    best_eval = 0.0
    best_epoch = 0
    gamma_t = args.ema_w
    for epoch_num in range(args.max_epoch + 1):
        loss_list = []
        loss_cps_list = []
        loss_sup_list = []
        js_list = []
        gate_list = []
        gamma_list = []

        model.train()

        for batch_l, batch_u in tqdm(zip(labeled_loader, unlabeled_loader)):

            # for decoder_l_name, decoder_l_params in model.decoder_l.named_parameters():
            #     if decoder_l_name in model.decoder_level.state_dict().keys():
            #         decoder_level_params = model.decoder_level.state_dict()[decoder_l_name]
            #         # decoder_level_params = model.decoder_level.state_dict()[decoder_l_name]
            #
            #         if decoder_l_params.shape == decoder_level_params.shape:
            #             decoder_l_params.data = args.ema_w * decoder_l_params.data + (
            #                     1 - args.ema_w) * decoder_level_params.data

            optimizer.zero_grad()
            image_l, label_l = fetch_data(batch_l)
            image_u = fetch_data(batch_u, labeled=False)
            image = torch.cat([image_l, image_u], dim=0)
            tmp_bs = image.shape[0] // 2




            if True:
                if True:
                    #有标签解码器的有标签分支
                    output_A,level_output_A = model(image, pred_type = "labeled" )
                    output_l = output_A[:tmp_bs, ...]
                    level_output_l = level_output_A[:tmp_bs, ...]

                    #有标签解码器的levelset分支
                    sdf_maps, valid = batch_label_to_all_sdf_dtc(
                        label_batch=label_l,
                        num_class=config.num_cls,
                        include_background=False,  # 不计算背景
                    )

                    sdf_maps = torch.from_numpy(sdf_maps).float().to(level_output_l.device)
                    valid = torch.from_numpy(valid).to(level_output_l.device)


                    with torch.no_grad():
                        w_fg, w_all = compute_sdf_class_weight(
                            seg_logits=output_l,
                            sdf_maps=sdf_maps,
                            valid=valid,
                            num_cls=config.num_cls,
                            alpha=1.0,
                            w_min=0.5,
                            w_max=2,
                        )
                        sup_loss_func.update_weight(w_all)

                    L_sup = sup_loss_func(output_l,label_l)  + beta * MSE_Loss(level_output_l[:, 1:, ...],sdf_maps,valid)

                    #无标签分支
                    pseudo_label_prob = output_A[tmp_bs:, ...]
                    pseudo_label = torch.argmax(pseudo_label_prob, dim=1, keepdim=True).long()
                    #无标签解码器的分支
                    output_u = model(image_u, pred_type = "unlabeled")

                    L_u = unsup_loss_func(output_u, pseudo_label.detach())

                    with torch.no_grad():
                        js_value = foreground_js_divergence(pseudo_label_prob, output_u)

                    min_js = 0.05
                    max_js = 0.20
                    gate = (js_value - min_js) / (max_js - min_js)
                    gate = torch.clamp(gate, 0.0, 1.0)

                    gamma_min = 0.001
                    gamma_max = 0.1
                    gamma_t = 1 - (gamma_min + (gamma_max - gamma_min) * gate.item())

                    loss = L_sup + cps_w * L_u

                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    #当前batch 去更新
                    for decoder_u_name, decoder_u_params in model.decoder_u.named_parameters():
                        if decoder_u_name in model.decoder_l.state_dict().keys():
                            decoder_l_params = model.decoder_l.state_dict()[decoder_u_name]
                            if decoder_u_params.shape == decoder_l_params.shape:
                                decoder_u_params.data = gamma_t * decoder_u_params.data + (
                                            1 - gamma_t) * (decoder_l_params.data)

            else:
                raise NotImplementedError

            loss_list.append(loss.item())
            loss_sup_list.append(L_sup.item())
            loss_cps_list.append(L_u.item())
            js_list.append(js_value.item())
            gate_list.append(gate.item())
            gamma_list.append(gamma_t)

        lr = get_lr(optimizer)

        js_mean = float(np.mean(js_list))
        gate_mean = float(np.mean(gate_list))
        gamma_keep_mean = float(np.mean(gamma_list))
        gamma_keep_std = float(np.std(gamma_list))
        gamma_keep_min = float(np.min(gamma_list))
        gamma_keep_max = float(np.max(gamma_list))

        writer.add_scalar('lr', lr, epoch_num)
        writer.add_scalar('cps_w', cps_w, epoch_num)
        writer.add_scalar('loss/loss', np.mean(loss_list), epoch_num)
        writer.add_scalar('loss/sup', np.mean(loss_sup_list), epoch_num)
        writer.add_scalar('loss/cps', np.mean(loss_cps_list), epoch_num)

        writer.add_scalar('dynamic/js_mean', js_mean, epoch_num)
        writer.add_scalar('dynamic/gate_mean', gate_mean, epoch_num)
        writer.add_scalar('dynamic/gamma_keep_mean', gamma_keep_mean, epoch_num)

        with open(gamma_csv_path, mode='a', newline='') as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow([
                epoch_num,
                gamma_keep_mean,
                gamma_keep_std,
                gamma_keep_min,
                gamma_keep_max,
                js_mean,
                gate_mean
            ])


        logging.info(
                    f'epoch {epoch_num}: '
                    f'loss: {np.mean(loss_list)}, '
                    f'cpsw: {cps_w}, '
                    f'lr: {lr}, '
                    f'js_mean: {np.mean(js_list)}, '
                    f'gate_mean: {np.mean(gate_list)}, '
                    f'gamma_keep_mean: {np.mean(gamma_list)}, '
        )

        optimizer.param_groups[0]['lr'] = poly_lr(epoch_num, args.max_epoch, args.base_lr, 0.9)
        cps_w = get_current_consistency_weight(epoch_num)
        beta = get_current_beta(epoch_num)


        if epoch_num  >= 1000:
            #新增
            dice_list = [[] for _ in range(config.num_cls - 1)]
            asd_list = [[] for _ in range(config.num_cls - 1)]
            model.eval()
            

            dice_func = SoftDiceLoss(smooth=1e-8)
            for batch in tqdm(eval_loader):
                with torch.no_grad():
                    image, gt = fetch_data(batch)
                    #滑动窗口验证
                    output = test_single_case(model, image, stride_xy=16, stride_z=8, patch_size=config.patch_size, num_classes=config.num_cls)
                    #output = model(image, pred_type = "unlabeled")
                    del image

                    shp = output.shape
                    gt = gt.long()
                    y_onehot = torch.zeros(shp).cuda()
                    y_onehot.scatter_(1, gt, 1)

                    x_onehot = torch.zeros(shp).cuda()
                    output = torch.argmax(output, dim=1, keepdim=True).long()
                    x_onehot.scatter_(1, output, 1)

                    dice = dice_func(x_onehot, y_onehot, is_training=False)
                    dice = dice.data.cpu().numpy()
                    for i, d in enumerate(dice):
                        dice_list[i].append(d)

                    # ===== ASD：新增逐类别计算 =====
                    pred_np = output.detach().cpu().numpy()
                    gt_np = gt.detach().cpu().numpy()

                    pred_np = np.squeeze(pred_np, axis=1)
                    gt_np = np.squeeze(gt_np, axis=1)

                    for b in range(pred_np.shape[0]):
                        pred = pred_np[b]
                        label = gt_np[b]

                        one_case_asd = []

                        # 跳过背景类 0，只计算前景类别
                        for cls_id in range(1, config.num_cls):
                            pred_cls = pred == cls_id
                            label_cls = label == cls_id

                            cls_asd = safe_asd(pred_cls, label_cls)

                            asd_list[cls_id - 1].append(cls_asd)

            #新增
            # ===== Dice: class x case -> case-level =====
            dice_array = np.array(dice_list, dtype=np.float32)  # [num_cls - 1, num_cases]
            
            dice_mean = np.nanmean(dice_array, axis=1)
            case_dice = np.nanmean(dice_array, axis=0)

            # 最终表格中的 Dice mean ± std：再对 case 求 mean 和 std
            mean_dice = np.nanmean(case_dice)
            std_dice = np.nanstd(case_dice)


            # ===== ASD: class x case -> case-level =====
            asd_array = np.array(asd_list, dtype=np.float32)  # [num_cls - 1, num_cases]

            asd_mean = np.nanmean(asd_array, axis=1)
            case_asd = np.nanmean(asd_array, axis=0)

            # 最终表格中的 ASD mean ± std：再对 case 求 mean 和 std
            mean_asd = np.nanmean(case_asd)
            std_asd = np.nanstd(case_asd)

            logging.info(
                    f'evaluation epoch {epoch_num}, '
                    f'mean dice: {mean_dice}, '
                    f'dice std: {std_dice}, '
                    f'mean ASD: {mean_asd}, '
                    f'ASD std: {std_asd}, '
                    f'class dice: {dice_mean.tolist()}, '
                    f'class ASD: {asd_mean.tolist()}'
            )
            #到此为止

            # '''
            if np.mean(dice_mean) > best_eval:
                best_eval = np.mean(dice_mean)
                best_epoch = epoch_num
                save_path = os.path.join(snapshot_path, f'ckpts/best_model.pth')
                torch.save(model.state_dict(),save_path)
                logging.info(f'saving best model to {save_path}')
            logging.info(f'\t best eval dice is {best_eval} in epoch {best_epoch}')

            if epoch_num - best_epoch == config.early_stop_patience:
                logging.info(f'Early stop.')
                break

    writer.close()
    # ===== Final test using the best validation checkpoint =====
    best_model_path = os.path.join(snapshot_path, 'ckpts', 'best_model.pth')
    test_loader = make_loader('test', is_training=False)

    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f'Best model not found: {best_model_path}')

    model.load_state_dict(torch.load(best_model_path, map_location='cuda'))
    model.eval()
    logging.info(f'Loaded best model from {best_model_path} for final testing.')

    dice_list = [[] for _ in range(config.num_cls - 1)]
    asd_list = [[] for _ in range(config.num_cls - 1)]
    dice_func = SoftDiceLoss(smooth=1e-8)

    for batch in tqdm(test_loader, desc='Final test'):
        with torch.no_grad():
            image, gt = fetch_data(batch)
            output = test_single_case(
                model,
                image,
                stride_xy=16,
                stride_z=8,
                patch_size=config.patch_size,
                num_classes=config.num_cls
            )
            del image

            shp = output.shape
            gt = gt.long()

            y_onehot = torch.zeros(shp, device=output.device)
            y_onehot.scatter_(1, gt, 1)

            x_onehot = torch.zeros(shp, device=output.device)
            output = torch.argmax(output, dim=1, keepdim=True).long()
            x_onehot.scatter_(1, output, 1)

            dice = dice_func(x_onehot, y_onehot, is_training=False)
            dice = dice.data.cpu().numpy()
            for i, d in enumerate(dice):
                dice_list[i].append(d)

            pred_np = np.squeeze(output.detach().cpu().numpy(), axis=1)
            gt_np = np.squeeze(gt.detach().cpu().numpy(), axis=1)

            for b in range(pred_np.shape[0]):
                pred = pred_np[b]
                label = gt_np[b]

                for cls_id in range(1, config.num_cls):
                    pred_cls = pred == cls_id
                    label_cls = label == cls_id
                    asd_list[cls_id - 1].append(safe_asd(pred_cls, label_cls))

    dice_array = np.array(dice_list, dtype=np.float32)
    dice_mean = np.nanmean(dice_array, axis=1)
    case_dice = np.nanmean(dice_array, axis=0)
    mean_dice = np.nanmean(case_dice)
    std_dice = np.nanstd(case_dice)

    asd_array = np.array(asd_list, dtype=np.float32)
    asd_mean = np.nanmean(asd_array, axis=1)
    case_asd = np.nanmean(asd_array, axis=0)
    mean_asd = np.nanmean(case_asd)
    std_asd = np.nanstd(case_asd)

    logging.info(
        f'final test using best model from epoch {best_epoch}, '
        f'mean dice: {mean_dice}, '
        f'dice std: {std_dice}, '
        f'mean ASD: {mean_asd}, '
        f'ASD std: {std_asd}, '
        f'class dice: {dice_mean.tolist()}, '
        f'class ASD: {asd_mean.tolist()}'
    )

