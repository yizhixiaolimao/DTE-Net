import torch
import numpy as np
import torch.nn.functional as F


class CenterCrop(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image = sample['image']
        padding_flag = image.shape[0] <= self.output_size[0] or \
                       image.shape[1] <= self.output_size[1] or \
                       image.shape[2] <= self.output_size[2]

        # pad the sample if necessary
        if padding_flag:
            pw = max((self.output_size[0] - image.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - image.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - image.shape[2]) // 2 + 3, 0)

        w1, h1, d1 = None, None, None
        ret_dict = {}
        # resize_shape=(self.output_size[0]+self.output_size[0]//4,
        #               self.output_size[1]+self.output_size[1]//4,
        #               self.output_size[2]+self.output_size[2]//4)
        if w1 is None:
            (w, h, d) = image.shape
            w1 = int(round((w - self.output_size[0]) / 2.))
            h1 = int(round((h - self.output_size[1]) / 2.))
            d1 = int(round((d - self.output_size[2]) / 2.))
        for key in sample.keys():
            item = sample[key]
            # item = torch.FloatTensor(item).unsqueeze(0).unsqueeze(0)
            # print(item.shape)
            # if key == 'image':
            #     item = F.interpolate(item, size=resize_shape,mode='trilinear', align_corners=False)
            # else:
            #     item = F.interpolate(item, size=resize_shape, mode="nearest")
                # print(item.max())
            # item = item.squeeze().numpy()
            if padding_flag:
                item = np.pad(item, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)

            item = item[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
            ret_dict[key] = item





        return ret_dict

class RandomCrop(object):
    '''
    Crop randomly the image in a sample
    Args:
    output_size (int): Desired output size
    '''
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image = sample['image']
        padding_flag = image.shape[0] <= self.output_size[0] or image.shape[1] <= self.output_size[1] or image.shape[2] <= self.output_size[2]
        # pad the sample if necessary
        if padding_flag:
            pw = max((self.output_size[0] - image.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - image.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - image.shape[2]) // 2 + 3, 0)
        
        w1, h1, d1 = None, None, None
        ret_dict = {}
        # print(image.shape)
        # resize_shape=(self.output_size[0]+self.output_size[0]//4,
        #               self.output_size[1]+self.output_size[1]//4,
        #               self.output_size[2]+self.output_size[2]//4)
        if w1 is None:
            (w, h, d) = image.shape
            w1 = np.random.randint(0, w - self.output_size[0])
            h1 = np.random.randint(0, h - self.output_size[1])
            d1 = np.random.randint(0, d - self.output_size[2])

        for key in sample.keys():
            item = sample[key]
            # item = torch.FloatTensor(item).unsqueeze(0).unsqueeze(0)
            # print(item.shape)
            # if key == 'image':
            #     item = F.interpolate(item, size=resize_shape,mode='trilinear', align_corners=False)
                # print("img",item.shape)
            # else:
            #     item = F.interpolate(item, size=resize_shape, mode="nearest")
                # print("lbl",item.shape)
            # item = item.squeeze().numpy()
            if padding_flag:
                item = np.pad(item, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)

            item = item[w1:w1+self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
            # print(item.shape)
            ret_dict[key] = item

            prob = (np.random.uniform(0, 1), np.random.uniform(0, 1))


        return ret_dict

class RandomFlip_Z:
    def __init__(self, prob=0.5):
        self.prob = prob

    def _flip(self, img, prob):
        if prob <= self.prob:
            img = np.flip(img,0).copy()
        return img

    def __call__(self, sample):
        prob = np.random.uniform(0, 1)
        ret_dict = {}

        for key in sample.keys():
            item = sample[key]
            item = self._flip(item, prob)
            ret_dict[key] = item

        return ret_dict



class RandomFlip_X:
    def __init__(self, prob=0.5):
        self.prob = prob

    def _flip(self, img, prob):
        if prob <= self.prob:
            img = np.flip(img,1).copy()
        return img

    def __call__(self, sample):
        prob = np.random.uniform(0, 1)
        ret_dict = {}

        for key in sample.keys():
            item = sample[key]
            item = self._flip(item, prob)
            ret_dict[key] = item

        return ret_dict

class RandomFlip_Y:
    def __init__(self, prob=0.5):
        self.prob = prob

    def _flip(self, img, prob):
        if prob <= self.prob:
            img = np.flip(img, 2).copy()
        return img

    def __call__(self, sample):
        prob = np.random.uniform(0, 1)
        ret_dict = {}
        for key in sample.keys():
            item = sample[key]
            item = self._flip(item, prob)
            ret_dict[key] = item
        return ret_dict

class ToTensor(object):
    '''Convert ndarrays in sample to Tensors.'''
    def __call__(self, sample):
        ret_dict = {}
        for key in sample.keys():
            item = sample[key]
            if key == 'image':
                # print(item.max())
                ret_dict[key] = torch.from_numpy(item).unsqueeze(0).float()
            elif key == 'label':
                # item[item>config.num_cls-1]=0
                ret_dict[key] = torch.from_numpy(item).long()
            else:
                raise ValueError(key)
        # print(ret_dict['image'].shape)
        
        return ret_dict


class RandomCrop_Batch(object): #2,80,160,160
    '''
    Crop randomly the image in a sample
    Args:
    output_size (int): Desired output size
    '''

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image = sample['image']
        padding_flag = image.shape[1] <= self.output_size[1] or image.shape[2] <= self.output_size[2] or image.shape[
            3] <= self.output_size[3]
        # pad the sample if necessary
        if padding_flag:
            pw = max((self.output_size[1] - image.shape[1]) // 2 + 3, 0)
            ph = max((self.output_size[2] - image.shape[2]) // 2 + 3, 0)
            pd = max((self.output_size[3] - image.shape[3]) // 2 + 3, 0)

        w1, h1, d1 = None, None, None
        ret_dict = {}
        # print(image.shape)
        # resize_shape=(self.output_size[0]+self.output_size[0]//4,
        #               self.output_size[1]+self.output_size[1]//4,
        #               self.output_size[2]+self.output_size[2]//4)
        if w1 is None:
            (b, w, h, d) = image.shape
            w1 = np.random.randint(0, w - self.output_size[1])
            h1 = np.random.randint(0, h - self.output_size[2])
            d1 = np.random.randint(0, d - self.output_size[3])

        for key in sample.keys():
            item = sample[key]
            # item = torch.FloatTensor(item).unsqueeze(0).unsqueeze(0)
            # print(item.shape)
            # if key == 'image':
            #     item = F.interpolate(item, size=resize_shape,mode='trilinear', align_corners=False)
            # print("img",item.shape)
            # else:
            #     item = F.interpolate(item, size=resize_shape, mode="nearest")
            # print("lbl",item.shape)
            # item = item.squeeze().numpy()
            if padding_flag:
                item = np.pad(item, [(0, 0), (pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)

            item = item[0:b, w1:w1 + self.output_size[1], h1:h1 + self.output_size[2], d1:d1 + self.output_size[3]]

            # print(item.shape)
            ret_dict[key] = item

        return ret_dict





class RandomFlip_LR_Batch:
    def __init__(self, prob=0.5):
        self.prob = prob

    def _flip(self, img, prob):
        if prob[0] <= self.prob:
            img = np.flip(img, 2).copy()
        return img

    def __call__(self, sample):
        prob = (np.random.uniform(0, 1), np.random.uniform(0, 1))
        ret_dict = {}
        for key in sample.keys():
            item = sample[key]
            item = self._flip(item, prob)
            ret_dict[key] = item
        return ret_dict


class RandomFlip_UD_Batch:
    def __init__(self, prob=0.5):
        self.prob = prob

    def _flip(self, img, prob):
        if prob[1] <= self.prob:
            img = np.flip(img, 3).copy()

        return img

    def __call__(self, sample):
        prob = (np.random.uniform(0, 1), np.random.uniform(0, 1))
        ret_dict = {}
        for key in sample.keys():
            item = sample[key]
            item = self._flip(item, prob)
            ret_dict[key] = item
        return ret_dict


class ToTensor_Batch(object):
    '''Convert ndarrays in sample to Tensors.'''

    def __call__(self, sample):
        ret_dict = {}
        for key in sample.keys():
            item = sample[key]
            if key == 'image':
                # print(item.max())
                ret_dict[key] = torch.from_numpy(item).unsqueeze(1).float()
            elif key == 'label':
                # item[item>config.num_cls-1]=0
                ret_dict[key] = torch.from_numpy(item).long()
            else:
                raise ValueError(key)
        # print(ret_dict['image'].shape)

        return ret_dict
import random

class RandomScale:
    def __init__(
        self,
        scale=(0.6, 1.0),
        prob=0.5,
        image_key="image",
        label_key="label",
        check_label_unique=True,
    ):
        self.scale = scale
        self.prob = prob
        self.image_key = image_key
        self.label_key = label_key
        self.check_label_unique = check_label_unique

    def __call__(self, sample):
        ret_dict = dict(sample)

        if random.random() >= self.prob:
            return ret_dict

        image = ret_dict[self.image_key]
        label = ret_dict[self.label_key]

        image_ndim = image.ndim
        label_ndim = label.ndim
        label_dtype = label.dtype

        label_unique_before = np.unique(label)

        # =========================
        # image 统一转成 [B, C, D, H, W]
        # =========================
        if image.ndim == 3:
            # [D, H, W] -> [1, 1, D, H, W]
            image_in = image[None, None, ...]
        elif image.ndim == 4:
            # [C, D, H, W] -> [1, C, D, H, W]
            image_in = image[None, ...]
        elif image.ndim == 5:
            # [B, C, D, H, W]
            image_in = image
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")

        # =========================
        # label 统一转成 [B, C, D, H, W]
        # =========================
        if label.ndim == 3:
            # [D, H, W] -> [1, 1, D, H, W]
            label_in = label[None, None, ...]
        elif label.ndim == 4:
            # [1, D, H, W] 或 [C, D, H, W] -> [1, C, D, H, W]
            label_in = label[None, ...]
        elif label.ndim == 5:
            # [B, C, D, H, W]
            label_in = label
        else:
            raise ValueError(f"Unsupported label shape: {label.shape}")

        image_in, label_in = augment_scale(
            image_in,
            label_in,
            patch_size=image_in.shape[2:5],
            scale=self.scale,
            order_seg=0,   # label 建议最近邻插值
        )

        # =========================
        # 恢复 image 原始维度
        # =========================
        if image_ndim == 3:
            # [1, 1, D, H, W] -> [D, H, W]
            image_out = image_in[0, 0]
        elif image_ndim == 4:
            # [1, C, D, H, W] -> [C, D, H, W]
            image_out = image_in[0]
        else:
            # [B, C, D, H, W]
            image_out = image_in

        # =========================
        # 恢复 label 原始维度
        # =========================
        if label_ndim == 3:
            # [1, 1, D, H, W] -> [D, H, W]
            label_out = label_in[0, 0]
        elif label_ndim == 4:
            # [1, C, D, H, W] -> [C, D, H, W]
            label_out = label_in[0]
        else:
            # [B, C, D, H, W]
            label_out = label_in

        label_unique_after = np.unique(label_out)

        if self.check_label_unique:
            before_set = set(label_unique_before.tolist())
            after_set = set(label_unique_after.tolist())

            if before_set != after_set:
                print("=" * 80)
                print("[RandomScale] Label unique changed after scale augmentation.")
                print(f"Before unique: {label_unique_before}")
                print(f"After  unique: {label_unique_after}")
                print(f"New values : {np.setdiff1d(label_unique_after, label_unique_before)}")
                print(f"Lost values: {np.setdiff1d(label_unique_before, label_unique_after)}")
                print("=" * 80)

        ret_dict[self.image_key] = image_out.copy()
        ret_dict[self.label_key] = label_out.astype(label_dtype).copy()

        return ret_dict

from batchgenerators.augmentations.color_augmentations import augment_gamma
from batchgenerators.augmentations.utils import create_zero_centered_coordinate_mesh,interpolate_img, scale_coords
class RandomGamma:
    def __init__(
        self,
        gamma_range=(0.5, 2.0),
        invert_image=False,
        per_channel=False,
        retain_stats=False,
        prob=0.5,
        image_key="image"
    ):
        self.gamma_range = gamma_range
        self.invert_image = invert_image
        self.per_channel = per_channel
        self.retain_stats = retain_stats
        self.prob = prob
        self.image_key = image_key

    def __call__(self, sample):
        ret_dict = dict(sample)

        if np.random.uniform(0, 1) >= self.prob:
            return ret_dict

        image = ret_dict[self.image_key]
        image_dtype = image.dtype

        # =========================
        # image: [D, H, W]
        # 单通道 3D 图像
        # =========================
        if image.ndim == 3:
            image_out = augment_gamma(
                image,
                gamma_range=self.gamma_range,
                invert_image=self.invert_image,
                per_channel=False,
                retain_stats=self.retain_stats
            )

        # =========================
        # image: [C, D, H, W]
        # 多通道 3D 图像
        # =========================
        elif image.ndim == 4:
            image_out = augment_gamma(
                image,
                gamma_range=self.gamma_range,
                invert_image=self.invert_image,
                per_channel=self.per_channel,
                retain_stats=self.retain_stats
            )

        # =========================
        # image: [B, C, D, H, W]
        # batch 形式
        # =========================
        elif image.ndim == 5:
            image_out = image.copy()
            for b in range(image_out.shape[0]):
                image_out[b] = augment_gamma(
                    image_out[b],
                    gamma_range=self.gamma_range,
                    invert_image=self.invert_image,
                    per_channel=self.per_channel,
                    retain_stats=self.retain_stats
                )

        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")

        ret_dict[self.image_key] = image_out.astype(image_dtype).copy()

        return ret_dict


def augment_scale(data, seg, patch_size, patch_center_dist_from_border=30,
                  scale=(0.6, 1.0), border_mode_data='constant', border_cval_data=0, order_data=3,
                  border_mode_seg='constant', border_cval_seg=0, order_seg=0, random_crop=False,
                  independent_scale_for_each_axis=False, p_independent_scale_per_axis: int = 1):
    dim = len(patch_size)
    seg_result = None
    if seg is not None:
        if dim == 2:
            seg_result = np.zeros((seg.shape[0], seg.shape[1], patch_size[0], patch_size[1]), dtype=np.float32)
        else:
            seg_result = np.zeros((seg.shape[0], seg.shape[1], patch_size[0], patch_size[1], patch_size[2]),
                                  dtype=np.float32)

    if dim == 2:
        data_result = np.zeros((data.shape[0], data.shape[1], patch_size[0], patch_size[1]), dtype=np.float32)
    else:
        data_result = np.zeros((data.shape[0], data.shape[1], patch_size[0], patch_size[1], patch_size[2]),
                               dtype=np.float32)

    if not isinstance(patch_center_dist_from_border, (list, tuple, np.ndarray)):
        patch_center_dist_from_border = dim * [patch_center_dist_from_border]

    for sample_id in range(data.shape[0]):
        coords = create_zero_centered_coordinate_mesh(patch_size)

        if independent_scale_for_each_axis and np.random.uniform() < p_independent_scale_per_axis:
            sc = []
            for _ in range(dim):
                if np.random.random() < 0.5 and scale[0] < 1:
                    sc.append(np.random.uniform(scale[0], 1))
                else:
                    sc.append(np.random.uniform(max(scale[0], 1), scale[1]))
        else:
            if np.random.random() < 0.5 and scale[0] < 1:
                sc = np.random.uniform(scale[0], 1)
            else:
                sc = np.random.uniform(max(scale[0], 1), scale[1])
        coords = scale_coords(coords, sc)

        for d in range(dim):
            ctr = data.shape[d + 2] / 2. - 0.5
            coords[d] += ctr


        for channel_id in range(data.shape[1]):
            data_result[sample_id, channel_id] = interpolate_img(data[sample_id, channel_id], coords, order_data,
                                                                 border_mode_data, cval=border_cval_data)
        if seg is not None:
            for channel_id in range(seg.shape[1]):
                seg_result[sample_id, channel_id] = interpolate_img(seg[sample_id, channel_id], coords, order_seg,
                                                                    border_mode_seg, cval=border_cval_seg,
                                                                    is_seg=True)

    return data_result, seg_result


class RandomGaussianNoise:
    def __init__(
        self,
        std=(0.0, 0.03),
        mean=0.0,
        prob=0.2,
        image_key="image",
        clip=None,
    ):
        """
        Args:
            std: 噪声标准差范围。如果是 tuple，则随机采样；如果是 float，则固定。
                 例如 std=(0.0, 0.03)
            mean: 高斯噪声均值，通常设为 0
            prob: 执行概率
            image_key: sample 中 image 的 key
            clip: 是否裁剪强度范围，例如 clip=(-1, 1) 或 clip=(0, 1)
                  如果不想裁剪，设为 None
        """
        self.std = std
        self.mean = mean
        self.prob = prob
        self.image_key = image_key
        self.clip = clip

    def __call__(self, sample):
        ret_dict = dict(sample)

        if random.random() >= self.prob:
            return ret_dict

        image = ret_dict[self.image_key].astype(np.float32)

        if isinstance(self.std, (tuple, list)):
            noise_std = random.uniform(self.std[0], self.std[1])
        else:
            noise_std = float(self.std)

        noise = np.random.normal(
            loc=self.mean,
            scale=noise_std,
            size=image.shape
        ).astype(np.float32)

        image = image + noise

        if self.clip is not None:
            image = np.clip(image, self.clip[0], self.clip[1])

        ret_dict[self.image_key] = image.copy()
        return ret_dict