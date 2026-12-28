import json
import os
import random

import numpy as np
import torch
from PIL import Image
from PIL import ImageFilter
from torch.utils.data import DataLoader
from torchvision import transforms
# from eva_clip.factory import get_tokenizer

from misc.caption_dataset import ps_train_dataset, ps_eval_dataset
from misc.split_guard import DevDecideGuardError, SplitIDGuardError, check_annotation_file
from misc.utils import is_using_distributed


def get_self_supervised_augmentation(img_size):
    class GaussianBlur(object):
        """Gaussian blur augmentation in SimCLR https://arxiv.org/abs/2002.05709"""

        def __init__(self, sigma=[.1, 2.]):
            self.sigma = sigma

        def __call__(self, x):
            sigma = random.uniform(self.sigma[0], self.sigma[1])
            x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
            return x

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    aug = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.2, 1.), antialias=True),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)  # not strengthened
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([GaussianBlur([.1, 2.])], p=0.5),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ])
    return aug


def pil_loader(path):
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


class cuhkpedes_eval(torch.utils.data.Dataset):
    def __init__(self, ann_file, transform, image_root):
        self.ann = json.load(open(ann_file, 'r'))
        self.transform = transform
        self.image_root = image_root

        self.text = []
        self.image = []
        self.txt2img = {}
        self.img2txt = {}
        self.pid2txt, self.pid2img = {}, {}
        self.txt_ids, self.img_ids = [], []

        txt_id = 0
        for img_id, ann in enumerate(self.ann):
            self.image.append(ann['image'])
            if ann['image_id'] not in self.pid2txt.keys():
                self.pid2txt[ann['image_id']] = []
                self.pid2img[ann['image_id']] = []
            self.pid2img[ann['image_id']].append(img_id)
            self.img_ids.append(ann['image_id'])
            for i, caption in enumerate(ann['caption']):
                self.text.append(caption)
                self.pid2txt[ann['image_id']].append(txt_id)
                self.txt_ids.append(ann['image_id'])
                txt_id += 1

        for tid in range(len(self.text)):
            self.txt2img[tid] = self.pid2img[self.txt_ids[tid]]
        for iid in range(len(self.image)):
            self.img2txt[iid] = self.pid2txt[self.img_ids[iid]]

    def __len__(self):
        return len(self.image)

    def __getitem__(self, index):
        image_path = os.path.join(self.image_root, self.ann[index]['image'])
        image = Image.open(image_path)
        image = self.transform(image)

        return image, index


def _resolve_optional_anno(config, key):
    val = getattr(config, key, None)
    if val is None and hasattr(config, 'data'):
        val = getattr(config.data, key, None)
    if val in (None, ''):
        return None
    return str(val)


def build_pedes_data(
    config,
    *,
    eval_only=None,
    allow_test_sanity=None,
    allow_dev_decide=None,
    final_full_train=None,
    split_ids_path=None,
    split_ids_info=None,
    logger=None,
):
    if eval_only is None:
        eval_only = bool(getattr(config, '_runtime_eval_only', False))
    if allow_test_sanity is None:
        allow_test_sanity = bool(getattr(config, '_runtime_allow_test_sanity', False))
    if allow_dev_decide is None:
        allow_dev_decide = bool(getattr(config, '_runtime_allow_dev_decide', False))
    if final_full_train is None:
        final_full_train = bool(getattr(config, '_runtime_final_full_train', False))
    if split_ids_path is None:
        split_ids_path = getattr(config, '_runtime_split_ids_path', None)
    if split_ids_info is None:
        split_ids_info = getattr(config, '_runtime_split_ids_info', None)
    if logger is None:
        logger = getattr(config, '_runtime_logger', None)
    size = config.experiment.input_resolution
    if isinstance(size, int):
        size = (size, size)

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    val_transform = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        normalize
    ])

    rand_from = [
        transforms.ColorJitter(.1, .1, .1, 0),
        transforms.RandomRotation(15),
        transforms.RandomResizedCrop(size, (0.9, 1.0), antialias=True),
        transforms.RandomGrayscale(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomErasing(scale=(0.10, 0.20)),
    ]
    aug = Choose(rand_from, size)

    train_anno = _resolve_optional_anno(config, 'train_anno_file') or os.path.join(
        config.anno_dir, 'train_reid.json'
    )
    dev_tune_anno = _resolve_optional_anno(config, 'dev_tune_anno_file')
    dev_decide_anno = _resolve_optional_anno(config, 'dev_decide_anno_file')
    eval_anno = _resolve_optional_anno(config, 'eval_anno_file')

    if not eval_only and dev_decide_anno is not None:
        raise DevDecideGuardError(
            f"BLOCKED: --dev_decide_anno_file ({dev_decide_anno}) is strictly forbidden "
            "during training. Training may ONLY evaluate dev-tune; evaluate dev-decide "
            "via standalone --eval_only with --locked_config."
        )
    if final_full_train and (dev_tune_anno is not None or dev_decide_anno is not None):
        raise DevDecideGuardError(
            "BLOCKED: --final_full_train forbids passing dev_tune_anno_file or dev_decide_anno_file."
        )
    if not eval_only and not final_full_train and dev_tune_anno is None:
        raise SplitIDGuardError(
            "BLOCKED: normal training requires --dev_tune_anno_file (or config.dev_tune_anno_file); "
            "silently skipping validation or falling back to test_reid.json is forbidden. "
            "Pass --final_full_train only for post-lock full training on official train_reid.json."
        )

    split_hashes = {}
    train_sha, _ = check_annotation_file(
        train_anno,
        role='train',
        eval_only=eval_only,
        allow_test_sanity=allow_test_sanity,
        allow_dev_decide=False,
        final_full_train=final_full_train,
        split_ids_path=split_ids_path,
        split_ids_info=split_ids_info,
        logger=logger,
    )
    split_hashes['train'] = {'path': os.path.abspath(train_anno), 'sha256': train_sha}

    train_dataset = ps_train_dataset(
        config.anno_dir,
        config.image_dir,
        aug,
        split='train',
        max_words=config.experiment.max_words,
        text_length=config.experiment.text_length,
        use_bridge=config.experiment.use_bridge,
        print_text_summary=True,
        ann_file=train_anno,
    )

    def _make_eval_loader(ann_path, role_name):
        ann_sha, is_official = check_annotation_file(
            ann_path,
            role=role_name,
            eval_only=eval_only,
            allow_test_sanity=allow_test_sanity,
            allow_dev_decide=allow_dev_decide,
            final_full_train=final_full_train,
            split_ids_path=split_ids_path,
            split_ids_info=split_ids_info,
            logger=logger,
        )
        split_hashes[role_name] = {
            'path': os.path.abspath(ann_path),
            'sha256': ann_sha,
            'is_official_test': is_official,
        }
        ds = ps_eval_dataset(
            config.anno_dir,
            config.image_dir,
            val_transform,
            split=role_name,
            max_words=config.experiment.max_words,
            text_length=config.experiment.text_length,
            ann_file=ann_path,
        )
        return DataLoader(
            dataset=ds,
            batch_size=32,
            shuffle=False,
            sampler=None,
            drop_last=False,
        )

    dev_tune_loader = (
        _make_eval_loader(dev_tune_anno, 'dev_tune')
        if (dev_tune_anno is not None and not (eval_only and (dev_decide_anno is not None or eval_anno is not None)))
        else None
    )
    dev_decide_loader = (
        _make_eval_loader(dev_decide_anno, 'dev_decide')
        if (eval_only and dev_decide_anno is not None)
        else None
    )

    if eval_anno is not None:
        test_loader = _make_eval_loader(eval_anno, 'eval')
    elif eval_only and dev_decide_loader is not None:
        test_loader = dev_decide_loader
    elif dev_tune_loader is not None and not (eval_only and allow_test_sanity):
        test_loader = dev_tune_loader
    elif final_full_train and not eval_only:
        test_loader = None
    else:
        fallback_test_anno = os.path.join(config.anno_dir, 'test_reid.json')
        test_loader = _make_eval_loader(fallback_test_anno, 'test')

    if is_using_distributed():
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    else:
        train_sampler = None

    config_data = config.data
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config_data.batch_size,
        shuffle=train_sampler is None,
        num_workers=config_data.num_workers,
        pin_memory=True,
        sampler=train_sampler,
        drop_last=True,
    )

    return {
        'train_loader': train_loader,
        'train_sampler': train_sampler,
        'test_loader': test_loader,
        'dev_tune_loader': dev_tune_loader,
        'dev_decide_loader': dev_decide_loader,
        'split_hashes': split_hashes,
    }


normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class Choose:
    def __init__(self, rand_from, size):
        self.choose_from = rand_from
        self.size = size

    def __call__(self, image):
        aug_choice = np.random.choice(self.choose_from, 2)
        return transforms.Compose([
            transforms.Resize(self.size),
            transforms.ToTensor(),
            *aug_choice,
            normalize
        ])(image)
