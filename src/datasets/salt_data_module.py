from typing import Any, Dict, List, Optional, Type, Sequence
from pathlib import Path
import csv
import torch
from torch.nn import functional as F
from torch.utils.data import random_split
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm
from skimage import io
import pandas as pd
from skimage.morphology import convex_hull_image
from sklearn.model_selection import train_test_split
import torchvision.transforms as T
from src.transforms.unet_transforms import *
from .salt_dataset import SaltDataset
import pytorch_lightning as pl
import os
import numpy as np

# Clean evaluation protocol (opt-in, SALT_SPLIT=clean or split_protocol='clean'): the 4000
# labelled TGS images split into four disjoint parts, stratified by salt-coverage class
# (0, (0, 0.1], (0.1, 0.5], > 0.5), with a seed of its own (the default split uses 42).
CLEAN_SPLIT = {'seed': 20261112,
               'sizes': {'train': 3000, 'model_selection': 300, 'calibration': 300, 'test': 400}}


class SaltDataModule(pl.LightningDataModule):
    orig_img_size = 101
    img_size = 128
    mean = [0.485, 0.456, 0.406] 
    std = [0.229, 0.224, 0.225]
    def __init__(self
        , data_dir: str = "path/to/dir"
        , splits: Sequence = [.8, .1, .1]
        , stratify: str = None
        , batch_size: int = 32
        , dtm_mode: str = 'interior'
        , shuffle_train: bool = False
        , coherent_noise_aug: float = 0.0
        , split_protocol: Optional[str] = None):
        # dtm_mode / shuffle_train default to the legacy behaviour; v2 training sets
        # dtm_mode='signed' and shuffle_train=True.
        # split_protocol: None -> environment variable SALT_SPLIT, else 'default'.
        #   'default'  the legacy split (random_state=42, `splits`), used by every existing result
        #   'clean'    four disjoint parts, see CLEAN_SPLIT below; datasets = [train,
        #              model_selection, test, calibration], so the validation loader (early
        #              stopping / checkpointing) is the model-selection part and the test loader
        #              is the test part; the calibration part is exposed as calib_dataloader().
        super().__init__()
        if split_protocol is None:
            split_protocol = os.environ.get('SALT_SPLIT', 'default') or 'default'
        if split_protocol not in ('default', 'clean'):
            raise ValueError(f'unknown split_protocol {split_protocol!r}')
        self.split_protocol = split_protocol
        self.dtm_mode = dtm_mode
        self.shuffle_train = shuffle_train
        # probability of applying CoherentNoise to a training image (0 = off, legacy)
        self.coherent_noise_aug = coherent_noise_aug
        self.data_dir = data_dir
        self.splits = splits
        self.stratify = stratify
        self.batch_size = batch_size
        #
        self._load_data()
        self._setup_transforms()

    def _setup_transforms(self):
        padding = compute_padding(self.orig_img_size, self.orig_img_size, self.img_size)
        geometric_transform_prob = 0.5 * 0.25
        geometric_transform = T.Compose([T.RandomApply([CropAndRescale(max_scale=0.2)], p=geometric_transform_prob),
                                    T.RandomApply([HorizontalShear(max_scale=0.07)], p=geometric_transform_prob),
                                    T.RandomApply([Rotation(max_angle=15)], p=geometric_transform_prob),
                                    T.RandomApply([ElasticDeformation(max_distort=0.15)], p=geometric_transform_prob)])
        brightness_transform_prob = 0.5 * 0.33
        brightness_transform = T.Compose([T.RandomApply([BrightnessShift(max_value=0.1)], p=brightness_transform_prob),
                                        T.RandomApply([BrightnessScaling(max_value=0.08)], p=brightness_transform_prob),
                                        T.RandomApply([GammaChange(max_value=0.08)], p=brightness_transform_prob)])
        self.train_transform = T.Compose([PrepareImageAndMask(),
                                T.RandomApply([Cutout(1, 30)], p=0.0),
                                T.RandomApply([HorizontalFlip()]),
                                geometric_transform,
                                brightness_transform,
                                ResizeToNxN(self.img_size),
                                T.RandomApply([CoherentNoise()], p=self.coherent_noise_aug),
                                HWCtoCHW(),CHWNormalize(self.mean,self.std)])
        self.valid_transform = T.Compose([PrepareImageAndMask(),
                                ResizeToNxN(self.img_size),HWCtoCHW(),CHWNormalize(self.mean,self.std)])

    def _load_data(self):
        train_csv = Path(self.data_dir)/'train.csv'
        depths_csv = Path(self.data_dir)/'depths.csv'
        lines = []
        depths = pd.read_csv(depths_csv)
        with open(train_csv) as f:
            reader = csv.reader(f)
            for row in reader:
                image = '{0}.png'.format(row[0])
                img_path = Path(self.data_dir)/'train'/'images'/image
                mask_path = Path(self.data_dir)/'train'/'masks'/image
                qstr="id=='%s'"%row[0]
                z=0
                depth=depths.query(qstr)
                if not depth.empty:
                    z = int(depth['z'].iloc[0])
                lines.append([img_path,mask_path,z])
            lines.pop(0) #head line
        #load images and masks
        all_data = []
        pbar = tqdm(lines, desc="Load datasets", total=len(lines), unit="images")
        for item in pbar:
            img = io.imread(item[0])
            mask = io.imread(item[1], as_gray=True) #self._rle2mask(self.data[idx][1])
            mask[mask>0]=255
            data = {'input':img,'mask':mask,'z':item[2]}
            all_data.append(data)
        self.image_ids = [Path(item[0]).stem for item in lines]
        if self.split_protocol == 'clean':
            self._clean_split(all_data)
            return
        # split
        stratify=None
        if self.stratify == 'coverage':
            stratify = list(map(self.cov_to_class,all_data))
        elif self.stratify=='shape':
            stratify = list(map(self.shape_to_class,all_data))
        elif self.stratify=='depth':
            stratify = list(map(self.depth_to_class,all_data))
        # lengths=len(all_data)*np.array(self.splits)
        train_size = float(self.splits[0])
        test_size = float(self.splits[1])
        if len(self.splits) > 2:
            test_size=float(self.splits[2])
        train_ds,test_ds = train_test_split(
            all_data, test_size=test_size,random_state=42,stratify=stratify)
        self.datasets=[train_ds, test_ds]

        if len(self.splits) > 2:
            valid_size = float(self.splits[1])
            train_ds,valid_ds = train_test_split(
                train_ds, test_size=valid_size,random_state=42,stratify=stratify)
            self.datasets=[train_ds, valid_ds, test_ds]
    @staticmethod
    def clean_coverage_class(mask):
        """Coverage class for the clean split: 0 empty, 1 (0, 0.1], 2 (0.1, 0.5], 3 > 0.5."""
        cov = float((np.asarray(mask) > 0).mean())
        return 0 if cov == 0 else (1 if cov <= 0.1 else (2 if cov <= 0.5 else 3))

    def _clean_split(self, all_data):
        """Disjoint train / model-selection / calibration / test parts, stratified by coverage class."""
        sizes, seed = CLEAN_SPLIT['sizes'], CLEAN_SPLIT['seed']
        if len(all_data) != sum(sizes.values()):
            raise ValueError(f"clean split expects {sum(sizes.values())} images, found {len(all_data)}")
        idx = np.arange(len(all_data))
        cls = np.array([self.clean_coverage_class(d['mask']) for d in all_data])
        rest, test = train_test_split(idx, test_size=sizes['test'], random_state=seed, stratify=cls)
        rest, calib = train_test_split(rest, test_size=sizes['calibration'], random_state=seed, stratify=cls[rest])
        train, sel = train_test_split(rest, test_size=sizes['model_selection'], random_state=seed,
                                      stratify=cls[rest])
        parts = {'train': train, 'model_selection': sel, 'calibration': calib, 'test': test}
        self.split_indices = {k: np.sort(v) for k, v in parts.items()}
        self.split_coverage_counts = {k: np.bincount(cls[v], minlength=4).tolist() for k, v in parts.items()}
        pick = lambda k: [all_data[i] for i in self.split_indices[k]]
        self.datasets = [pick('train'), pick('model_selection'), pick('test'), pick('calibration')]

    def depth_to_class(self, val):
        dc = val['z']/100
        for i in range(0,11):
            if dc <= i :
                return i
    def cov_to_class(self,val):
        cov = np.sum(val['mask']/255)/(self.orig_img_size*self.orig_img_size)
        for i in range(0, 11):
            if cov * 10 <= i :
                return i
    def shape_to_class(self, val):
        sc = self.shape_complexity(val['mask']/255)
        for i in range(0,11):
            if sc * 10 <= i :
                return i
    def shape_complexity(self,mask):
        mask=mask.astype(bool)
        chull = convex_hull_image(mask)
        mask_v=sum(sum(mask))
        chull_v=sum(sum(chull))
        if chull_v==0:
            v=1
        else:
            v=mask_v/chull_v
        return 1-v    
    def setup(self, stage: Optional[str] = None):
        if stage == "fit" or stage is None:
            self.train_dataset = SaltDataset(
                self.datasets[0], self.orig_img_size, self.orig_img_size, self.train_transform, self.dtm_mode)
            self.valid_dataset = SaltDataset(
                self.datasets[1], self.orig_img_size, self.orig_img_size, self.valid_transform, self.dtm_mode)
            if self.split_protocol == 'clean':
                self.calib_dataset = SaltDataset(
                    self.datasets[3], self.orig_img_size, self.orig_img_size, self.valid_transform, self.dtm_mode)
        if stage == "test":
            i = 2 if len(self.splits) > 2 else 1
            self.test_dataset = SaltDataset(
                self.datasets[i], self.orig_img_size, self.orig_img_size, self.valid_transform, self.dtm_mode)

    def train_dataloader(self, num_workers: int = 0):
        # num_workers=0 for Windows compatibility (avoids OpenBLAS OOM with multiprocessing)
        # Set to 4+ on Linux/RTX 4000 Ada for faster data loading
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=self.shuffle_train,
                          num_workers=num_workers, pin_memory=True)

    def val_dataloader(self, num_workers: int = 0):
        return DataLoader(self.valid_dataset, batch_size=self.batch_size, num_workers=num_workers, pin_memory=True)

    def test_dataloader(self, num_workers: int = 0):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=num_workers, pin_memory=True)

    def calib_dataloader(self, num_workers: int = 0):
        """Calibration part of the clean split (thresholds and monitor reference only)."""
        if self.split_protocol != 'clean':
            raise RuntimeError('calib_dataloader exists only for the clean split')
        return DataLoader(self.calib_dataset, batch_size=self.batch_size, num_workers=num_workers, pin_memory=True)

    def teardown(self, stage: str):
        pass
