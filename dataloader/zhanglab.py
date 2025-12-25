import torch
from torch.utils.data import Dataset
from PIL import Image
from loguru import logger
import os
import glob
from util.transform import get_transforms


class ZhangLab(torch.utils.data.Dataset):
    def __init__(self, root_dir, transforms=None, train_mode=True):

        self.data = []
        self.root = os.path.join(root_dir, "train" if train_mode else "test")
        self.train_mode = train_mode
        self.transform = get_transforms(transforms)
        self.load_data()

    def load_data(self):
        normal_path = os.path.join(self.root, 'NORMAL', '*.jpeg')
        normal_files = glob.glob(normal_path)
        self.data = [(f, 0) for f in normal_files]
        if not self.train_mode:
            pneumonia_path = os.path.join(self.root, 'PNEUMONIA', '*.jpeg')
            pneumonia_files = glob.glob(pneumonia_path)
            self.data += [(f, 1) for f in pneumonia_files]
        logger.info(f"Found {len(self.data)} images in {self.root}")


    def __getitem__(self, index):
        img_path, label = self.data[index]
        img = Image.open(img_path).convert("L")
        img = self.transform(img)
        label = torch.tensor(label, dtype=torch.int)
        return img, label, index

    def __len__(self):
        return len(self.data)