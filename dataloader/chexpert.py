import torch
from torch.utils.data import Dataset
from PIL import Image
import os
import glob
from torchvision import transforms


class CheXpert(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None, train_mode=True):

        self.data = []
        self.root = os.path.join(root_dir, "train" if train_mode else "test")
        self.train_mode = train_mode
        self.transform = transform
        self.load_data()

    def load_data(self):
        normal_path = os.path.join(self.root, 'NORMAL', '*.jpg')
        pneumonia_path = os.path.join(self.root, 'PNEUMONIA', '*.jpg')
        normal_files = glob.glob(normal_path)
        pneumonia_files = glob.glob(pneumonia_path)
        self.data = [(f, 0) for f in normal_files] + [(f, 1) for f in pneumonia_files]
        print("Total number of images: ", len(self.data))

    def __getitem__(self, index):
        img_path, label = self.data[index]
        img = Image.open(img_path).convert("RGB")
        if not self.transform:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor()
            ])
        img = self.transform(img)
        label = torch.tensor(label, dtype=torch.int)
        return img, label, index

    def __len__(self):
        return len(self.data)