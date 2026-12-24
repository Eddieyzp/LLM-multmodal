import os,glob
from tqdm import tqdm
import numpy as np
import einops
import torch
import os
import glob
import os
import cv2
import numpy as np
import video_utils
from torch import nn
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
from torchvision.models import video
from torch.utils.data import Dataset, DataLoader

import video_utils

categories_list = ['brush_hair',"climb","dribble","drink","laugh","pour","ride_horse"
    ,"run","shake_hands","shoot_bow","sit","smoke","swing_baseball","talk","turn","walk"]

avi_files_list = []
label_list = []
for category in categories_list:

    file_paths = "./dataset/" + category
    # 使用glob模块查找所有以.avi结尾的文件
    avi_files = glob.glob(os.path.join(file_paths, '*.avi'))
    avi_files_list += (avi_files)

    category_id = categories_list.index(category)
    label_list += [category_id] * len(avi_files)

np.random.seed(29);np.random.shuffle(avi_files_list)
np.random.seed(29);np.random.shuffle(label_list)

from sklearn.model_selection import train_test_split
# 拆分数据集为训练集和测试集，例如使用 80% 的数据作为训练集，20% 的数据作为测试集
avi_files_train, avi_files_test, label_train, label_test = train_test_split(avi_files_list, label_list, test_size=0.05, random_state=929)

class TrainDataset(Dataset):
    def __init__(self, avi_files_list = avi_files_train,label_list = label_train):

        self.avi_files_list = avi_files_list
        self.label_list = label_list

    def __len__(self):
        return len(self.label_list)

    def __getitem__(self, idx):

        avi_file = self.avi_files_list[idx]

        #frames = video_utils.get_frames(avi_file, n_frames=48)
        frames = video_utils.get_random_frames(avi_file, n_frames=48)
        frames = video_utils.pad_frames(frames,n_frames=48)
        frames = np.array(frames,dtype=np.float32)

        label = self.label_list[idx]

        return torch.from_numpy(frames), torch.tensor(label).long()

class TestDataset(Dataset):
    def __init__(self, avi_files_list = avi_files_test,label_list = label_test):

        self.avi_files_list = avi_files_list
        self.label_list = label_list

    def __len__(self):
        return len(self.label_list)

    def __getitem__(self, idx):

        avi_file = self.avi_files_list[idx]

        #frames = video_utils.get_frames(avi_file, n_frames=48)
        frames = video_utils.get_frames(avi_file, n_frames=48)
        frames = video_utils.pad_frames(frames,n_frames=48)
        frames = np.array(frames,dtype=np.float32)

        label = self.label_list[idx]

        return torch.from_numpy(frames), torch.tensor(label).long()

if __name__ == '__main__':
    video_dataset = TrainDataset()
    frames,label = video_dataset.__getitem__(29)
    print(frames.shape)
    print(label)

