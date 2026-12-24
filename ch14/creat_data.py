import os,glob
from tqdm import tqdm
import numpy as np

import video_utils

categories_list = ['brush_hair',"climb","dribble","drink","laugh","pour","ride_horse"
    ,"run","shake_hands","shoot_bow","sit","smoke","swing_baseball","talk","turn","walk"]

avi_files_list = []
label_list = []
for category in categories_list:

    file_paths = "C:/Users/xiaohua/Desktop/hmd16/" + category
    # 使用glob模块查找所有以.avi结尾的文件
    avi_files = glob.glob(os.path.join(file_paths, '*.avi'))
    avi_files_list += (avi_files)

    category_id = categories_list.index(category)
    label_list += [category_id] * len(avi_files)

np.random.seed(29);np.random.shuffle(avi_files_list)
np.random.seed(29);np.random.shuffle(label_list)

frames_list = []
for avi_file in tqdm(avi_files_list):

    frames = video_utils.get_frames(avi_file,n_frames=64)
    frames = np.array(frames)
    frames_list.append(frames)

import pickle
# 指定你想要存储列表的文件名
file_name = './dataset/frames_list.pkl'
# 使用pickle的dump函数将列表存储到文件中
with open(file_name, 'wb') as file:
    pickle.dump(frames_list, file)

# 指定你想要存储列表的文件名
file_name = './dataset/label_list.pkl'
# 使用pickle的dump函数将列表存储到文件中
with open(file_name, 'wb') as file:
    pickle.dump(label_list, file)











