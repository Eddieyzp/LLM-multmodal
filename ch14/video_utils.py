import cv2
import numpy as np
from torchvision import transforms

trans = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((112, 112)),
    transforms.RandomHorizontalFlip(p=0.5),
    # 用于对图像进行随机的仿射变换, degrees 为旋转角度, translate 为水平和垂直平移的最大绝对分数
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
])

def get_frames(video_path, n_frames=96,resize = 112):
    frames = []
    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret or n_frames <= 0:
            break

        # 在这里可以对frame进行处理，比如显示或保存
        # 例如，显示当前帧
        frame = cv2.resize(frame, (resize, resize)) / 255.

        frames.append(frame)
        n_frames -= 1

    return frames



def get_video_length(video_path):
    cap = cv2.VideoCapture(video_path)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return length

import random
def get_random_frames(video_path, n_frames=96, resize=112):
    # 首先获取视频的总帧数
    total_frames = get_video_length(video_path)

    # 确保请求的帧数不超过视频的总帧数
    n_frames = min(n_frames, total_frames)

    # 随机选择一个起始帧
    start_frame = random.randint(0, total_frames - n_frames)

    # 初始化帧列表和VideoCapture对象
    frames = []
    cap = cv2.VideoCapture(video_path)

    # 设置视频捕获到起始帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # 捕获指定数量的帧
    for _ in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break  # 如果读取失败，则退出循环

        # 对帧进行处理，比如调整大小和归一化
        frame = cv2.resize(frame, (resize, resize)) / 255.

        # 将NumPy数组转换为PIL图像，应用变换
        #pil_frame = trans(frame)
        #frame = np.array(pil_frame)

        # 将处理后的帧添加到列表中
        frames.append(frame)

    # 释放VideoCapture对象
    cap.release()

    # 返回捕获的帧列表
    return frames


def pad_frames(frames, n_frames = 96):
    """
    Pad or cut the list of frames to match the specified number of frames.

    :param frames: List of frames read from the video.
    :param n_frames: Target number of frames.
    :return: Padded or cut list of frames.
    """
    if len(frames) == n_frames:
        # No need to pad or cut if the number of frames already matches.
        return frames
    elif len(frames) < n_frames:
        # Pad frames by repeating the last frame until we reach n_frames.
        while len(frames) < n_frames:
            frames.append(frames[-1])
        return frames
    else:
        # Cut frames by selecting n_frames evenly spaced frames from the list.
        return [frames[i] for i in np.linspace(0, len(frames) - 1, n_frames, dtype=int)]




