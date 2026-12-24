import numpy as np
import librosa as lb
import soundfile as sf
import pandas as pd
import cv2
import os
from pathlib import Path
import re
import librosa as lb
import librosa.display as lbd
import torch
from  torch.utils.data import Dataset, DataLoader

from soundfile import SoundFile

# 这个是获取原始的语音文件的采样率，帧数
def get_audio_info(filepath):
    with SoundFile(filepath) as f:
        sr = f.samplerate
        frames = f.frames
        duration = float(frames) / sr
    # 这里返回的依次是 整个文件的总帧数、采样率以及持续时间
    # 采样率实际上就是一秒有多少帧
    return {"frames": frames, "sr": sr, "duration": duration}



# 计算梅尔频率图
def compute_melspec(y, sr, n_mels, fmin, fmax):
    """
    :param y:传入的音频序列，每帧的采样
    :param sr: 采样率
    :param n_mels: 梅尔滤波器的频率倒谱系数
    :param fmin: 短时傅里叶变换(STFT)的分析范围 min
    :param fmax: 短时傅里叶变换(STFT)的分析范围 max
    :return:
    """
    # 计算Mel频谱图的函数
    melspec = lb.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmin=fmin, fmax=fmax)  # (128, 1024) 这个是输出一个声音的频谱矩阵
    # 是Python中用于将音频信号的功率值转换为分贝(dB)值的函数
    melspec = lb.power_to_db(melspec).astype(np.float32)

    # 计算MFCC
    mfccs = lb.feature.mfcc(S=melspec)

    return melspec,mfccs


# 对输入的频谱矩阵进行正则化处理
def mono_to_color(X, eps=1e-6, mean=None, std=None):
    mean = mean or X.mean()
    std = std or X.std()
    X = (X - mean) / (std + eps)

    _min, _max = X.min(), X.max()

    if (_max - _min) > eps:
        V = np.clip(X, _min, _max)
        V = 255. * (V - _min) / (_max - _min)
        V = V.astype(np.uint8)
    else:
        V = np.zeros_like(X, dtype=np.uint8)
    return V

# 这里就是一个对单独序列的cut或者pad的操作
# 这里输入的y是一个一维的序列,将输入的一维序列y拉伸或者裁剪到一个length长度
def crop_or_pad(y, length, is_train=True, start=None):
    if len(y) < length:
        y = np.concatenate([y, np.zeros(length - len(y))])

        n_repeats = length // len(y)
        epsilon = length % len(y)
        y = np.concatenate([y] * n_repeats + [y[:epsilon]])

    elif len(y) > length:
        if not is_train:
            start = start or 0
        else:
            start = start or np.random.randint(len(y) - length)

        y = y[start:start + length]
    return y

import os
# 这个是列出所有目录下文件夹的函数
def list_folders(path):
    """
    列出指定路径下的所有文件夹名
    """
    folders = []
    for root, dirs, files in os.walk(path):
        for dir in dirs:
            folders.append(os.path.join(root, dir))
    return folders

def list_files(path):
    files = []
    for item in os.listdir(path):
        file = os.path.join(path, item)
        if os.path.isfile(file):
            files.append(file)
    return files

def audio_to_image(audio, sr, n_mels, fmin, fmax):
    melspec,mfccs = compute_melspec(audio, sr, n_mels, fmin, fmax)    #(128, 688)
    melspec = mono_to_color(melspec)
    mfccs = mono_to_color(mfccs)
    spec = np.concatenate((melspec, mfccs), axis=0)
    return spec



