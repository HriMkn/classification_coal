import copy
import time

from torchvision.datasets import FashionMNIST #导入数据集
from torchvision import transforms #用于处理数据集
import numpy as np
import torch.utils.data as Data #用于数据处理
import matplotlib.pyplot as plt
from model import ResNet
from model import residual
import torch
from torchvision.datasets import ImageFolder
from GoogLeNet.model import GoogLeNet,inception
from MobileNet_v3.model import MobileNet_v3_large
import torch.nn as nn
import pandas as pd


def test_data_process():
    ROOT_TEST = r'D:/Coal/WANGJIALING/image_classification/test'
    # 数据集归一化,方差和均值由mean_std.py脚本计算得出
    normalize = transforms.Normalize([0.086, 0.087, 0.074],
                                     [0.012, 0.011, 0.009])
    # 定义数据集处理方法,将需要进入分类的图片分辨率转化成224x224大小,以及转化成tensor格式
    trans = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])

    # 加载数据集,根据文件夹的命名自动给图片分配标签
    test_data = ImageFolder(ROOT_TEST, transform=trans)


    test_dataloader = Data.DataLoader(dataset=test_data,
                                       batch_size=1,
                                       shuffle=True,
                                       num_workers=0)
    return test_dataloader

def test_model_process(model,test_dataloader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # 初始化参数
    test_corrects = 0.0
    test_num = 0
    #只进行前向传播，不计算梯度，从而节省内存，加快运行速度
    with torch.no_grad():
        for test_data_x,test_data_y in test_dataloader:
            # 将特征放入到测试设备中
            test_data_x = test_data_x.to(device)
            # 将标签放入到测试设备中
            test_data_y = test_data_y.to(device)
            # 设置模式为验证模式
            model.eval()
            # 前向传播的过程，输入测试集数据，输出为每个样本的预测
            output = model(test_data_x)
            pre_lab = torch.argmax(output,dim=1)
            # 预测正确则准确度+1
            test_corrects += torch.sum(pre_lab == test_data_y.data)
            # 将所有的测试样本进行累加
            test_num += test_data_x.size(0)
    #计算测试准确率
    test_acc = test_corrects.double().item()/test_num
    print(f"测试的准确率为{test_acc}")

def test_model_process_vision(model,test_dataloader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    _class = FashionMNIST.classes

    # 初始化参数
    test_corrects = 0.0
    test_num = 0
    #只进行前向传播，不计算梯度，从而节省内存，加快运行速度
    with torch.no_grad():
        for test_data_x,test_data_y in test_dataloader:
            # 将特征放入到测试设备中
            test_data_x = test_data_x.to(device)
            # 将标签放入到测试设备中
            test_data_y = test_data_y.to(device)
            # 设置模式为验证模式
            model.eval()
            # 前向传播的过程，输入测试集数据，输出为每个样本的预测
            output = model(test_data_x)
            pre_lab = torch.argmax(output,dim=1)
            result = pre_lab.item()
            label = test_data_y.item()
            print(f"预测值:{_class[result]}-----真实值{_class[label]}")


if __name__ == '__main__':
    model = GoogLeNet(inception)
    test = test_data_process()
    model.load_state_dict(torch.load('D:/Coal/GoogLeNet_result/GoogLeNet_100.pth'))
    test_model_process(model,test)
    # test_model_process_vision(model,test)
