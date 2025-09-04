import copy
import time
from torchvision.datasets import  ImageFolder
from torchvision.datasets import FashionMNIST #导入数据集
from torchvision import transforms #用于处理数据集
import numpy as np
import torch.utils.data as Data #用于数据处理
import matplotlib.pyplot as plt
from GoogLeNet.model import GoogLeNet,inception
from LeNet.model import LeNet
from AlexNet.model import AlexNet
from ResNet.model import ResNet
import torch
import torch.nn as nn
import pandas as pd


def test_data_process():
    # 定义要训练的数据集的路径
    ROOT_TEST = "WANGJIALING/image_classification/test"
    # 数据集归一化,方差和均值由mean_std.py脚本计算得出
    # normalize1 = transforms.Normalize([0.08369913,0.08502166,0.07222842], [0.01100032,0.01094167,0.00810903])

    # 定义数据集处理方法
    trans1 = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    # 加载数据集
    test_data = ImageFolder(ROOT_TEST, transform=trans1)

    test_dataloader = Data.DataLoader(dataset=test_data,
                                       batch_size=1,
                                       shuffle=False,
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
    return test_acc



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
    model = AlexNet()
    test = test_data_process()
    model.load_state_dict(torch.load('best_model.pth'))
    ret = test_model_process(model,test)
    f = open("result.txt",'a')
    f.write(f"训练模型:VGG16,训练次数:10,测试的准确率:{ret}\n")
    f.close()
