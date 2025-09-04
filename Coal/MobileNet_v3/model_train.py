import copy
import time

from torchvision.datasets import FashionMNIST #导入数据集
from torchvision import transforms #用于处理数据集
import numpy as np
import torch.utils.data as Data #用于数据处理
import matplotlib.pyplot as plt
from model import MobileNet_v3
from model import MobileNet_v3_small
from model import MobileNet_v3_large
import torch
import torch.nn as nn
import pandas as pd


def train_val_data_process():
    train_data = FashionMNIST(root='./data',
                              train=True,
                              transform=transforms.Compose([transforms.Resize(size=32), transforms.ToTensor()]),
                              download=True)
    train_data,val_data = Data.random_split(train_data,[round(0.8*len(train_data)),round(0.2*len(train_data))])

    train_dataloader = Data.DataLoader(dataset=train_data,
                                       batch_size=16,
                                       shuffle=True,
                                       num_workers=1)
    val_dataloader = Data.DataLoader(dataset=val_data,
                                       batch_size=16,
                                       shuffle=True,
                                       num_workers=1)
    return train_dataloader,val_dataloader

def train_model_process(model,train_dataloader,val_dataloader,epochs):
    """
    :param model:使用的网络模型
    :param train_dataloader:训练数据集
    :param val_dataloader: 验证数据集
    :param epochs:训练轮次
    :return:
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 定义优化器---优化梯度下降法，使用Adam优化器，lr为学习率
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
    # 损失函数,分类当中一般使用交叉熵损失函数
    criterion = nn.CrossEntropyLoss()
    # 将模型放入到训练设备当中
    model = model.to(device)
    # 复制当前模型的参数
    best_model_wts = copy.deepcopy(model.state_dict())

    # 初始化参数
    # 最高准确度
    best_acc = 0.0
    # 训练集损失列表
    tarin_loss_all = []
    # 验证集损失列表
    val_loss_all = []
    # 训练集准确度列表
    tarin_acc_all = []
    # 验证集准确度列表
    val_acc_all = []
    since = time.time()   # 当前时间
    for epoch in range(epochs):
        print(f"Epoch {epoch}/{epochs-1}")
        print("----------")

        # 初始化参数
        # 训练集损失函数
        train_loss = 0.0
        # 训练集准确度
        train_corrects = 0
        # 验证集损失函数
        val_loss = 0.0
        # 验证集准确度
        val_corrects = 0
        # 训练集样本数量
        train_num = 0
        # 验证集样本数量
        val_num = 0

        # 对每一个batch训练和计算
        for step,(b_x,b_y) in enumerate(train_dataloader):
            # 将特征放入到训练设备中
            b_x = b_x.to(device)
            # 将标签放入到训练设备中
            b_y = b_y.to(device)
            # 设置模型为训练模式
            model.train()

            # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
            output = model(b_x)
            # 查找每一行中最大值对应的行标
            pre_lab = torch.argmax(output,dim=1)
            # 计算每一个batch的损失函数
            loss = criterion(output,b_y)

            # 将梯度初始化为0
            optimizer.zero_grad()
            # 反向传播计算
            loss.backward()
            # 根据网络反向传播的梯度信息来更新网络的参数，以起到降低loss函数计算值的作用
            optimizer.step()
            # 对损失函数进行累加
            train_loss += loss.item() * b_x.size(0)
            # 如果预测正确，则准确度train_corrects加1
            train_corrects += torch.sum(pre_lab == b_y.data)
            # 当前用于训练的样本数量
            train_num += b_x.size(0)

        for step,(b_x,b_y) in enumerate(val_dataloader):
            # 将特征放入到验证设备中
            b_x = b_x.to(device)
            # 将标签放入到验证设备中
            b_y = b_y.to(device)
            # 设置模型为评估模式
            model.eval()

            # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
            output = model(b_x)
            # 查找每一行中最大值对应的行标
            pre_lab = torch.argmax(output,dim=1)
            # 计算每一个batch的损失函数
            loss = criterion(output,b_y)

            # 对损失函数进行累加
            val_loss += loss.item() * b_x.size(0)
            # 如果预测正确，则准确度val_corrects加1
            val_corrects += torch.sum(pre_lab == b_y.data)
            # 当前用于验证的样本数量
            val_num += b_x.size(0)

        # 计算每一次迭代的loss值和准确率
        # 计算并保存训练集的loss值
        tarin_loss_all.append(train_loss/train_num)
        # 计算并保存训练集的准确率
        tarin_acc_all.append(train_corrects.double().item() / train_num)

        # 计算并保存验证集的loss值
        val_loss_all.append(val_loss / val_num)
        # 计算并保存验证集的准确率
        val_acc_all.append(val_corrects.double().item() / val_num)

        print("{} train loss:{:.4f} train acc:{:.4f}".format(epoch,tarin_loss_all[-1],tarin_acc_all[-1]))
        print("{} val loss:{:.4f} val acc:{:.4f}".format(epoch,val_loss_all[-1],val_acc_all[-1]))

        # 寻找最高准确度的权重
        if val_acc_all[-1] > best_acc:
            # 保存当前的最高准确度
            best_acc = val_acc_all[-1]
            # 保存当前的最高准确度
            best_model_wts = copy.deepcopy(model.state_dict())

        # 训练消耗时间
        time_use = time.time() - since
        print("训练和验证消耗的时间{:.0f}m{:.0f}s".format(time_use//60,time_use%60))

    # 选择最优参数
    # 加载最高准确率下的模型参数
    torch.save(best_model_wts,'D:/Coal/MobileNet_v3/best_model.pth')

    train_process = pd.DataFrame(data={"epoch": range(epochs),
                                       "train_loss_all": tarin_loss_all,
                                       "val_loss_all": val_loss_all,
                                       "train_acc_all": tarin_acc_all,
                                       "val_acc_all": val_acc_all})

    return train_process



def matplot_acc_loss(train_process):
    """
    训练和验证结果可视化函数
    """
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(train_process["epoch"],train_process.train_loss_all,'ro-',label="train loss")
    plt.plot(train_process["epoch"],train_process.val_loss_all,'bs-',label="val loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")

    plt.subplot(1, 2, 2)
    plt.plot(train_process["epoch"], train_process.train_acc_all, 'ro-', label="train acc")
    plt.plot(train_process["epoch"], train_process.val_acc_all, 'bs-', label="val acc")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.legend()
    plt.show()

if __name__ == '__main__':
    # 将模型实例化
    l1 = MobileNet_v3_large(10)
    train,val = train_val_data_process()
    ret = train_model_process(l1,train,val,10)
    matplot_acc_loss(ret)




