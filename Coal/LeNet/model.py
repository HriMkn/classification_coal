import torch
from torch import nn
from torchsummary import summary

class LeNet(nn.Module):
    """
    搭建LeNet网络模型
    LeNet网络模型结构：输入层-卷积层-平均池化层-卷积层-平均池化层-全连接层-全连接层-全连接层
    LeNet网络中使用sigmoid函数作为激活函数，最后一层全连接层用softmax输入指定的分类数
    """
    def __init__(self):
        super().__init__()
        # 定义第一层卷积层,Conv2d()用于处理二维空间数据
        self.c1 = nn.Conv2d(in_channels=3,out_channels=6,kernel_size=5,stride=1,padding=2)
        # 定义激活函数，激活函数使用sigmoid函数
        self.sig = nn.Sigmoid()
        # 定义池化层,AvgPool2d用于处理二维空间数据
        self.p2 = nn.AvgPool2d(kernel_size=2,stride=2)
        # 定义下一个卷积层
        self.c3 = nn.Conv2d(in_channels=6,out_channels=16,kernel_size=5)
        # 定义下一个池化层
        self.p4 = nn.AvgPool2d(kernel_size=2,stride=2)

        # 卷积池化后数据先展开，定义平展层
        self.flatten = nn.Flatten()
        # 平展之后定义全连接层
        self.f5 = nn.Linear(in_features=5*5*16,out_features=120)
        self.f6 = nn.Linear(in_features=120,out_features=84)
        self.f7 = nn.Linear(in_features=84,out_features=4)

    # 前向传播
    def forward(self,x):
        x = self.sig(self.c1(x))
        x = self.p2(x)
        x = self.sig(self.c3(x))
        x = self.p4(x)
        x = self.flatten(x)
        x = self.sig(self.f5(x))
        x = self.sig(self.f6(x))
        x = self.f7(x)
        return x

if __name__ =="__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LeNet().to(device)
    print(summary(model,(1,28,28)))











