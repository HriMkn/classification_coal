import torch
from torch import nn
from torchsummary import summary
import torch.nn.functional as F


# 定义残差块
class residual(nn.Module):
    def __init__(self,input,num,use_1conv=False,strides=1):
        super().__init__()
        self.Relu = nn.ReLU()
        self.conv1 = nn.Conv2d(in_channels=input,out_channels=num,kernel_size=3,stride=strides,padding=1)
        self.conv2 = nn.Conv2d(in_channels=num,out_channels=num,kernel_size=3,padding=1)
        self.bn1 = nn.BatchNorm2d(num)
        self.bn2 = nn.BatchNorm2d(num)
        if use_1conv:
            self.conv3 = nn.Conv2d(in_channels=input,out_channels=num,kernel_size=1,stride=strides)
        else:
            self.conv3 = None

    def forward(self,x):
        y = self.Relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))

        if self.conv3:
            x = self.conv3(x)

        return self.Relu(x+y)

class ResNet(nn.Module):
    def __init__(self,residual):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        self.b2 = nn.Sequential(
            residual(64,64),
            residual(64,64),
            residual(64,128,True,2),
            residual(128,128),
            residual(128,256,True,2),
            residual(256, 256),
            residual(256, 512, True, 2),
            residual(512, 512))

        self.b3 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Linear(512,4))

    def forward(self,x):
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        return x




if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(residual).to(device)
    print(summary(model,(3,224,224)))
