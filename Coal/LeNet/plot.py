from torchvision.datasets import FashionMNIST #导入数据集
from torchvision import transforms #用于处理数据集
import numpy
import torch.utils.data as Data #用于数据处理
import matplotlib.pyplot as plt

if __name__ =="__main__":
    train_data = FashionMNIST(root='./data',
                              train=True,
                              transform=transforms.Compose([transforms.Resize(size=224),transforms.ToTensor()]),
                              download=True)

    train_loader = Data.DataLoader(dataset=train_data,
                                   batch_size=64,
                                   shuffle=True,
                                   num_workers=0)

    # 获得一个Batch的数据并可视化
    for step, (b_x,b_y) in enumerate(train_loader):
        if step > 0:
            break
    batch_x = b_x.squeeze().numpy() # 将四维张量移除第一维，转换成numpy数组
    batch_y = b_y.numpy() # 将张量转换成Numpy数组
    class_label = train_data.classes # 训练集的标签
    plt.figure(figsize=(12,5))
    for ii in numpy.arange(len(batch_y)):
        plt.subplot(4,16,ii+1)
        plt.imshow(batch_x[ii,:,:],cmap=plt.cm.gray)
        plt.title(class_label[batch_y[ii]],size=10)
        plt.axis("off")
        plt.subplots_adjust(wspace=0.05)

    plt.show()


