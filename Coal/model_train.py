import copy
import time

from torchvision.datasets import ImageFolder
from torchvision import transforms #用于处理数据集
import numpy as np
import torch.utils.data as Data #用于数据处理
import matplotlib.pyplot as plt
from GoogLeNet.model import GoogLeNet,inception
from LeNet.model import LeNet
from VGG16.model import VGG16
from AlexNet.model import AlexNet
from ResNet.model import ResNet,residual
from MobileNet_v3.model import MobileNet_v3_large
import torch.nn as nn
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import torch
from datetime import datetime
import os


def evaluate_model(model, dataloader, save_path=None, dataset_name="validation"):
    """
    评估模型性能并保存结果到文件

    参数:
    - model: 要评估的模型
    - dataloader: 数据加载器
    - save_path: 结果保存路径，如果为None则不保存
    - dataset_name: 数据集名称，用于文件名
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []  # 存储预测概率，用于更详细的分析

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    # 计算分类报告（包括Precision, Recall, F1-score）
    cr = classification_report(all_labels, all_preds, output_dict=True)

    # 打印结果到控制台
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds))

    # 如果提供了保存路径，则将结果保存到文件
    if save_path:
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # 获取当前时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 创建基础文件名
        base_filename = f"evaluation_{dataset_name}_{timestamp}"

        # 1. 保存混淆矩阵
        cm_df = pd.DataFrame(cm)
        cm_filename = os.path.join(save_path, f"{base_filename}_confusion_matrix.csv")
        cm_df.to_csv(cm_filename, index=True)
        print(f"Confusion matrix saved to: {cm_filename}")

        # 2. 保存分类报告
        cr_df = pd.DataFrame(cr).transpose()
        cr_filename = os.path.join(save_path, f"{base_filename}_classification_report.csv")
        cr_df.to_csv(cr_filename, index=True)
        print(f"Classification report saved to: {cr_filename}")

        # 3. 保存详细预测结果（包括真实标签、预测标签和概率）
        detailed_results = pd.DataFrame({
            'true_label': all_labels,
            'predicted_label': all_preds,
            'correct': [1 if true == pred else 0 for true, pred in zip(all_labels, all_preds)]
        })

        # 添加每个类别的概率
        for i in range(len(all_probs[0])):
            detailed_results[f'prob_class_{i}'] = [prob[i] for prob in all_probs]

        detailed_filename = os.path.join(save_path, f"{base_filename}_detailed_predictions.csv")
        detailed_results.to_csv(detailed_filename, index=False)
        print(f"Detailed predictions saved to: {detailed_filename}")

        # 4. 保存评估摘要
        summary = {
            'timestamp': timestamp,
            'dataset': dataset_name,
            'accuracy': cr['accuracy'],
            'macro_avg_precision': cr['macro avg']['precision'],
            'macro_avg_recall': cr['macro avg']['recall'],
            'macro_avg_f1': cr['macro avg']['f1-score'],
            'weighted_avg_precision': cr['weighted avg']['precision'],
            'weighted_avg_recall': cr['weighted avg']['recall'],
            'weighted_avg_f1': cr['weighted avg']['f1-score'],
            'total_samples': len(all_labels)
        }

        # 检查是否已存在摘要文件，如果存在则追加，否则创建新文件
        summary_filename = os.path.join(save_path, "evaluation_summary.csv")
        summary_df = pd.DataFrame([summary])

        if os.path.exists(summary_filename):
            existing_summary = pd.read_csv(summary_filename)
            updated_summary = pd.concat([existing_summary, summary_df], ignore_index=True)
            updated_summary.to_csv(summary_filename, index=False)
        else:
            summary_df.to_csv(summary_filename, index=False)

        print(f"Evaluation summary updated in: {summary_filename}")

        # 5. 保存混淆矩阵可视化（可选，需要matplotlib）
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix - {dataset_name}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')

            plot_filename = os.path.join(save_path, f"{base_filename}_confusion_matrix.png")
            plt.savefig(plot_filename, bbox_inches='tight', dpi=300)
            plt.close()
            print(f"Confusion matrix plot saved to: {plot_filename}")
        except ImportError:
            print("Matplotlib or Seaborn not available, skipping confusion matrix plot")

    return cm, cr

def train_val_data_process():
    # 定义要训练的数据集的路径
    ROOT_TRAIN = "WANGJIALING/image_classification/train"
    ROOT_VAL = "WANGJIALING/image_classification/val"
    # 数据集归一化,方差和均值由mean_std.py脚本计算得出
    normalize = transforms.Normalize([0.086,0.087,0.074],
                                    [0.012,0.011,0.009])

    # 定义数据集处理方法,将需要进入分类的图片分辨率转化成224x224大小,以及转化成tensor格式
    trans = transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),normalize])

    # 数据增强
    # 增强的训练集变换
    train_trans = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(227, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        normalize
    ])

    # 验证集变换（无增强）
    val_trans = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(227),
        transforms.ToTensor(),
        normalize
    ])

    # 加载数据集,根据文件夹的命名自动给图片分配标签
    train_data = ImageFolder(ROOT_TRAIN,transform=trans)
    val_data = ImageFolder(ROOT_VAL,transform=trans)

    # print(train_data.class_to_idx)
    # print(val_data.class_to_idx)

    train_dataloader = Data.DataLoader(dataset=train_data,
                                       batch_size=16,
                                       shuffle=True,
                                       num_workers=0)
    val_dataloader = Data.DataLoader(dataset=val_data,
                                       batch_size=16,
                                       shuffle=True,
                                       num_workers=0)
    return train_dataloader,val_dataloader


def train_model_process(model, train_dataloader, val_dataloader, epochs):
    """
    :param model:使用的网络模型
    :param train_dataloader:训练数据集
    :param val_dataloader: 验证数据集
    :param epochs:训练轮次
    :return: 训练过程记录和训练好的模型
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 定义优化器---优化梯度下降法，使用Adam优化器，lr为学习率
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # 添加学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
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
    train_loss_all = []  # 修正变量名拼写错误
    # 验证集损失列表
    val_loss_all = []
    # 训练集准确度列表
    train_acc_all = []  # 修正变量名拼写错误
    # 验证集准确度列表
    val_acc_all = []
    since = time.time()  # 当前时间

    for epoch in range(epochs):
        print(f"Epoch {epoch}/{epochs - 1}")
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

        # 训练阶段
        model.train()
        for step, (b_x, b_y) in enumerate(train_dataloader):
            # 将特征放入到训练设备中
            b_x = b_x.to(device)
            # 将标签放入到训练设备中
            b_y = b_y.to(device)

            # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
            output = model(b_x)
            # 查找每一行中最大值对应的行标
            pre_lab = torch.argmax(output, dim=1)
            # 计算每一个batch的损失函数
            loss = criterion(output, b_y)

            # 将梯度初始化为0
            optimizer.zero_grad()
            # 反向传播计算
            loss.backward()
            # 根据网络反向传播的梯度信息来更新网络的参数，以起到降低loss函数计算值的作用
            optimizer.step()
            # 对损失函数进行累加
            train_loss += loss.item() * b_x.size(0)
            # 如果预测正确，则准确度train_corrects加1
            train_corrects += torch.sum(pre_lab == b_y.data).item()  # 添加.item()
            # 当前用于训练的样本数量
            train_num += b_x.size(0)

        # 验证阶段
        model.eval()
        with torch.no_grad():  # 添加无梯度计算上下文
            for step, (b_x, b_y) in enumerate(val_dataloader):
                # 将特征放入到验证设备中
                b_x = b_x.to(device)
                # 将标签放入到验证设备中
                b_y = b_y.to(device)

                # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
                output = model(b_x)
                # 查找每一行中最大值对应的行标
                pre_lab = torch.argmax(output, dim=1)
                # 计算每一个batch的损失函数
                loss = criterion(output, b_y)

                # 对损失函数进行累加
                val_loss += loss.item() * b_x.size(0)
                # 如果预测正确，则准确度val_corrects加1
                val_corrects += torch.sum(pre_lab == b_y.data).item()  # 添加.item()
                # 当前用于验证的样本数量
                val_num += b_x.size(0)

        # 更新学习率
        scheduler.step()

        # 计算每一次迭代的loss值和准确率
        # 计算并保存训练集的loss值
        train_loss_all.append(train_loss / train_num)
        # 计算并保存训练集的准确率
        train_acc_all.append(train_corrects / train_num)

        # 计算并保存验证集的loss值
        val_loss_all.append(val_loss / val_num)
        # 计算并保存验证集的准确率
        val_acc_all.append(val_corrects / val_num)

        print("{} train loss:{:.4f} train acc:{:.4f}".format(epoch, train_loss_all[-1], train_acc_all[-1]))
        print("{} val loss:{:.4f} val acc:{:.4f}".format(epoch, val_loss_all[-1], val_acc_all[-1]))

        # 寻找最高准确度的权重
        if val_acc_all[-1] > best_acc:
            # 保存当前的最高准确度
            best_acc = val_acc_all[-1]
            # 保存当前的最佳模型权重
            best_model_wts = copy.deepcopy(model.state_dict())

        # 训练消耗时间
        time_use = time.time() - since
        print("训练和验证消耗的时间{:.0f}m{:.0f}s".format(time_use // 60, time_use % 60))

    # 加载最佳模型权重
    model.load_state_dict(best_model_wts)
    # 保存最佳模型
    torch.save(best_model_wts, './best_model.pth')

    train_process = pd.DataFrame(data={"epoch": range(epochs),
                                       "train_loss_all": train_loss_all,
                                       "val_loss_all": val_loss_all,
                                       "train_acc_all": train_acc_all,
                                       "val_acc_all": val_acc_all})

    return train_process, model  # 返回训练过程和训练好的模型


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
    l1 = ResNet(residual)

    train,val = train_val_data_process()
    ret,trained_model = train_model_process(l1,train,val,100)

    matplot_acc_loss(ret)

    # 评估模型
    cm, cr = evaluate_model(
        model=trained_model,
        dataloader=val,
        save_path="./results/",  # 结果保存路径
        dataset_name="ResNet_100"  # 数据集名称
    )


    # train_val_data_process()



