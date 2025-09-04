from PIL import Image
import os
import numpy as np

# 该脚本主要用于计算数据集的均值和方差
# 通过计算出的方差和均值可以使网络模型输入的数据符合正态分布，完成数据集归一化

# 文件夹路径列表，包含所有需要计算的图片
folder_paths = [
    'WANGJIALING/image_classification/train',
    'WANGJIALING/image_classification/val'
]

# 初始化累积变量
total_pixels = 0
sum_normalized_pixel_values = np.zeros(3)  # 如果是RGB图像，需要三个通道的均值和方差

# 第一步：计算均值
for folder_path in folder_paths:
    for root, dirs, files in os.walk(folder_path):
        for filename in files:
            if filename.endswith(('.jpg', '.jpeg', '.png', '.bmp')):  # 可根据实际情况添加其他格式
                image_path = os.path.join(root, filename)
                try:
                    image = Image.open(image_path)
                    # 确保图像是RGB格式
                    if image.mode != 'RGB':
                        image = image.convert('RGB')

                    image_array = np.array(image)

                    # 检查图像数组的形状
                    if len(image_array.shape) != 3 or image_array.shape[2] != 3:
                        print(f"跳过非RGB图像: {image_path}")
                        continue

                    # 归一化像素值到0-1之间
                    normalized_image_array = image_array / 255.0

                    # 累积归一化后的像素值和像素数量
                    total_pixels += normalized_image_array.size
                    sum_normalized_pixel_values += np.sum(normalized_image_array, axis=(0, 1))
                except Exception as e:
                    print(f"处理图像时出错 {image_path}: {e}")
                    continue

# 计算均值
mean = sum_normalized_pixel_values / total_pixels
print("Mean:", mean)

# 第二步：计算方差
sum_squared_diff = np.zeros(3)
total_pixels_var = 0  # 重新计算像素总数，避免与均值计算中的不一致

for folder_path in folder_paths:
    for root, dirs, files in os.walk(folder_path):
        for filename in files:
            if filename.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_path = os.path.join(root, filename)
                try:
                    image = Image.open(image_path)
                    # 确保图像是RGB格式
                    if image.mode != 'RGB':
                        image = image.convert('RGB')

                    image_array = np.array(image)

                    # 检查图像数组的形状
                    if len(image_array.shape) != 3 or image_array.shape[2] != 3:
                        continue

                    # 归一化像素值到0-1之间
                    normalized_image_array = image_array / 255.0

                    # 计算平方差
                    diff = (normalized_image_array - mean) ** 2
                    sum_squared_diff += np.sum(diff, axis=(0, 1))
                    total_pixels_var += normalized_image_array.size
                except Exception as e:
                    print(f"处理图像时出错 {image_path}: {e}")
                    continue

# 计算方差
variance = sum_squared_diff / total_pixels_var
std = np.sqrt(variance)  # 标准差是方差的平方根

print("Mean:", mean)
print("Variance:", variance)
print("Standard Deviation:", std)