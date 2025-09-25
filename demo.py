import torch
import numpy as np

# 创建一个简单的张量（例如：[1, 2, 3, 4, 5, 5, 6]）
# tensor = torch.tensor([1, 2, 3, 4, 5, 5, 6])
tensor = torch.tensor([ 4, 24,  6,  5, 14, 12, 33, 22, 23,  1, 35, 17, 40, 31,  2, 19, 29, 18,
         0, 30,  3, 32, 10,  8, 27, 26, 36,  9, 28, 37, 39, 15],
       device='cuda:0')
# 将张量转换为 NumPy 数组
tensor_numpy = tensor.cpu().numpy()  # 如果张量在GPU上, 使用 .cpu() 将其移动到CPU

# 将 NumPy 数组装入集合，集合会去除重复的元素
tensor_set = set(tensor_numpy)

# 打印结果
print("Tensor:", tensor)
print("NumPy Array:", tensor_numpy)
print("Set:", tensor_set)
