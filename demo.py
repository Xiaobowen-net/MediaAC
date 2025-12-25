import torch
import torch.nn as nn

# 定义池化和反池化层
pool = nn.MaxPool2d(2, stride=2, return_indices=True)
unpool = nn.MaxUnpool2d(2, stride=2)

# 输入数据
input = torch.tensor([[1, 2, 3, 4],
                      [5, 6, 7, 8],
                      [9, 10, 11, 12],
                      [13, 14, 15, 16]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)

# 应用 MaxPool2d
output, indices = pool(input)

# 应用 MaxUnpool2d
recovered = unpool(output, indices)

print("Original Input:\n", input)
print("After MaxPool2d:\n", output)
print("After MaxUnpool2d:\n", recovered)