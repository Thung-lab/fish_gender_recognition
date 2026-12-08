import torch
import time

# 确保代码在GPU上运行
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建一个小的张量
small_tensor = torch.randn(10, 10, device=device)  # 10x10的小张量

print("开始占用少量GPU资源...")

# 无限循环，占用少量的GPU
while True:
    # 模拟一些小规模计算
    small_tensor = small_tensor * torch.sin(small_tensor) + torch.cos(small_tensor)
    torch.cuda.synchronize()  # 保证计算完成，便于控制显存占用

    # 加入一点延迟，减少计算负担
    time.sleep(0.1)
d