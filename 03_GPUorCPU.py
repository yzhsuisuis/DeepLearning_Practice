import torch

# 检查CUDA是否可用
if torch.cuda.is_available():
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"可用GPU数量: {torch.cuda.device_count()}")
    print(f"当前使用GPU: {torch.cuda.current_device()}")
else:
    print("未检测到CUDA支持，可能是CPU版PyTorch")