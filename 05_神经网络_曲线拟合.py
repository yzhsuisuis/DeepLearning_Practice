# 导入必要的库
import random  # 用于生成随机数
import os  # 操作系统接口
from torch.utils.data import DataLoader, Dataset  # PyTorch数据加载和处理工具
from torch.utils.data import TensorDataset  # 用于创建张量数据集
import torch.nn as nn  # PyTorch神经网络模块
import numpy as np  # 数值计算库
import torch  # PyTorch深度学习框架
import matplotlib.pyplot as plt  # 绘图库
import matplotlib  # matplotlib主库
matplotlib.use('TkAgg')  # 设置matplotlib后端为TkAgg，解决PyCharm显示问题
import matplotlib.pyplot as plt  # 重新导入pyplot（因为use需要在导入前设置）

scatter = True  # 控制绘图方式：True表示使用散点图，False表示使用线图


# 设置随机种子函数，确保结果可重现
def seed_everything(seed):
    torch.manual_seed(seed)  # 设置PyTorch CPU随机种子
    torch.cuda.manual_seed(seed)  # 设置当前GPU随机种子
    torch.cuda.manual_seed_all(seed)  # 设置所有GPU随机种子
    torch.backends.cudnn.benchmark = False  # 关闭cuDNN自动寻找最优算法
    torch.backends.cudnn.deterministic = True  # 确保cuDNN使用确定性算法
    random.seed(seed)  # 设置Python random模块随机种子
    np.random.seed(seed)  # 设置NumPy随机种子
    os.environ['PYTHONHASHSEED'] = str(seed)  # 设置Python哈希种子

seed_everything(0)  # 设置随机种子为0，确保每次运行结果一致


# 定义神经网络类
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()  # 调用父类初始化
        # 定义神经网络结构：Sequential容器按顺序堆叠各层
        self.net = nn.Sequential(
            nn.Linear(in_features=1, out_features=100),  # 第一层：输入1维，输出100维
            # nn.Sigmoid(),  # 激活函数（已注释）
            # nn.Linear(100,100),  # 全连接层（已注释）
            # nn.Sigmoid(),  # 激活函数（已注释）
            # nn.Linear(100, 100),  # 全连接层（已注释）
            nn.ReLU(),  # ReLU激活函数
            # nn.ReLU(),  # ReLU激活函数（已注释）
            nn.Linear(100, 100),  # 第二层：100维输入，100维输出
            nn.ReLU(),  # ReLU激活函数
            # nn.Linear(100, 100),  # 全连接层（已注释）
            # nn.ReLU(),  # ReLU激活函数（已注释）
            nn.Linear(100, 1)  # 输出层：100维输入，1维输出（回归问题）
        )

    def forward(self, input):
        return self.net(input)  # 前向传播：将输入通过神经网络


# 自定义数据集类
class mydataset(Dataset):
    def __init__(self, x, y):
        super(mydataset, self).__init__()  # 调用父类初始化
        # 将NumPy数组转换为PyTorch张量
        self.x = torch.tensor(x, dtype=torch.float)  # 特征数据
        self.y = torch.tensor(y, dtype=torch.float)  # 标签数据

    def __getitem__(self, item):
        return self.x[item], self.y[item]  # 返回指定索引的数据对(x, y)

    def __len__(self):
        return len(self.x)  # 返回数据集大小


data_num = 100  # 数据点数量
# 准备训练数据
train_s = -5  # 训练数据起始值
train_e = 5  # 训练数据结束值
x = np.linspace(train_s, train_e, data_num)  # 在[-5, 5]区间生成100个等间距点
# y=np.sin(x)  # 正弦函数数据（已注释）
# y = 20*x+4  # 线性函数数据（已注释）
# 创建数据：目标函数为三次多项式
y = x**3 + 2*x**2

# 在标签上加入噪声，模拟真实数据
mu = 0  # 高斯噪声均值
sigma = 1  # 高斯噪声标准差
y += np.random.normal(mu, sigma, y.shape)  # 向y添加高斯噪声
# for i in range(data_num):  # 循环方式添加噪声（已注释）
#     y[i] += random.gauss(mu, sigma)

# 将数据做成数据集的形式
X = np.expand_dims(x, axis=1)  # 将x从(100,)变为(100,1)，增加维度以适应神经网络输入
Y = y.reshape(data_num, -1)  # 将y从(100,)变为(100,1)

# 使用批训练方式
# dataset = TensorDataset(torch.tensor(X,dtype=torch.float),torch.tensor(Y,dtype=torch.float))  # 使用TensorDataset（已注释）
dataset = mydataset(X, Y)  # 使用自定义数据集类
dataloader = DataLoader(dataset, batch_size=100, shuffle=True)  # 创建数据加载器，批量大小100，打乱数据

# 创建神经网络实例
net = Net()
# 定义优化器和损失函数
optim = torch.optim.Adam(net.parameters(net), lr=0.001)  # Adam优化器，学习率0.001
# optim = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.09)  # SGD优化器（已注释）
Loss = nn.MSELoss()  # 均方误差损失函数（适用于回归问题）

# 下面开始训练：
# 一共训练1000次
for epoch in range(1000):
    loss = None  # 初始化损失变量
    for batch_x, batch_y in dataloader:  # 遍历数据加载器中的每个批次
        y_predict = net(batch_x)  # 前向传播：得到预测值
        loss = Loss(y_predict, batch_y)  # 计算预测值与真实值的损失
        optim.zero_grad()  # 清空过往梯度
        loss.backward()  # 反向传播：计算梯度
        optim.step()  # 更新网络参数

    # 每100次的时候打印一次日志
    if (epoch+1) % 100 == 0:
        print("step: {0} , loss: {1}".format(epoch+1, loss.item()))  # 打印当前epoch和损失值
        # 使用训练好的模型进行预测
        predict = net(torch.tensor(X, dtype=torch.float))  # 对整个训练集进行预测
        # 绘图展示预测的和真实数据之间的差异
        if scatter:
            plt.scatter(x, y, 1)  # 绘制真实数据散点图
        else:
            plt.plot(x, y, color="coral", label="fact")  # 绘制真实数据曲线
        plt.plot(x, predict.detach().numpy(), color="coral", label="predict")  # 绘制预测曲线
        plt.title("function")  # 设置图表标题
        plt.xlabel("x")  # 设置x轴标签
        plt.ylabel("f(x)")  # 设置y轴标签
        plt.legend()  # 显示图例
        # plt.savefig(fname="result.png",figsize=[10,10])  # 保存图片（已注释）
        plt.show()  # 显示图表

# 做一个测试集，解除注释可查看测试集结果
if scatter:
    plt.scatter(x, y, 1)  # 绘制训练数据的散点图
else:
    plt.plot(x, y, label="fact")  # 绘制训练数据的曲线

test_s = train_e  # 测试数据起始值（5）
test_e = test_s + 5  # 测试数据结束值（10）
test_x = np.linspace(test_s, test_e, data_num)  # 在[5, 10]区间生成100个等间距点
# y = np.sin(x)  # 正弦函数数据（已注释）
# y = 20*x+4  # 线性函数数据（已注释）
test_y = test_x ** 3 + 2 * test_x ** 2  # 测试集的目标函数（无噪声）

# 将数据做成数据集的形式
test_X = np.expand_dims(test_x, axis=1)  # 将测试x变为(100,1)
test_Y = test_y.reshape(data_num, -1)  # 将测试y变为(100,1)
# 使用批训练方式
# test_dataset = TensorDataset(torch.tensor(test_X, dtype=torch.float), torch.tensor(test_Y, dtype=torch.float))  # 测试数据集（已注释）
# test_dataloader = DataLoader(test_dataset, batch_size=100, shuffle=True)  # 测试数据加载器（已注释）

pre = net(torch.tensor(test_X, dtype=torch.float))  # 用训练好的模型预测测试集

# 合并训练数据和测试数据用于可视化
x = np.concatenate((x, test_x), axis=0)  # 合并训练和测试的x数据
y = np.concatenate((y, test_y), axis=0)  # 合并训练和测试的y数据（注意：这里的y包含训练噪声）

# 合并训练和测试的预测结果
pre_y = np.concatenate((predict.detach().numpy(), pre.detach().numpy()), axis=0)  # 合并训练和测试的预测值
plt.plot(x, pre_y, color="coral", label="predict")  # 绘制整个预测曲线

if scatter:
    plt.scatter(x, y, 1, color="blue", label="fact")  # 绘制所有数据点的散点图
else:
    plt.plot(x, y, label="fact", color="blue")  # 绘制所有数据的曲线

# plt.title("sin function")  # 图表标题（已注释）
plt.xlabel("x")  # 设置x轴标签
plt.legend()  # 显示图例
# plt.savefig(fname="result.png",figsize=[10,10])  # 保存图片（已注释）
plt.show()  # 显示最终图表