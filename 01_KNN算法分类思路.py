# 1. 导包.
from sklearn.neighbors import KNeighborsClassifier

# 2. 准备数据集(测试集 和 训练集)
# train: 训练集
# test: 测试集
# neighbors: 最近邻的邻居数
x_train = [[0], [1], [2], [3]]    # 训练集的特征数据，因为特征可以有多个特征，所以是
y_train = [0, 0, 1, 1]    # 训练集的标签数据，因为标签是离散的，所以是一个一
x_test = [[1]]    # 测试集的特征数据

# 3. 创建(KNN 分类模型)模型对象.
# estimator: 估计器，模型对象，也可以用变量名 model做接收.
estimator = KNeighborsClassifier(n_neighbors=3)
# 分类算法是投票类型的, 25 ,16, 9, 4 最小的三个一次是后三个然后,恰好1与0的比例是2比1
# 当5改为1 时

# 4. 模型训练
# 传入: 训练集的特征数据，训练集的标签数据
estimator.fit(x_train, y_train)

# 5. 模型预测.
# 传入: 测试集的特征数据，获取到: 预测结果(测试集的标签, y_test)
y_pre = estimator.predict(x_test)

# 6. 打印预测结果.
print(f'预测值为: {y_pre}')