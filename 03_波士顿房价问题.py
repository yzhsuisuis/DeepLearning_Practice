# 0.导包
# from sklearn.datasets import load_boston
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_squared_error, r2_score

# 1.加载数据
# boston = load_boston()
# print(boston)
import pandas as pd
import numpy as np


data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

# 2.数据集划分
# x_train,x_test,y_train,y_test =train_test_split(boston.data,boston.target,test_size=0.2,random_state=22)
x_train,x_test,y_train,y_test =train_test_split(data,target,test_size=0.2,random_state=22)

# 3.标准化
process=StandardScaler()
print('标准化前的数据:',x_train,x_test)
x_train=process.fit_transform(x_train)
x_test=process.transform(x_test)
print('标准化后的数据:',x_train,x_test)


# 4.模型训练
# 4.1 实例化(正规方程)
model =LinearRegression(fit_intercept=True)
# 这里使用的是 梯度下降算法
# model = SGDRegressor(learning_rate='constant',eta0=0.01)
# 4.2 fit
model.fit(x_train,y_train)

# print(model.coef_)
# print(model.intercept_)
# 5.预测
y_predict=model.predict(x_test)
y_pred = model.predict(x_test)          # 你已经有这一行
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print(f"MSE : {mse:.2f}")
print(f"RMSE: {rmse:.2f} （平均误差约 {rmse:.1f} 千美元）")
print(f"R²  : {r2:.3f}")

print(y_predict)

# 6.模型评估

print(mean_squared_error(y_test,y_predict))
