"""
3D 梯度下降演示器（修正版）
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # 仅注册 3D
from matplotlib.animation import FuncAnimation

# ---------------- 1. 构造一个光滑 3D 损失面 ----------------
def loss_surface(x, y):
    # 香蕉+碗混合面，全局最小在 (1,1)
    return (1 - x)**2 + 100 * (y - x**2)**2 + 0.5 * (x + 1)**2

def grad(x, y):
    gx = -2 * (1 - x) - 400 * x * (y - x**2) + (x + 1)
    gy = 200 * (y - x**2)
    return np.array([gx, gy])

# ---------------- 2. 梯度下降迭代 ----------------
start = np.array([-1.2, 1.5])   # 经典起始点
eta = 0.002                     # 固定学习率
path = [start.copy()]
for _ in range(120):
    g = grad(path[-1][0], path[-1][1])
    path.append(path[-1] - eta * g)
path = np.array(path)

# ---------------- 3. 画 3D 面 + 轨迹 ----------------
fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(111, projection='3d')

# 3D 表面网格
x = np.linspace(-2, 2, 100)
y = np.linspace(-1, 3, 100)
X, Y = np.meshgrid(x, y)
Z = loss_surface(X, Y)
ax.plot_surface(X, Y, Z, cmap='jet', alpha=0.5, edgecolor='none')

# 轨迹散点
Z_path = loss_surface(path[:, 0], path[:, 1])
ax.scatter(path[:, 0], path[:, 1], Z_path, color='red', s=30, label='GD path')
ax.plot(path[:, 0], path[:, 1], Z_path, color='k', lw=1.5)

# 全局最小
ax.scatter(1, 1, loss_surface(1, 1), color='gold', s=200, marker='*', label='global min')
ax.set_xlabel('θ₀'); ax.set_ylabel('θ₁'); ax.set_zlabel('Loss')
ax.set_title('3D Gradient Descent Demo'); ax.legend()

# ---------------- 4. 实时旋转动画 ----------------
def update(frame):
    ax.view_init(elev=20, azim=frame)
    return fig,

ani = FuncAnimation(fig, update, frames=np.linspace(0, 360, 120), interval=50)
ani.save('gradient_descent_3D.gif', writer='pillow', fps=20)
print('已生成 gradient_descent_3D.gif，可直接拖动旋转查看！')
plt.show()