# #第一课：向量和基
# import numpy as np

# def is_independent(vectors):
#     """vectors: 列表，每个是 1D np.array。用矩阵的秩判断是否线性无关。
#     如果相关，打印出哪些向量是冗余的（去掉后秩不变）。
#     """
#     A = np.column_stack(vectors)          # 把向量并成矩阵的列
#     rank = np.linalg.matrix_rank(A)
#     independent = rank == len(vectors)    # 秩 == 向量个数 → 无关

#     if not independent:
#         # 逐个去掉一列，秩不变的就是冗余向量
#         redundant_indices = []
#         for i in range(A.shape[1]):
#             A_without_i = np.delete(A, i, axis=1)       # 删掉第 i 列
#             if np.linalg.matrix_rank(A_without_i) == rank:
#                 redundant_indices.append(i)
#         if redundant_indices:
#             print(f"冗余向量 index: {redundant_indices}")

#     return independent

# print(is_independent([np.array([1,0]), np.array([0,1])]))   # True
# print(is_independent([np.array([1,2]), np.array([2,4])]))   # False（相关），应打印 index [1]
# print(is_independent([np.array([1,2,3]), np.array([2,4,6]), np.array([3,6,9])]))
# # 三个都共线，秩=1，应至少能找到两个冗余

# # 图像就是向量：把一张 8x8 的图拉直成 64 维向量
# img = np.arange(64).reshape(8,8).astype(float)
# v = img.reshape(-1)            # 64 维向量
# print(v.shape)                 # (64,)
# img_back = v.reshape(8,8)      # 还能还原


# # 第二课：基
# import numpy as np
# import matplotlib.pyplot as plt

# # -----------------------------
# # 1. 定义一组散点
# # 每一行是一个点，例如 [5, 3] 表示点 (5, 3)
# # -----------------------------
# points = np.array([
#     [5, 3],
#     [4, 2],
#     [2, 1],
#     [3, -1],
#     [-1, 2],
#     [-2, -1]
# ], dtype=float)

# # -----------------------------
# # 2. 定义两套基
# # 标准基 e1=(1,0), e2=(0,1)
# # 新基 b1=(1,1), b2=(1,-1)
# # -----------------------------
# E = np.array([
#     [1, 0],
#     [0, 1]
# ], dtype=float)

# B = np.column_stack([
#     np.array([1, 1]),
#     np.array([1, -1])
# ])

# # -----------------------------
# # 3. 计算坐标
# # 在标准基下，点的坐标就是它自己
# # 在新基下，要解 B @ c = v
# # 等价于 c = B^{-1} @ v
# # np.linalg.solve(B, v) 就是在解这个方程
# # -----------------------------
# coords_standard = points.copy()

# coords_B = np.array([
#     np.linalg.solve(B, p)
#     for p in points
# ])

# print("标准基下的坐标：")
# print(coords_standard)

# print("\n在基 (1,1), (1,-1) 下的坐标：")
# print(coords_B)

# # -----------------------------
# # 4. 开始画图
# # -----------------------------
# fig, ax = plt.subplots(figsize=(7, 7))

# # 画散点
# ax.scatter(points[:, 0], points[:, 1], label="Points")

# # 给每个点标注两套坐标
# for p, c_std, c_B in zip(points, coords_standard, coords_B):
#     text = f"std={tuple(c_std.astype(int))}\nB=({c_B[0]:.1f},{c_B[1]:.1f})"
#     ax.text(p[0] + 0.1, p[1] + 0.1, text, fontsize=8)

# # -----------------------------
# # 5. 画标准网格线
# # x = 常数，y = 常数
# # -----------------------------
# grid_range = range(-6, 7)

# for i in grid_range:
#     ax.plot([i, i], [-6, 6], linewidth=0.5, alpha=0.4)
#     ax.plot([-6, 6], [i, i], linewidth=0.5, alpha=0.4)

# # -----------------------------
# # 6. 画新基 B 下的网格线
# # 新基网格的点形如 a*b1 + b*b2
# # 固定 a，改变 b，可以得到一组平行线
# # 固定 b，改变 a，也可以得到另一组平行线
# # -----------------------------
# b1 = B[:, 0]
# b2 = B[:, 1]

# for a in grid_range:
#     line_points = np.array([
#         a * b1 + b * b2
#         for b in grid_range
#     ])
#     ax.plot(line_points[:, 0], line_points[:, 1], linewidth=0.8, alpha=0.7)

# for b in grid_range:
#     line_points = np.array([
#         a * b1 + b * b2
#         for a in grid_range
#     ])
#     ax.plot(line_points[:, 0], line_points[:, 1], linewidth=0.8, alpha=0.7)

# # 画坐标轴
# ax.axhline(0, linewidth=1)
# ax.axvline(0, linewidth=1)

# # 画新基的两个基向量
# ax.arrow(0, 0, b1[0], b1[1], head_width=0.15, length_includes_head=True)
# ax.arrow(0, 0, b2[0], b2[1], head_width=0.15, length_includes_head=True)
# ax.text(b1[0] + 0.1, b1[1] + 0.1, "b1=(1,1)")
# ax.text(b2[0] + 0.1, b2[1] + 0.1, "b2=(1,-1)")

# # 图像设置
# ax.set_aspect("equal")
# ax.set_xlim(-6, 6)
# ax.set_ylim(-6, 6)
# ax.set_xlabel("x")
# ax.set_ylabel("y")
# ax.set_title("Same points under standard basis and basis B")
# ax.legend()

# plt.show()


# # 第三课 矩阵
# import numpy as np, matplotlib.pyplot as plt

# def show_transform(A, title=""):
#     # 单位正方形的四角 + 闭合
#     square = np.array([[0,0],[1,0],[1,1],[0,1],[0,0]]).T  # 2x5
#     out = A @ square
#     plt.figure(figsize=(4,4))
#     plt.plot(square[0], square[1], 'b--o', label='原始')
#     plt.plot(out[0], out[1], 'r-o', label='变换后')
#     plt.axhline(0,c='gray',lw=0.5); plt.axvline(0,c='gray',lw=0.5)
#     plt.axis('equal'); plt.legend(); plt.title(title); plt.show()

# theta = np.pi/4
# R = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
# show_transform(R, "旋转 45°")
# show_transform(np.array([[1,1],[0,1]]), "剪切")
# show_transform(np.array([[1,0],[0,0]]), "投影到 x 轴")


# import numpy as np, matplotlib.pyplot as plt
# N = 30
# L = 2*np.eye(N) - np.eye(N,k=1) - np.eye(N,k=-1)   # 1D 离散 Laplacian
# vals, vecs = np.linalg.eigh(L)                      # eigh 专用于对称矩阵
# # 验证正交性
# print("正交性检查 (应≈I):", np.allclose(vecs.T@vecs, np.eye(N)))
# # 画前 4 个特征向量 —— 它们是正弦波（弦的前4个振型）
# for k in range(4):
#     plt.plot(vecs[:,k], label=f'mode {k+1}, λ={vals[k]:.3f}')
# plt.title("离散 Laplacian 的特征向量 = 振动模态(正弦)"); plt.legend(); plt.show()


# # 最小二乘法
# import numpy as np
# # 最小二乘拟合 y = a x + b
# rng = np.random.default_rng(0)
# x = np.linspace(0,10,50)
# y = 2.0*x + 1.0 + rng.normal(0,1,50)        # 真值 a=2,b=1 + 噪声
# A = np.column_stack([x, np.ones_like(x)])    # 设计矩阵
# # 手写正规方程
# coef_normal = np.linalg.solve(A.T@A, A.T@y)
# # 库函数对比
# coef_lib, *_ = np.linalg.lstsq(A, y, rcond=None)
# print("正规方程:", coef_normal, " lstsq:", coef_lib)   # 应都≈[2,1]
# # 残差与列空间正交性验证
# r = y - A@coef_normal
# print("A^T r ≈ 0 ?", np.allclose(A.T@r, 0, atol=1e-8))


# # 傅里叶
# import numpy as np, matplotlib.pyplot as plt
# fs = 200; t = np.arange(0,1,1/fs)
# sig = np.sin(2*np.pi*3*t) + 0.5*np.sin(2*np.pi*7*t) + 0.3*np.random.randn(len(t))
# X = np.fft.rfft(sig); freqs = np.fft.rfftfreq(len(t), 1/fs)
# plt.subplot(1,2,1); plt.plot(t, sig); plt.title("时域信号")
# plt.subplot(1,2,2); plt.plot(freqs, np.abs(X)); plt.title("频谱(应在3,7Hz有峰)")
# plt.show()
# # 低通滤波：把高于 5Hz 的成分清零，再逆变换
# Xf = X.copy(); Xf[freqs>5] = 0
# sig_filtered = np.fft.irfft(Xf, n=len(t))
# plt.plot(t, sig, alpha=0.4, label='原'); plt.plot(t, sig_filtered, label='滤波后')
# plt.legend(); plt.title("低通滤波"); plt.show()); plt.title("低通滤波"); plt.show()


# 拉普拉斯变换
import numpy as np, scipy.sparse as sp, matplotlib.pyplot as plt
def laplacian_1d(n):
    return sp.diags([1,-2,1],[-1,0,1], shape=(n,n), format='csr')
def laplacian_2d(n):
    I = sp.identity(n, format='csr'); L = laplacian_1d(n)
    return sp.kron(I,L) + sp.kron(L,I)      # 五点 Laplacian

A = laplacian_2d(10)            # 100x100 稀疏矩阵
print("形状:", A.shape, " 非零元:", A.nnz, " 稠密会有:", A.shape[0]**2)
plt.spy(A, markersize=2); plt.title("2D Laplacian 稀疏结构"); plt.show()

# 警告演示：稀疏矩阵的逆是稠密的
import numpy.linalg as la
inv_dense = la.inv(A.toarray())
print("逆的非零比例:", np.mean(inv_dense!=0))   # 接近 1 → 稠密！