# 模块 3：数值思想 + 贯穿项目

> **本模块的核心目标**：把一个连续的物理方程，变成代码真正能算的东西。
>
> **它是“焊接环节”**：同时调用模块 1（矩阵、稀疏、迭代、特征值/条件数）和模块 2（Taylor→差分、梯度、积分）。学完你将拥有完整的“物理 → 矩阵 → 代码”流水线。

课程目录：
1. 第 1 课：为什么要离散化（连续 → 网格 → 自由度）
2. 第 2 课：PDE 怎么变成矩阵（Laplace/Poisson → \(Ax=b\)）
3. 第 3 课：为什么要迭代（直接法 vs Jacobi/GS/CG）
4. 第 4 课：误差是什么（截断/舍入/离散误差、残差、收敛、稳定性、条件数）
5. ★ 贯穿项目：2D Poisson 求解器（14 阶段 + 代码骨架）

---

## 第 1 课：为什么要离散化

### 1. 学习目标
- 理解计算机只能处理有限个数，所以必须把连续场离散成有限个自由度。
- 掌握网格、节点、单元、自由度（DOF）这套词汇。

### 2. 直觉解释
物理世界是连续的：温度在每一个点都有值，有**无穷多**个点。计算机内存有限，存不下无穷个数。**离散化 = 在连续区域上撒一张网，只在网格节点上记录值，节点之间用插值/差分近似。** 于是“无穷维问题”变成“有限维问题”，未知数从“一个函数 \(u(x,y)\)”变成“一串数 \(u_{ij}\)”——一个向量（模块 1 第 1 课！）。

> 自由度（DOF）= 你要解的未知数个数 = 网格节点数 = 最终矩阵的阶。网格越密，自由度越多，越精确，但越费算力。这就是“精度 vs 成本”的根本权衡。

### 3. 数学定义
- **网格**：把区域 \([0,1]^2\) 分成 \((N+1)\times(N+1)\) 等距点，步长 \(h=1/N\)，节点 \((x_i,y_j)=(ih,jh)\)。
- **自由度**：待求的内部节点值 \(u_{ij}\)（边界值通常已知）。
- **离散化方法**：有限差分（FDM，本模块主线）、有限元（FEM）、有限体积（FVM）、谱方法。

### 4. 几何意义
连续函数曲面 → 网格上的“钉板”高度。节点间用差分模板（模块 2 第 2 课）建立邻居关系。

### 5. 物理/工程意义
- 所有仿真软件（ANSYS、COMSOL、OpenFOAM、SPICE…）第一步都是“画网格 / 建节点”。
- 自由度数量决定问题规模，决定要用稀疏存储和迭代法。

### 6. 关键例子
- 1D \([0,1]\) 分 5 段 → 6 个节点，2 个边界已知 → 4 个内部自由度。
- 2D \(N\times N\) 内部网格 → \(N^2\) 个自由度。
- 自由度编号：把二维 \((i,j)\) 拍平成一维 \(k=(j-1)N+i\)（模块 1 第 9 课向量化）。

### 7. Python 实验
```python
import numpy as np, matplotlib.pyplot as plt
N = 5; h = 1/N
xs = np.linspace(0,1,N+1)
X,Y = np.meshgrid(xs,xs)
plt.scatter(X,Y,c='lightgray',label='全部节点')
plt.scatter(X[1:-1,1:-1],Y[1:-1,1:-1],c='red',label='内部自由度')
plt.legend(); plt.title(f"网格: h={h}, 内部自由度={ (N-1)**2 }"); plt.gca().set_aspect('equal'); plt.show()
```
**解释**：灰点是全部网格点，红点是要求解的内部自由度（边界点值已知）。自由度数 \((N-1)^2\) 就是后面矩阵的阶。

### 8. 习题
**基础题**：1) \([0,1]\) 分 8 段，步长？节点数？2) 2D \(N=10\) 内部自由度多少？3) \(h\) 减半，2D 自由度变几倍？4) \((i,j)=(2,3)\)，\(N=5\) 时拍平编号？5) 边界节点算自由度吗？
**理解题**：6) 为什么必须离散化？7) 自由度和矩阵阶为何相等？8) 精度和成本怎么权衡？9) 为什么 2D 自由度随 \(N^2\) 增长很可怕？10) 拍平编号为什么重要？
**应用题**：11) 模拟一块芯片散热，怎么撒网格？12) 网格太粗会漏掉什么物理？13) 不规则形状区域怎么办（提示：FEM）？
**挑战题**：14) 估算：3D \(N=1000\) 网格的自由度数和稠密矩阵内存，论证为什么必须稀疏。

### 9. 课后任务
- **手算**：写 2D \(N=4\) 的内部自由度个数和拍平编号表。
- **代码**：写 `idx(i,j,N)` 和反函数，验证一一对应。
- **笔记**：写“离散化 = 无穷维 → 有限维”半页。

### 10. 自测清单
- [ ] 我理解为什么必须离散化。
- [ ] 我能数出网格的自由度。
- [ ] 我会拍平 2D 索引。
- [ ] 我理解精度与成本的权衡。

---

## 第 2 课：PDE 怎么变成矩阵（Laplace/Poisson → Ax=b）

### 1. 学习目标
- 把 Poisson 方程 \(-\nabla^2 u=f\) 一步步离散成线性方程组 \(Ax=b\)。
- 理解矩阵 \(A\) 来自差分模板，右端 \(b\) 来自源项 + 边界条件。

### 2. 直觉解释
模块 2 第 2 课告诉我们二阶导的差分模板是 \((1,-2,1)/h^2\)。2D Laplace \(\nabla^2=\partial_{xx}+\partial_{yy}\)，把两个方向的模板叠加得**五点模板**：
\[
\nabla^2 u_{ij}\approx\frac{u_{i-1,j}+u_{i+1,j}+u_{i,j-1}+u_{i,j+1}-4u_{ij}}{h^2}.
\]
**每个内部节点写一个这样的方程**，共 \((N-1)^2\) 个方程、\((N-1)^2\) 个未知数 → 一个线性方程组。把它们堆成矩阵形式就是 \(Au=b\)：
- 矩阵 \(A\) 的每一行 = 一个节点的五点方程的系数（对角是 \(4/h^2\)，4 个邻居是 \(-1/h^2\)）。
- 右端 \(b\) = 源项 \(f_{ij}\)，**外加把已知边界值“搬过来”**（当某个邻居是边界点，它的值已知，移到右端）。

> 这就是 \(Ax=b\) 的来源：**离散的微分算子 = 矩阵 \(A\)；源 + 边界 = 右端 \(b\)。** \(A\) 稀疏（模块 1 第 9 课），因为每行只有 5 个非零。

### 3. 数学定义（推导链）
连续：\(-\nabla^2 u=f\) on \(\Omega\)，\(u=g\) on \(\partial\Omega\)（Dirichlet）。
离散（乘 \(h^2\)）：对每个内部 \((i,j)\)，
\[
4u_{ij}-u_{i-1,j}-u_{i+1,j}-u_{i,j-1}-u_{i,j+1}=h^2 f_{ij}+(\text{边界贡献}).
\]
向量化：未知数 \(u\) 拍平成长度 \((N-1)^2\) 的向量，得 \(Au=b\)，其中 \(A=I\otimes T+T\otimes I\)，\(T=\text{tridiag}(-1,2,-1)\)（与模块 1 第 9 课 Kronecker 构造一致）。

### 4. 几何意义
矩阵 \(A\) 的稀疏结构（`spy`）就是网格的邻接图：对角块是同一行内的左右邻居，离对角线 \(N-1\) 远的两条带是上下邻居。

### 5. 物理/工程意义
- Poisson 方程描述**静电势、稳态温度、稳态扩散、不可压流的压力**等无数稳态场。
- 把它变成 \(Ax=b\) 后，整个问题就交给线性代数求解器——这是仿真的标准范式。

### 6. 关键例子
- **例 1**：1D \(-u''=f\)，\(N=4\)（3 个内部点）→ \(A=\frac1{h^2}\begin{bmatrix}2&-1&0\\-1&2&-1\\0&-1&2\end{bmatrix}\)。
- **例 2**：边界值如何进右端——若 \(u_0=g_0\) 已知，第一个方程 \(2u_1-u_2=h^2f_1+g_0\)。
- **例 3**：2D \(N=3\)（4 个内部点）→ 4×4 矩阵，每行最多 4 个非零。

### 7. Python 实验
```python
import numpy as np, scipy.sparse as sp, matplotlib.pyplot as plt
def poisson_matrix_2d(N):
    """内部网格 (N-1)x(N-1) 的 2D Poisson 矩阵 (未乘 1/h^2)"""
    n = N-1
    T = sp.diags([-1,2,-1],[-1,0,1], shape=(n,n))
    I = sp.identity(n)
    A = sp.kron(I,T) + sp.kron(T,I)        # 五点 Laplacian
    return A.tocsr()
A = poisson_matrix_2d(5)
print("阶:", A.shape, " 每行平均非零:", A.nnz/A.shape[0])
plt.spy(A, markersize=4); plt.title("2D Poisson 矩阵稀疏结构"); plt.show()
```
**解释**：`kron(I,T)+kron(T,I)` 正是把 x、y 两方向的二阶导模板叠成五点 Laplacian。`spy` 图直接画出网格邻接结构。这块代码就是贯穿项目“组装 A”的核心。

### 8. 习题
**基础题**：1) 写 1D \(N=4\) 的 \(A\)。2) 五点模板系数？3) 2D \(N=3\) 矩阵阶？4) 对角元是多少（乘 \(h^2\) 前）？5) 每行几个非零？
**理解题**：6) 矩阵 \(A\) 从哪来？7) 右端 \(b\) 包含哪两部分？8) 边界值怎么进右端？9) 为什么 \(A\) 稀疏？10) Kronecker 构造对应哪两个方向？
**应用题**：11) 稳态温度场怎么写成 Poisson？12) 静电势问题的 \(f\) 是什么？13) 若用 Neumann 边界（给通量），右端怎么变（提示：用 ghost 点）？
**挑战题**：14) 手推 2D \(N=3\) 的完整 \(A\)（4×4）和 \(b\)，给定 \(f\equiv1\)、边界 \(g\equiv0\)，并解出 \(u\)。

### 9. 课后任务
- **手算**：把 1D \(N=4\) 的 Poisson 完整写成 \(Au=b\)（含边界）。
- **代码**：用 `poisson_matrix_2d` 生成矩阵并 `spy`。
- **笔记**：画“PDE → 五点模板 → 方程组 → \(Ax=b\)”的流程图。

### 10. 自测清单
- [ ] 我能把 Poisson 离散成 \(Ax=b\)。
- [ ] 我知道 \(A\) 来自差分模板、\(b\) 来自源+边界。
- [ ] 我会用 Kronecker 构造 2D Laplacian。
- [ ] 我能解释 \(A\) 的稀疏结构。

---

## 第 3 课：为什么要迭代（直接法 vs 迭代法）

### 1. 学习目标
- 理解大稀疏问题为何不用直接法/求逆，而用迭代法。
- 掌握 Jacobi、Gauss–Seidel、共轭梯度（CG）的直觉。

### 2. 直觉解释
解 \(Ax=b\) 有两条路：
- **直接法**（高斯消元 / LU）：一步到位得到精确解，但对大稀疏矩阵会**填充**（fill-in，消元过程中产生大量新非零），内存和时间爆炸；且**逆是稠密的**（模块 1 第 9 课）。
- **迭代法**：先猜一个解，反复**修正**让它越来越接近真解。每步只需做**稀疏矩阵 × 向量**（很便宜），特别适合稀疏问题。

三种核心迭代法的直觉：
- **Jacobi**：每个节点根据**上一轮**邻居的值更新自己（“大家同时刷新”）。简单但慢。
- **Gauss–Seidel**：更新某节点时**立刻用上本轮已更新的邻居**（“边算边用最新值”），比 Jacobi 快约一倍。
- **共轭梯度（CG）**：把解 \(Ax=b\) 看成最小化一个二次能量 \(\frac12 x^\top Ax-b^\top x\)（梯度即残差，模块 2 第 1 课），沿一组“互相共轭”的方向高效下山。对**对称正定稀疏矩阵**收敛极快——Poisson 矩阵正好是。

### 3. 数学定义
分裂 \(A=D+L+U\)（对角、严格下、严格上）。
- Jacobi：\(x^{(k+1)}=D^{-1}(b-(L+U)x^{(k)})\)。
- Gauss–Seidel：\(x^{(k+1)}=(D+L)^{-1}(b-Ux^{(k)})\)。
- CG：极小化 \(\phi(x)=\tfrac12 x^\top A x - b^\top x\)，迭代沿共轭方向；\(n\) 步内（理论上）收敛。

### 4. 几何意义
CG 把求解变成“在椭圆能量碗里下山”，共轭方向保证不走回头路，碗越圆（条件数越小）下得越快（连第 4 课条件数）。

### 5. 物理/工程意义
- 真实仿真（百万级自由度）几乎都用迭代法 + 预条件子（CG/GMRES + 预处理）。
- 迭代法只需 matvec，与稀疏存储天作之合。

### 6. 关键例子
- **例 1**：2×2 系统手跑两步 Jacobi vs GS，看 GS 更快逼近。
- **例 2**：Poisson 矩阵对称正定 → 首选 CG。
- **例 3**：直接法在小问题（几千自由度）仍然好用且稳。

### 7. Python 实验
```python
import numpy as np, scipy.sparse as sp
import scipy.sparse.linalg as spla

def jacobi(A, b, iters=1000, tol=1e-8):
    A = A.tocsr(); x = np.zeros_like(b, float)
    D = A.diagonal(); R = A - sp.diags(D)
    hist = []
    for k in range(iters):
        x = (b - R@x)/D
        r = np.linalg.norm(b - A@x); hist.append(r)
        if r < tol: break
    return x, hist

def gauss_seidel(A, b, iters=1000, tol=1e-8):
    A = A.tocsr(); n=len(b); x=np.zeros(n)
    hist=[]
    for k in range(iters):
        for i in range(n):                      # 教学版(慢),理解用
            row = A.getrow(i)
            s = row.dot(x) - A[i,i]*x[i]
            x[i] = (b[i]-s)/A[i,i]
        r = np.linalg.norm(b-A@x); hist.append(r)
        if r<tol: break
    return x, hist

# 用一个小 Poisson 系统对比；CG 直接用 scipy
N=10; n=N-1
T=sp.diags([-1,2,-1],[-1,0,1],shape=(n,n)); I=sp.identity(n)
A=(sp.kron(I,T)+sp.kron(T,I)).tocsr()
b=np.ones(A.shape[0])
xj,hj=jacobi(A,b); xg,hg=gauss_seidel(A,b)
xc,info=spla.cg(A,b,rtol=1e-8)
print("Jacobi 步数:",len(hj)," GS 步数:",len(hg))
```
**解释**：Jacobi/GS 每步只做稀疏运算；记录残差范数可画收敛曲线。GS 通常更快。CG（`spla.cg`）对这类对称正定矩阵收敛最快。**注意 GS 教学版很慢，仅供理解，实战用向量化或库。**

### 8. 习题
**基础题**：1) 写 Jacobi 更新式。2) GS 与 Jacobi 差别在哪？3) CG 适合什么矩阵？4) 迭代每步主要开销是什么？5) 直接法对稀疏矩阵的问题是什么？
**理解题**：6) 为什么大稀疏不显式求逆？7) GS 为何通常比 Jacobi 快？8) CG 为什么和“能量最小化”有关？9) 共轭方向好在哪？10) 为什么迭代法和稀疏存储是绝配？
**应用题**：11) 百万自由度问题该选哪类方法？12) Poisson 矩阵为何首选 CG？13) 预条件子大致起什么作用（提示：改善条件数）？
**挑战题**：14) 证明 Jacobi 收敛 ⟺ 迭代矩阵 \(D^{-1}(L+U)\) 谱半径 < 1；并解释为什么对角占优矩阵保证收敛。

### 9. 课后任务
- **手算**：2×2 系统跑两步 Jacobi 和 GS。
- **代码**：画 Jacobi/GS/CG 的残差收敛曲线（log 纵轴）对比。
- **笔记**：写三种方法的“一句话直觉”。

### 10. 自测清单
- [ ] 我理解为什么大稀疏用迭代法。
- [ ] 我能说清 Jacobi/GS/CG 的直觉。
- [ ] 我知道 CG 适合对称正定。
- [ ] 我会画收敛曲线对比三法。

---

## 第 4 课：误差是什么（截断/舍入/离散/残差/收敛/稳定性/条件数）

### 1. 学习目标
- 区分各种误差，理解残差 ≠ 误差，掌握收敛、稳定性、条件数。

### 2. 直觉解释
- **截断误差**：用有限差分近似导数时丢掉的 Taylor 尾巴（模块 2 第 2 课），随 \(h\) 减小而减小。
- **舍入误差**：计算机浮点只有有限位，每步运算有微小误差，随 \(h\) 太小而**增大**（相近数相减）。两者合起来是 U 形曲线。
- **离散误差**：连续真解与离散问题真解之差（本质由截断误差累积而来）。
- **残差** \(r=b-Ax\)：把当前近似解代回方程剩下的“不满足量”，是你**能直接算**的。
- **误差** \(e=x-x^\star\)：当前解与真解之差，**通常算不出**（不知道真解）。关系 \(Ae=r\)。
- **收敛**：迭代步数增加，残差/误差趋于 0；网格加密，离散误差趋于 0（收敛阶 = log-log 斜率）。
- **稳定性**：小扰动（误差、步长）不被放大。时间推进里违反稳定条件（如 CFL）会“爆炸”。
- **条件数** \(\kappa(A)=\|A\|\|A^{-1}\|\)（对称正定时 = \(\lambda_{\max}/\lambda_{\min}\)）：衡量问题对扰动的敏感度，也决定迭代收敛快慢。\(\kappa\) 大 = 病态 = 难算。

> 关键警句：**残差小不代表误差小**——病态矩阵（大 \(\kappa\)）可以残差很小但误差很大。\(\|e\|/\|x^\star\|\le\kappa(A)\,\|r\|/\|b\|\)。

### 3. 数学定义
- 收敛阶 \(p\)：误差 \(\sim Ch^p\)，二阶格式 \(p=2\)（\(h\) 减半误差降 4 倍）。
- 稳定性（显式热方程）：\(\Delta t\le \dfrac{h^2}{2}\)（1D），违反则数值爆炸。
- \(Ae=r\)：误差和残差通过 \(A\) 相联；\(\|e\|\le\|A^{-1}\|\|r\|\)。

### 4. 几何意义
条件数大 = 能量碗又长又扁（椭圆离心率大），下山曲折、对扰动敏感（连第 3 课 CG）。

### 5. 物理/工程意义
- 收敛阶决定“加密网格值不值”；稳定性决定时间步能多大；条件数决定要不要预条件子。
- 病态问题（大 \(\kappa\)）在 EDA、结构、反问题里很常见，需特殊处理。

### 6. 关键例子
- **例 1**：二阶 Poisson 求解器，\(h\) 减半误差降约 4 倍（贯穿项目验证）。
- **例 2**：显式热方程 \(\Delta t\) 超过 \(h^2/2\) → 解振荡发散。
- **例 3**：Hilbert 矩阵条件数巨大，残差极小但解面目全非。

### 7. Python 实验
```python
import numpy as np
# 残差小 ≠ 误差小：病态矩阵演示
from scipy.linalg import hilbert
n=8; A=hilbert(n); x_true=np.ones(n); b=A@x_true
x=np.linalg.solve(A,b)
r=b-A@x
print("条件数:", np.linalg.cond(A))
print("残差范数:", np.linalg.norm(r))            # 很小
print("真实误差范数:", np.linalg.norm(x-x_true)) # 可能不小
```
**解释**：Hilbert 矩阵极度病态（条件数巨大）。即使残差很小，解 \(x\) 与真解 \(x_{\text{true}}=\mathbf1\) 仍可能偏差明显——**亲眼看到“残差小 ≠ 误差小”**，理解条件数为何重要。

### 8. 习题
**基础题**：1) 写残差和误差定义。2) 截断误差随 \(h\) 怎么变？3) 舍入误差随 \(h\) 怎么变？4) 二阶收敛 \(h\) 减半误差降几倍？5) 条件数对称正定时等于什么？
**理解题**：6) 残差和误差什么关系（\(Ae=r\)）？7) 为什么残差小不代表误差小？8) 条件数大意味着什么？9) 稳定性和爆炸什么关系？10) 收敛阶怎么从 log-log 图量？
**应用题**：11) 显式热方程怎么选 \(\Delta t\) 才稳定？12) 遇到病态矩阵怎么办（提示：预条件/正则化）？13) 怎么用网格细化实验估收敛阶？
**挑战题**：14) 推导显式 1D 热方程的稳定性条件 \(\Delta t\le h^2/2\)（提示：von Neumann 分析，代入 \(e^{ikx}\) 看放大因子模长 ≤1）。

### 9. 课后任务
- **手算**：对显式热方程做一次稳定性条件推导。
- **代码**：复现“残差小误差大”的 Hilbert 实验，并算条件数。
- **笔记**：画一张“误差家族图”（截断/舍入/离散/残差/真误差各是什么、怎么变）。

### 10. 自测清单
- [ ] 我能区分截断/舍入/离散误差。
- [ ] 我理解残差 ≠ 误差及其联系 \(Ae=r\)。
- [ ] 我理解收敛阶、稳定性、条件数。
- [ ] 我知道病态问题的危险。

---

# ★ 贯穿项目：2D Poisson 求解器

> **项目目标**：从一个物理问题出发，完整走完“物理 → PDE → 边界 → 网格 → 差分 → 编号 → 组装 \(A\) → 组装 \(b\) → 求解 → 可视化 → 误差分析 → 网格收敛 → 三法对比 → 报告”全流程。
>
> 这是把模块 1、2、3 全部焊在一起的毕业设计。**代码骨架给你框架，核心逻辑留成 `TODO` 让你自己填**——填不动就回去复习对应课，别直接抄答案。

## 项目物理背景（阶段 1–3）

**阶段 1：理解物理问题**
一块正方形金属板 \(\Omega=[0,1]^2\)，内部有热源分布 \(f(x,y)\)，四边温度固定（Dirichlet 边界）。求稳态温度场 \(u(x,y)\)。（同样的方程也描述静电势、稳态扩散——一通百通。）

**阶段 2：写出 PDE**
稳态热传导（无时间项）：
\[
-\nabla^2 u = f \quad\text{in }\Omega,\qquad \nabla^2=\partial_{xx}+\partial_{yy}.
\]

**阶段 3：设置边界条件**
\[
u(x,y)=g(x,y)\quad\text{on }\partial\Omega.
\]
为便于验证，我们用**制造解（method of manufactured solutions）**：先选一个已知解析解 \(u^\star\)，反推出对应的 \(f\) 和 \(g\)，这样就有“标准答案”可对照误差。例如取
\[
u^\star(x,y)=\sin(\pi x)\sin(\pi y)\ \Rightarrow\ -\nabla^2 u^\star=2\pi^2\sin(\pi x)\sin(\pi y)=f,\quad g=0.
\]

## 代码骨架（阶段 4–14）

把下面保存为 `poisson_solver.py`，逐个填 `TODO`。每个 `TODO` 旁标注了对应的复习课。

```python
"""
2D Poisson 求解器 —— 贯穿项目
-∇²u = f on [0,1]², u = g on 边界
用制造解 u* = sin(πx)sin(πy) 验证 (f = 2π²u*, g = 0)
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt


# ---------- 阶段 4：建立网格 ----------
def make_grid(N):
    """返回内部网格坐标。区域[0,1]², 步长 h=1/N, 内部点 (N-1)x(N-1)。"""
    h = 1.0 / N
    # TODO[模块3-1课]: 生成内部节点坐标 xs (长度 N-1, 不含 0 和 1)
    # 提示: np.linspace(0,1,N+1)[1:-1]
    xs = ...
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    return X, Y, h


# ---------- 阶段 5–6：源项、解析解、自由度编号 ----------
def exact_solution(X, Y):
    # TODO[阶段3]: 返回制造解 u* = sin(πX)sin(πY)
    return ...

def source_term(X, Y):
    # TODO[阶段2]: 返回 f = 2π² sin(πX) sin(πY)
    return ...

# 自由度编号: 二维 (i,j) -> 一维 k。这里用行优先把 (N-1)x(N-1) 拍平。
# np.reshape(order='C') 已隐含编号, 一般无需手写; 但要理解它。


# ---------- 阶段 7：构造矩阵 A ----------
def assemble_A(N):
    """组装离散 -∇² 矩阵 (已乘 1/h²)。返回稀疏 CSR。"""
    n = N - 1
    h = 1.0 / N
    # TODO[模块1-9课 / 模块3-2课]:
    #   1) 构造 1D 二阶导矩阵 T = tridiag(-1, 2, -1)  (sp.diags)
    #   2) 用 Kronecker 积组装 2D: A = kron(I,T)+kron(T,I)
    #   3) 乘以 1/h²
    T = ...
    I = sp.identity(n)
    A = ...
    A = A / h**2
    return A.tocsr()


# ---------- 阶段 8：构造右端 b ----------
def assemble_b(N, X, Y):
    """右端 = 源项 + 边界贡献。本例 g=0, 边界贡献为 0, 只剩源项。"""
    f = source_term(X, Y)
    # TODO[模块3-2课]: 把 f 拍平成向量 (注意与 A 的编号一致, order='C')
    #   若 g≠0, 这里还要把边界值搬进来 (本例 g=0 可跳过)
    b = ...
    return b


# ---------- 阶段 9：求解 (直接法 + 三种迭代法) ----------
def solve_direct(A, b):
    # TODO[模块3-3课]: 用 spla.spsolve 解稀疏系统 (直接法)
    return ...

def solve_cg(A, b, tol=1e-10):
    # TODO[模块3-3课]: 用 spla.cg 解; 记录迭代次数
    x, info = ...
    return x

# 选做: 自己实现 Jacobi / Gauss-Seidel (见模块3-3课实验), 返回残差历史
def solve_jacobi(A, b, iters=20000, tol=1e-8):
    A = A.tocsr(); x = np.zeros_like(b); D = A.diagonal()
    R = A - sp.diags(D); hist = []
    for k in range(iters):
        # TODO: x = (b - R@x)/D ; 记录残差范数; 收敛则 break
        ...
    return x, hist


# ---------- 阶段 10：可视化 ----------
def plot_solution(X, Y, u_vec, N, title="数值解"):
    n = N - 1
    U = u_vec.reshape(n, n)            # 拍平的反操作, 还原成 2D 场
    plt.figure(figsize=(5,4))
    plt.pcolormesh(X, Y, U, shading='auto')
    plt.colorbar(); plt.title(title); plt.xlabel('x'); plt.ylabel('y')
    plt.gca().set_aspect('equal'); plt.show()


# ---------- 阶段 11：误差分析 ----------
def compute_error(u_num, X, Y, h):
    u_ex = exact_solution(X, Y).reshape(-1)
    e = u_num - u_ex
    # TODO[模块3-4课]: 返回离散 L2 误差 = sqrt(h² * Σ e²)  (h² 是格面积, 模块2-3课)
    return ...


# ---------- 阶段 12：网格收敛实验 ----------
def convergence_study(Ns=(8,16,32,64,128)):
    hs, errs = [], []
    for N in Ns:
        X, Y, h = make_grid(N)
        A = assemble_A(N); b = assemble_b(N, X, Y)
        u = solve_direct(A, b)
        err = compute_error(u, X, Y, h)
        hs.append(h); errs.append(err)
        print(f"N={N:4d}  h={h:.4f}  L2误差={err:.3e}")
    hs, errs = np.array(hs), np.array(errs)
    # TODO[模块3-4课]: 用 np.polyfit(log h, log err, 1) 估收敛阶, 应≈2
    order = ...
    print("估计收敛阶 ≈", order)
    plt.loglog(hs, errs, 'o-', label='L2误差')
    plt.loglog(hs, hs**2, '--', label='h² 参考')
    plt.xlabel('h'); plt.ylabel('误差'); plt.legend()
    plt.title(f"网格收敛: 阶≈{order:.2f}"); plt.show()
    return order


# ---------- 阶段 13：三种解法对比 ----------
def compare_solvers(N=32):
    X, Y, h = make_grid(N); A = assemble_A(N); b = assemble_b(N, X, Y)
    import time
    for name, fn in [("direct", lambda: solve_direct(A,b)),
                     ("CG",     lambda: solve_cg(A,b)),
                     ("Jacobi", lambda: solve_jacobi(A,b)[0])]:
        t0=time.time(); x=fn(); dt=time.time()-t0
        err=compute_error(x, X, Y, h)
        print(f"{name:8s} 耗时 {dt:.4f}s  误差 {err:.3e}")
    print("条件数(估):", np.linalg.cond(A.toarray()) if N<=32 else "略")


# ---------- 主程序 ----------
if __name__ == "__main__":
    N = 32
    X, Y, h = make_grid(N)
    A = assemble_A(N)
    b = assemble_b(N, X, Y)
    u = solve_direct(A, b)
    plot_solution(X, Y, u, N, "数值解 u")
    plot_solution(X, Y, exact_solution(X,Y).reshape(-1), N, "解析解 u*")
    print("L2 误差:", compute_error(u, X, Y, h))
    convergence_study()
    compare_solvers()
```

**阶段 14：写实验报告 `project_report.md`**，至少回答：
1. 物理问题是什么？对应哪个 PDE？边界条件怎么设？
2. 五点模板怎么从 Taylor 推来（贴你的手推）？
3. \(A\) 的稀疏结构（贴 `spy` 图），每行几个非零，为什么？
4. 数值解和解析解对比图，吻合吗？
5. 收敛阶是多少（贴 log-log 图）？是否接近 2？为什么应该是 2（截断误差 \(O(h^2)\)）？
6. 三种解法的耗时/迭代次数对比，谁快？为什么 CG 适合这个矩阵？
7. 条件数随 \(N\) 怎么变？这对迭代收敛意味着什么？
8. 你踩过的坑（边界没进右端？索引拍平错位？）和怎么发现的（残差/对照解析解）。

## 项目验收标准
- [ ] 所有 `TODO` 自己填完，代码能跑。
- [ ] 数值解热力图与解析解肉眼一致。
- [ ] 收敛阶 log-log 斜率 ≈ 2（二阶收敛）。
- [ ] 三种解法都能解出，CG 最快、误差一致。
- [ ] 报告把“物理 → 矩阵 → 代码”的链路讲清楚。

## 扩展（第 16 周用）
- **热方程（瞬态）**：加时间项 \(\partial_t u=\nabla^2 u\)，用显式（注意 CFL \(\Delta t\le h^2/4\) in 2D）或隐式（每步解一个 Poisson 型系统）推进，做成动画。
- **波方程**：\(\partial_{tt}u=c^2\nabla^2 u\)，二阶时间推进。
- **本征值问题**：解 \(A v=\lambda v\)（`spla.eigsh`），画 2D 膜的振动模态——回到模块 1 第 6 课，闭环。

---

## 模块 3 收官检查
- [ ] 我能把任意稳态 PDE 离散成 \(Ax=b\)。
- [ ] 我理解为什么矩阵稀疏、为什么不求逆、为什么用迭代。
- [ ] 我能区分残差/误差，会做收敛和稳定性分析。
- [ ] 我独立完成了 2D Poisson 求解器并验证二阶收敛。
- [ ] 我能把这套流程迁移到热方程、波方程、本征值问题。
