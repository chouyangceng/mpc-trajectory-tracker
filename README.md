# Model Predictive Control (MPC) for Trajectory Tracking / 模型预测控制轨迹跟踪

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-green)]()

Linear Time-Varying MPC + Stanley + Pure Pursuit — 三种自动驾驶轨迹跟踪控制器的 Python 实现与对比。实现了 Apollo、Autoware 等量产系统中使用的核心控制算法。

Three trajectory tracking controllers (LTV-MPC, Stanley, Pure Pursuit) implemented in Python with side-by-side comparison — the core algorithms behind production autonomous driving controllers (Apollo, Autoware).

---

## 中文简介 / Overview

本项目实现了自动驾驶轨迹跟踪控制的三代经典算法，从几何到最优化，完整覆盖控制理论栈：

- **Pure Pursuit（几何法）**：最简路径跟踪，预瞄点 → 圆弧 → 转向角，广泛应用于 ROS Navigation 和农业机器人
- **Stanley（几何+反馈）**：DARPA 挑战赛冠军算法，综合考虑横向偏差和航向偏差，纠正速度快；每帧自动选择最近参考点，避免车辆行驶后仍追踪轨迹起点
- **MPC（最优化法）**：LTV-MPC 滚动时域优化，包含 QP 构建、约束处理和预测模型，是 Apollo 轨迹跟踪的标准方案
- **执行器变化率硬约束**：默认每 0.1 s 将加速度变化限制为 0.5 m/s²、转向变化限制为 0.08 rad；与 `Rd` 平滑代价分开，保证预测时域内每一步都满足执行器增量边界
- **解析预测一致性**：提升后的 `Phi/Gamma` 矩阵逐步与递归状态展开交叉验证，防止首步控制遗漏和时域错位
- **仿射线性化一致性**：使用 `z⁺ = Az + Bu + c` 锚定非零位置和航向处的局部模型，预测图、标准 MPC 与避障 MPC 共用同一传播公式
- **时间对齐评估**：积分后的车辆状态与 `t+dt` 参考点比较，消除原先凭空引入的 `v·dt` 位置误差

项目还包括：
- **动力学自行车模型**（6-DOF）：加入轮胎侧偏刚度，支持高速场景
- **五条参考轨迹**：双移线、圆形、S 弯、8 字弯、紧急避障
- **控制器对比模式**：同场景下一键对比三种控制器的误差和转向平滑度
- **扰动鲁棒性测试**：加入过程噪声验证控制器的抗干扰能力

---

## Quick Start / 快速开始

```bash
pip install -r requirements.txt

# 默认：双移线轨迹 (MPC)
python sim_demo.py

# 更多轨迹
python sim_demo.py --trajectory circle       # 圆形
python sim_demo.py --trajectory s_curve      # S 弯
python sim_demo.py --trajectory figure8      # 8 字弯
python sim_demo.py --trajectory emergency    # 紧急避障

# 三控制器对比
python sim_demo.py --compare

# 扰动鲁棒性测试
python sim_demo.py --disturb

# 执行器转向速率约束对照实验
python -m experiments.rate_constraint_study

# 动画输出
python sim_demo.py --animate mpc

# 保存结果图片
python sim_demo.py --save result.png

# Run tests / 运行测试
pytest tests/ -v
```

---

## How It Works / 工作原理

### LTV-MPC (Model Predictive Control)

每个时间步，控制器执行以下步骤：

1. **线性化**：在当前状态处线性化运动学自行车模型
2. **QP 构建**：在 N 步时域上构建二次规划——最小化：状态跟踪误差 + 控制量 + 控制变化率
3. **约束求解**：SLSQP 求解带约束 QP（[a, δ] 箱式约束 + 逐步控制增量硬约束）
4. **滚动时域**：仅施加第一个最优控制；下一步重新规划

非线性模型的 Jacobian 不能单独作为绝对状态模型。实现显式计算
`c = f(z̄,ū) - A z̄ - B ū`，保证局部模型在当前工作点与非线性一步传播完全一致。

```
状态:   [x, y, v, ψ]          — 位置、速度、航向
控制:   [a, δ]                 — 加速度、转向角
模型:   运动学自行车（后轴参考）
```

### Stanley Controller

```
δ = ψ_err + arctan(k * cte / v)
```

- **DARPA Grand Challenge 冠军算法**（Stanford Racing Team, 2007）
- 横向偏差与航向偏差联合纠正，高增益时响应极快
- 非线性 arctan 项保证低速时稳定性

### Pure Pursuit

```
δ = arctan(2 * L * sin(α) / L_d)
```

- **最简单、部署最广**的路径跟踪算法
- 预瞄距离 L_d 随速度自适应变化
- 适合低速、曲率平缓场景；高速时预瞄距离过长导致欠转向

---

## Project Structure / 项目结构

```
├── vehicle_model.py          # BicycleModel + DynamicBicycleModel
├── mpc_controller.py         # LTV-MPC with QP construction + solve
├── controllers/
│   ├── base.py               # Controller abstract base class
│   ├── stanley.py            # Stanley geometric controller
│   └── pure_pursuit.py       # Pure Pursuit with adaptive look-ahead
├── sim_demo.py               # Multi-trajectory simulation + comparison
├── tests/
│   └── test_controllers.py   # pytest unit tests (18 tests)
└── requirements.txt
```

---

## Controller Comparison / 控制器对比

### 执行器速率约束研究

固定 0.1 s 步长、12 步预测时域的 6 秒紧急避障实验，对比默认硬速率边界与接近未限速的
控制器。硬约束把峰值转向速率从 **6.67 rad/s** 限制为 **0.80 rad/s**，位置 RMSE 从
0.607 m 降至 0.587 m，但峰值误差从 1.50 m 增至 1.87 m，展示执行器可实现性、瞬态峰值
和整体误差之间不能只看单一指标的权衡。结果来自运动学仿真，不代表实车执行器能力。

![Actuator rate constraint study](docs/assets/rate-constraint-study/rate_constraint_study.png)

| 特性 | MPC | Stanley | Pure Pursuit |
|------|-----|---------|-------------|
| **原理** | 滚动时域优化 | 几何+比例反馈 | 纯几何预瞄 |
| **预测能力** | N 步前视 | 单步 | 单步 |
| **约束处理** | ✓ 箱式约束 | ✗ 无 | ✗ 无 |
| **计算量** | 高（QP 求解） | 极低 | 极低 |
| **高速性能** | 优秀 | 良好 | 一般 |
| **调参复杂度** | 高（Q/R 权重矩阵） | 低（单增益 K） | 低（预瞄增益） |
| **适用场景** | L4 量产车 | 中低速辅助驾驶 | 低速机器人 |

---

## Trajectories / 参考轨迹

| 轨迹 | 速度 | 特征 | 测试重点 |
|------|------|------|----------|
| 双移线 (ISO 3888-2) | 8 m/s | 急转+急回 | 控制器响应速度 |
| 圆形 | 6 m/s | 恒定曲率 | 稳态跟踪误差 |
| S 弯 | 8 m/s | 连续变曲率 | 预测能力 |
| 8 字弯 | 6 m/s | 曲率反转 | 转向平滑度 |
| 紧急避障 | 10 m/s | 狭窄高斯障碍 | 极限响应 |

---

## Dynamic Bicycle Model / 动力学模型

6-DOF 模型扩展：

```
State:  [x, y, v, ψ, vy, ω]  — 新增横向速度 + 横摆角速度
Params: m=1500kg, Iz=2500kg·m², Cf=Cr=80000 N/rad
```

- **线性轮胎模型与符号约定**：侧偏角定义为期望轮胎朝向减去速度方向，因此使用 `F_y = C_α · α`；正转向产生正横向力和正横摆响应
- **轮胎侧偏角**：α_f = δ - (vy + lf·ω)/v，α_r = -(vy - lr·ω)/v
- **高速场景** (v > 15 m/s) 运动学模型不再适用，动力学模型必不可少

---

## Why MPC for Autonomous Driving? / 为什么用 MPC？

| 特性 | 对自动驾驶的意义 |
|------|-----------------|
| **预测能力** | 前视 N 步——提前预判弯道，而非被动反应 |
| **约束处理** | 强制转向/加速度限幅、舒适性约束 |
| **滚动时域** | 每步重新规划——对模型失配具有鲁棒性 |
| **可调优** | Q/R 权重矩阵权衡跟踪精度与平顺性 |

与 Apollo 轨迹跟踪模块和 Autoware 的 pure pursuit + MPC 混合控制同源。

---

## License

MIT
