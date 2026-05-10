<img width="970" height="535" alt="image" src="https://github.com/user-attachments/assets/adbaa775-bea4-464e-9242-8aca1caa33d5" /># 可微光栅化实验：球体形变奶牛模型

## 📌 实验目的
本实验基于 PyTorch3D 实现软光栅化，通过多视角剪影监督，将初始球体网格优化为目标奶牛3D模型。核心目标包括：
1.  理解软光栅化原理，解决传统硬光栅化的梯度消失问题。
2.  掌握从2D多视角剪影反推并优化3D网格顶点的方法。
3.  验证网格正则化（拉普拉斯平滑、边长惩罚、法线一致性）在防止模型崩坏中的关键作用。

## 🛠️ 环境配置
- Python 3.11
- PyTorch (CUDA 可用)
- PyTorch3D (含软光栅化渲染器)
- Matplotlib、NumPy

安装依赖（以魔搭云平台为例）：
```bash
!pip install --upgrade pip
!pip install fvcore iopath matplotlib ninja
!pip install "git+https://gitee.com/hongwenzhang/pytorch3d.git" --no-build-isolation
