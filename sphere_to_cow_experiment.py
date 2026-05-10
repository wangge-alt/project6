import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output 

import pytorch3d
from pytorch3d.io import load_obj, save_obj
from pytorch3d.structures import Meshes
from pytorch3d.utils import ico_sphere
from pytorch3d.loss import mesh_edge_loss, mesh_laplacian_smoothing, mesh_normal_consistency
from pytorch3d.renderer import (
    look_at_view_transform, FoVPerspectiveCameras,
    RasterizationSettings, MeshRasterizer, SoftSilhouetteShader, BlendParams
)

# 设备选择
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备: {device}")
print(f"PyTorch3D 版本: {pytorch3d.__version__}")

# ==============================
# 1. 加载目标奶牛模型
# ==============================
model_path = "cow.obj" 
if not os.path.exists(model_path):
    raise FileNotFoundError("请确保 cow.obj 文件在当前目录！")

verts, faces, _ = load_obj(model_path)
faces_idx = faces.verts_idx.to(device)
verts = verts.to(device)

# 顶点归一化
verts = (verts - verts.mean(0)) / max(verts.abs().max(0)[0])
target_mesh = Meshes(verts=[verts], faces=[faces_idx])

# ==============================
# 2. 多视角相机与软光栅渲染器
# ==============================
view_count = 20
distance = 2.7
elevation = torch.zeros(view_count)
azimuth = torch.linspace(-180, 180, view_count)

R, T = look_at_view_transform(distance, elevation, azimuth)
cameras = FoVPerspectiveCameras(device=device, R=R, T=T)

# 软光栅化设置
raster_settings = RasterizationSettings(
    image_size=256,
    blur_radius=np.log(1. / 1e-4 - 1.) * 1e-4,
    faces_per_pixel=50
)

rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
shader = SoftSilhouetteShader(blend_params=BlendParams(sigma=1e-4, gamma=1e-4))

# 渲染目标剪影
target_sil = shader(rasterizer(target_mesh.extend(view_count)), target_mesh.extend(view_count))[..., 3]

# ==============================
# 3. 初始化球体与优化器
# ==============================
source_mesh = ico_sphere(4, device)
offset_verts = torch.zeros_like(source_mesh.verts_packed(), requires_grad=True)
optimizer = torch.optim.SGD([offset_verts], lr=1.0, momentum=0.9)

# 输出文件夹
out_dir = "mesh_results"
os.makedirs(out_dir, exist_ok=True)
print(f"模型将保存到: ./{out_dir}/")

# ==============================
# 4. 优化迭代循环
# ==============================
total_epochs = 300
for step in range(total_epochs):
    optimizer.zero_grad()
    
    # 应用偏移得到新模型
    current_mesh = source_mesh.offset_verts(offset_verts)
    
    # 渲染当前剪影
    pred_sil = shader(rasterizer(current_mesh.extend(view_count)), current_mesh.extend(view_count))[..., 3]
    
    # 损失计算
    sil_loss = ((pred_sil - target_sil) ** 2).mean()
    lap_loss = mesh_laplacian_smoothing(current_mesh)
    edg_loss = mesh_edge_loss(current_mesh)
    nor_loss = mesh_normal_consistency(current_mesh)
    
    # 总损失（权重微调过）
    total_loss = sil_loss + 1.0 * lap_loss + 0.1 * edg_loss + 0.01 * nor_loss
    total_loss.backward()
    optimizer.step()

    # 每20步输出一次结果
    if step % 20 == 0 or step == total_epochs - 1:
        clear_output(wait=True)
        print(f"迭代: {step:03d}/{total_epochs} | 总损失: {total_loss.item():.4f} | 剪影误差: {sil_loss.item():.4f}")
        
        # 保存模型
        v = current_mesh.verts_list()[0]
        f = current_mesh.faces_list()[0]
        save_loc = os.path.join(out_dir, f"model_step_{step:03d}.obj")
        save_obj(save_loc, v, f)
        print(f"已保存模型: {save_loc}")
        
        # 显示对比图
        plt.figure(figsize=(10, 5))
        plt.subplot(1,2,1)
        plt.imshow(target_sil[0].cpu().numpy(), cmap='gray')
        plt.title("Target Silhouette")
        plt.axis("off")
        
        plt.subplot(1,2,2)
        plt.imshow(pred_sil[0].detach().cpu().numpy(), cmap='gray')
        plt.title(f"Current Step {step}")
        plt.axis("off")
        plt.show()

print("✅ 全部优化完成！")
