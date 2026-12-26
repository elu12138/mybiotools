import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from io import BytesIO
import plotly.graph_objects as go # 用于画3D图

# ====================
# 1. 基础配置
# ====================

st.set_page_config(page_title="Gibbs 自由能貌图", page_icon="🏔️", layout="wide")

# 颜色映射列表
CMAPS = ['jet', 'viridis', 'plasma', 'inferno', 'magma', 'coolwarm', 'rainbow', 'nipy_spectral']

@st.cache_data(show_spinner=False)
def parse_xvg_column(content, col_idx):
    """解析 XVG 文件指定列 (纯函数, 可缓存)"""
    data = []
    for line in content.splitlines():
        line = line.strip()
        if not line.startswith(('#', '@')) and line:
            try:
                parts = line.split()
                if len(parts) > col_idx:
                    data.append(float(parts[col_idx]))
            except:
                pass
    return np.array(data)

def read_xvg_data(uploaded_file, col_idx=1):
    """读取 XVG 文件的指定列"""
    try:
        content = uploaded_file.getvalue().decode("utf-8")
        return parse_xvg_column(content, col_idx)
    except Exception as e:
        return np.array([])

# ====================
# 2. 界面布局
# ====================

st.title("🏔️ Gibbs Free Energy Landscape (FEL)")
st.markdown("""
通过两个反应坐标（如 RMSD 和 Rg）计算并绘制自由能地形图。
**核心功能：** 自动玻尔兹曼反转、高斯平滑、背景能量填充。
""")

# --- 侧边栏：参数设置 ---
with st.sidebar:
    st.header("🧮 计算参数")
    temp = st.number_input("模拟温度 (K)", value=300.0, step=10.0)
    bins = st.number_input("网格密度 (Bins)", value=100, min_value=10, max_value=500, step=10, help="网格越密，图像越细腻，但噪音可能增加")
    smooth_sigma = st.slider("高斯平滑 (Sigma)", 0.0, 3.0, 0.8, step=0.1, help="0表示不平滑。数值越大，图像越模糊圆润")
    
    st.divider()
    st.header("🎨 绘图参数")
    cmap_name = st.selectbox("配色方案", CMAPS, index=0) # 默认 jet
    max_energy_cut = st.number_input("能量上限截断 (kJ/mol)", value=0.0, help="0表示自动检测。设置此值可过滤掉极高能量区域")
    
    st.divider()
    st.info("💡 提示：X轴通常放 RMSD，Y轴通常放 Gyrate (Rg)。")

# --- 主界面：数据输入 ---
col1, col2 = st.columns(2)
with col1:
    st.subheader("1. X轴数据 (如 RMSD)")
    file_x = st.file_uploader("上传 X轴 .xvg", type=['xvg', 'xvg'], key='fx')
    label_x = st.text_input("X轴标签", "RMSD (nm)")
    
with col2:
    st.subheader("2. Y轴数据 (如 Gyrate)")
    file_y = st.file_uploader("上传 Y轴 .xvg", type=['xvg', 'xvg'], key='fy')
    label_y = st.text_input("Y轴标签", "Radius of Gyration (nm)")

# ====================
# 3. 核心计算逻辑
# ====================

if file_x and file_y:
    # 1. 读取数据
    x_data = read_xvg_data(file_x, col_idx=1)
    y_data = read_xvg_data(file_y, col_idx=1)
    
    if len(x_data) == 0 or len(y_data) == 0:
        st.error("数据读取失败，请检查文件格式。")
        st.stop()
        
    # 对齐数据长度
    min_len = min(len(x_data), len(y_data))
    x_data = x_data[:min_len]
    y_data = y_data[:min_len]
    
    st.success(f"数据加载成功！共 {min_len} 帧。正在计算自由能...")

    # 2. 计算 2D 直方图
    # 自动设定范围 (包含0点逻辑)
    range_limit = [[0, max(x_data)*1.1], [min(y_data)*0.9, max(y_data)*1.1]]
    
    hist, xedges, yedges = np.histogram2d(x_data, y_data, bins=bins, range=range_limit, density=True)

    # 3. 转换为自由能 (G = -kT * ln(P))
    kb = 0.008314 # kJ/mol/K
    with np.errstate(divide='ignore'):
        free_energy = -kb * temp * np.log(hist)

    # 4. 归零：最低能量设为0
    min_e = np.nanmin(free_energy[free_energy != np.inf])
    free_energy = free_energy - min_e

    # 5. 背景填充 (关键步骤：处理无穷大)
    # 获取有限数据的最大值
    if max_energy_cut > 0:
        fill_value = max_energy_cut
    else:
        fill_value = np.nanmax(free_energy[free_energy != np.inf])
    
    # 将 inf 替换为最大值 (让背景显色)
    free_energy_filled = np.nan_to_num(free_energy, posinf=fill_value, neginf=fill_value, nan=fill_value)
    
    # 截断超过上限的值
    free_energy_filled[free_energy_filled > fill_value] = fill_value

    # 6. 高斯平滑
    if smooth_sigma > 0:
        z_plot = gaussian_filter(free_energy_filled, sigma=smooth_sigma)
    else:
        z_plot = free_energy_filled

    # 转置矩阵以匹配 imshow 的坐标系
    z_plot = z_plot.T

    # ====================
    # 4. 可视化展示
    # ====================
    
    tab2d, tab3d = st.tabs(["🖼️ 2D 平面热图 (论文级)", "🧊 3D 交互视图 (探索级)"])
    
    # --- Tab 1: 2D Matplotlib ---
    with tab2d:
        col_plot, col_cfg = st.columns([3, 1])
        
        with col_plot:
            fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
            cmap = plt.get_cmap(cmap_name)
            
            # 绘制热图
            im = ax.imshow(
                z_plot, 
                interpolation='bicubic', 
                origin='lower',
                extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                cmap=cmap, 
                aspect='auto', 
                vmin=0, 
                vmax=fill_value
            )
            
            # 关键：设置背景色为colormap的最高值颜色 (实现红色背景)
            ax.set_facecolor(cmap(1.0))
            
            # 装饰
            cbar = plt.colorbar(im)
            cbar.set_label('Free Energy (kJ/mol)')
            ax.set_xlabel(label_x, fontsize=12)
            ax.set_ylabel(label_y, fontsize=12)
            ax.set_title(f'Gibbs Free Energy Landscape\n(T={temp}K)', fontsize=14)
            
            st.pyplot(fig)
            
        with col_cfg:
            st.markdown("#### 下载")
            # 导出图片
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=300, bbox_inches='tight')
            st.download_button(
                label="📥 下载 PNG 图片",
                data=buf.getvalue(),
                file_name="gibbs_fel_2d.png",
                mime="image/png"
            )
            
            # 导出数据矩阵
            st.markdown("#### 数据")
            if st.button("生成矩阵 CSV"):
                import pandas as pd
                df_out = pd.DataFrame(z_plot)
                st.download_button(
                    label="📥 下载矩阵数据 (CSV)",
                    data=df_out.to_csv().encode('utf-8'),
                    file_name="fel_matrix.csv",
                    mime="text/csv"
                )

    # --- Tab 2: 3D Plotly ---
    with tab3d:
        st.info("💡 鼠标左键旋转，滚轮缩放，右键平移。此视图能更直观地看到能量深井。")
        
        # 构造网格坐标
        x_mesh = (xedges[:-1] + xedges[1:]) / 2
        y_mesh = (yedges[:-1] + yedges[1:]) / 2
        
        fig_3d = go.Figure(data=[go.Surface(
            z=z_plot, 
            x=x_mesh, 
            y=y_mesh,
            colorscale=cmap_name,
            cmin=0,
            cmax=fill_value,
            contours_z=dict(show=True, usecolormap=True, highlightcolor="limegreen", project_z=True)
        )])
        
        fig_3d.update_layout(
            title='Interactive 3D Energy Landscape',
            scene=dict(
                xaxis_title=label_x,
                yaxis_title=label_y,
                zaxis_title='Free Energy (kJ/mol)',
                # 调整视角比例
                aspectratio=dict(x=1, y=1, z=0.6)
            ),
            width=800,
            height=700
        )
        
        st.plotly_chart(fig_3d, use_container_width=True)

else:
    st.info("请在上方上传两个 .xvg 文件以开始分析。")