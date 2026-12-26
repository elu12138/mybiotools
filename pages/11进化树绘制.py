import streamlit as st
from Bio import Phylo
from Bio import AlignIO
from Bio.Phylo.TreeConstruction import DistanceCalculator, DistanceTreeConstructor
from Bio.Phylo.Consensus import majority_consensus
import matplotlib.pyplot as plt
from io import StringIO
import os

# ====================
# 1. 页面配置
# ====================
st.set_page_config(page_title="在线进化树生成器 (Like MEGA)", page_icon="🌳", layout="wide")

st.title("🌳 简易进化树生成器")
st.markdown("""
这是一个基于 **Biopython** 的轻量级进化树工具，模拟 MEGA 的核心功能：
1. **距离计算**: 基于序列差异计算遗传距离。
2. **建树算法**: 支持 **Neighbor-Joining (NJ)** 和 **UPGMA**。
3. **可视化**: 交互式调整树形图并下载。

⚠️ **注意**: 为了获得准确结果，上传的 FASTA 文件建议是**已多序列比对 (Aligned)** 的文件 (所有序列长度一致)。
""")

# ====================
# 2. 功能函数
# ====================

def get_calculator(model_name):
    """获取距离计算器"""
    # 'identity' 是最基础的 p-distance (差异百分比)
    # 'blosum62' 等矩阵适用于蛋白
    return DistanceCalculator(model_name)

@st.cache_data(show_spinner=False)
def calculate_distance_matrix(alignment, model):
    """计算距离矩阵 (耗时瓶颈, 缓存; alignment 需可哈希, 由 AlignIO 对象传入)"""
    calculator = get_calculator(model)
    return calculator.get_distance(alignment)

def build_tree(alignment, algorithm, model):
    """构建进化树 (距离矩阵走缓存, 建树本身很快)"""
    # 1. 计算距离矩阵 (缓存)
    dm = calculate_distance_matrix(alignment, model)
    
    # 2. 构建树
    constructor = DistanceTreeConstructor()
    if algorithm == "Neighbor-Joining (NJ)":
        tree = constructor.nj(dm)
    else:
        tree = constructor.upgma(dm)
    return tree, dm

# ====================
# 3. 侧边栏设置
# ====================
with st.sidebar:
    st.header("⚙️ 参数设置")
    
    # 建树方法
    tree_method = st.selectbox(
        "建树算法 (Method)",
        ["Neighbor-Joining (NJ)", "UPGMA"],
        index=0,
        help="NJ 是最常用的基于距离的建树方法；UPGMA 假设进化速率恒定。"
    )
    
    # 替换模型
    # Biopython 的 DistanceCalculator 支持 'identity' (p-distance), 'blosum62', 'trans' 等
    model_option = st.selectbox(
        "替代模型 (Model)",
        ["identity", "blosum62", "hoxd70"],
        index=0,
        help="'identity' 适用于 DNA 或 简单蛋白比对 (p-distance)。'blosum62' 专用于蛋白质。"
    )
    
    st.markdown("---")
    st.subheader("🎨 绘图选项")
    
    # 绘图尺寸
    fig_height = st.slider("图片高度", 5, 50, 10)
    fig_width = st.slider("图片宽度", 5, 30, 10)
    
    # 字体大小
    font_size = st.slider("字体大小", 6, 20, 10)
    
    # 是否显示分支长度
    show_branch_length = st.checkbox("显示分支长度", value=True)

# ====================
# 4. 主界面逻辑
# ====================

uploaded_file = st.file_uploader("📂 上传已比对的 FASTA 文件", type=["fasta", "fa", "txt"])

if uploaded_file is not None:
    try:
        # 读取文件
        stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
        # 尝试读取为对齐序列 (Alignment)
        # 注意：Biopython 的 AlignIO 要求所有序列长度必须一致
        alignment = AlignIO.read(stringio, "fasta")
        
        st.success(f"✅ 成功读取文件！包含 {len(alignment)} 条序列，长度为 {alignment.get_alignment_length()} bp。")
        
        # --- 步骤 1: 距离矩阵预览 ---
        with st.expander("查看距离矩阵 (Distance Matrix)"):
            dm = calculate_distance_matrix(alignment, model_option)
            st.text(dm)
        
        # --- 步骤 2: 构建并绘制进化树 ---
        st.subheader("🧬 进化树可视化")
        
        tree, _ = build_tree(alignment, tree_method, model_option)
        
        # 简单的定根 (Midpoint rooting) - 让树看起来更平衡
        tree.root_at_midpoint()
        
        # 使用 Matplotlib 绘图
        fig = plt.figure(figsize=(fig_width, fig_height))
        ax = fig.add_subplot(1, 1, 1)
        
        # Biopython 绘图
        Phylo.draw(
            tree, 
            axes=ax, 
            do_show=False, 
            branch_labels=None if not show_branch_length else lambda c: round(c.branch_length, 4) if c.branch_length else "",
            label_func=lambda x: x.name  # 显示名称
        )
        
        # 调整字体
        plt.rcParams.update({'font.size': font_size})
        plt.xlabel("Branch Length (Substitutions per site)")
        plt.title(f"Phylogenetic Tree ({tree_method})")
        
        st.pyplot(fig)
        
        # --- 步骤 3: 下载选项 ---
        col1, col2 = st.columns(2)
        
        # 下载 Newick 格式 (标准树文件)
        newick_io = StringIO()
        Phylo.write(tree, newick_io, "newick")
        with col1:
            st.download_button(
                label="📥 下载 Newick 文件 (.nwk)",
                data=newick_io.getvalue(),
                file_name="tree.nwk",
                mime="text/plain"
            )
            st.caption("Newick 格式可导入 MEGA, iTOL 等专业软件进行二次编辑。")
            
        # 下载图片
        # 注意：Streamlit 中 matplotlib 保存图片需要一些处理，这里简化为提示用户右键保存或截屏，
        # 或者可以使用 BytesIO 保存 fig
        from io import BytesIO
        img_buf = BytesIO()
        fig.savefig(img_buf, format='png', dpi=300, bbox_inches='tight')
        with col2:
            st.download_button(
                label="🖼️ 下载高清图片 (.png)",
                data=img_buf.getvalue(),
                file_name="phylogenetic_tree.png",
                mime="image/png"
            )

    except ValueError as e:
        st.error(f"❌ 错误: 读取对齐文件失败。请确保上传的是**已对齐 (Aligned)** 的 FASTA 文件（所有序列长度必须相同）。")
        st.error(f"详细报错: {e}")
        
    except Exception as e:
        st.error(f"发生未知错误: {e}")

else:
    # 提供一个示例数据供测试
    st.info("👋 请上传 FASTA 文件开始。如果没有文件，可以将以下内容保存为 `example.fasta` 进行测试：")
    st.code(""">SeqA
ATGCGTACGTAGCTAGCTAGCTAGCTAGCT
>SeqB
ATGCGTACGTAGCTAGCTAGCTAGCTAGCA
>SeqC
ATGCGTACGTAGCTAGCTAGCTAGCTAGGG
>SeqD
ATGCGTACGTAGCTAGCTAGCTAGCTATTT
""", language="text")