import streamlit as st
import pandas as pd

# ==========================================
# 0. 页面配置
# ==========================================
st.set_page_config(page_title="DLKcat 数据准备工具", layout="wide", page_icon="🧬")

st.title("🧬 FASTA ➡️ DLKcat TSV 转换器")
st.markdown("""
此工具用于将大量的 FASTA 蛋白序列转换为 DLKcat 所需的 TSV 格式 (`Substrate Name`, `Substrate SMILES`, `Protein Sequence`)。
您可以**全局统一设置底物**，也可以在生成的表格中**像使用 Excel 一样手动逐行修改**。
""")

# ==========================================
# 1. 侧边栏：全局底物快捷设置
# ==========================================
@st.cache_data(show_spinner=False)
def parse_fasta_sequences(content):
    """解析 FASTA 内容, 返回序列列表 (纯函数, 可缓存)"""
    sequences = []
    current_seq = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_seq:
                sequences.append("".join(current_seq))
                current_seq = []
        else:
            current_seq.append(line)
    if current_seq:
        sequences.append("".join(current_seq))
    return sequences

with st.sidebar:
    st.header("⚙️ 快捷填充设置")
    st.info("如果您需要用同一个底物去测试所有下载的蛋白序列，请在此处填写。如果留空，则可以在右侧表格中手动填写。")
    global_sub_name = st.text_input("底物名称 (Substrate Name)", value="My_Substrate")
    global_sub_smiles = st.text_input("底物 SMILES (Substrate SMILES)", value="C1=CC=CC=C1")
    
    st.divider()
    st.markdown("**数据重置**")
    if st.button("🗑️ 清除当前数据"):
        if "dlkcat_df" in st.session_state:
            del st.session_state.dlkcat_df
        st.rerun()

# ==========================================
# 2. FASTA 输入解析区
# ==========================================
st.subheader("📂 步骤 1：输入 FASTA 序列")
col1, col2 = st.columns(2)

with col1:
    fasta_input = st.text_area("方式 A：直接粘贴 FASTA 文本", height=150, placeholder=">Sequence_1\nMASNHVTLAFAND...\n>Sequence_2\nMDLILKNASIPQ...")
with col2:
    fasta_file = st.file_uploader("方式 B：上传 .fasta / .txt 文件", type=["fasta", "txt", "fa"])

if st.button("🚀 解析序列并生成表格", type="primary"):
    content = ""
    if fasta_file is not None:
        content = fasta_file.getvalue().decode("utf-8")
    elif fasta_input.strip():
        content = fasta_input
        
    if not content.strip():
        st.error("❌ 请先粘贴或上传 FASTA 序列！")
    else:
        with st.spinner("正在解析序列..."):
            sequences = parse_fasta_sequences(content)
            
            # 构建 DataFrame 并存入 Session State 保证状态不丢失
            df = pd.DataFrame({
                "Substrate Name": [global_sub_name] * len(sequences),
                "Substrate SMILES": [global_sub_smiles] * len(sequences),
                "Protein Sequence": sequences
            })
            
            st.session_state.dlkcat_df = df
            st.success(f"✅ 成功解析 {len(sequences)} 条蛋白序列！")

# ==========================================
# 3. 可视化编辑与导出区
# ==========================================
if "dlkcat_df" in st.session_state:
    st.divider()
    st.subheader("✍️ 步骤 2：手动填写与确认底物信息")
    st.caption("💡 **操作提示**：您可以直接双击下方表格的单元格进行修改，支持类似于 Excel 的 `Ctrl+C` 和 `Ctrl+V` 批量粘贴操作。您也可以点击表头增加或删除行。")
    
    # 核心组件：可编辑的 DataFrame
    edited_df = st.data_editor(
        st.session_state.dlkcat_df, 
        num_rows="dynamic",     # 允许用户在 UI 中增删行
        use_container_width=True,
        height=400
    )
    
    st.divider()
    st.subheader("📥 步骤 3：下载最终格式")
    
    col_d1, col_d2 = st.columns([1, 3])
    with col_d1:
        # 将 DataFrame 转换为以 Tab 分隔的 TSV 格式
        tsv_data = edited_df.to_csv(sep='\t', index=False).encode('utf-8')
        
        st.download_button(
            label="💾 下载为 DLKcat TSV 文件",
            data=tsv_data,
            file_name="dlkcat_input.tsv",
            mime="text/tab-separated-values"
        )
    with col_d2:
        st.info("👆 下载后的文件可直接用记事本或 Excel 检查，格式已完全适配 DLKcat 预测规范。")