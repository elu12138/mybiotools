import streamlit as st
import pandas as pd
import os
import re
import tempfile
from io import StringIO

# ==========================================
# 1. 页面基础设置
# ==========================================
st.set_page_config(page_title="Excel转FASTA工具", page_icon="🧬", layout="wide")
st.title("🧬 Excel 序列转 FASTA 工具")
st.markdown("""
这是一个将 Excel 表格数据批量转换为 FASTA 格式的工具。
上传文件后，程序会自动识别序列列，你也可以手动调整设置。
""")

# ==========================================
# 2. 核心逻辑函数 (改编自 extofa.py)
# ==========================================

@st.cache_data(show_spinner=False)
def sanitize_fasta_header(header):
    """清理FASTA标题，移除无效字符"""
    return re.sub(r'[^\w\-_\.\s]', '', str(header)).strip()

@st.cache_data(show_spinner=False)
def detect_columns(df):
    """辅助函数：自动检测序列列和标题列的默认索引"""
    cols = df.columns.tolist()
    seq_idx = 0
    header_idx = 0
    
    # 检测序列列
    seq_candidates = [i for i, col in enumerate(cols) 
                      if 'seq' in col.lower() or 'sequence' in col.lower() or 'aa' in col.lower()]
    if seq_candidates:
        seq_idx = seq_candidates[0]
        
    # 检测标题列
    header_candidates = [i for i, col in enumerate(cols) 
                         if 'name' in col.lower() or 'id' in col.lower() or 'header' in col.lower()]
    if header_candidates:
        header_idx = header_candidates[0]
        
    return seq_idx, header_idx

@st.cache_data(show_spinner=False)
def process_dataframe(df, seq_col, header_col_opt, prefix, min_l, max_l):
    """
    处理 DataFrame 并生成 FASTA 字符串内容
    """
    output_buffer = StringIO()
    valid_count = 0
    skipped_count = 0
    
    # 提取数据
    sequences = df[seq_col].dropna().astype(str).tolist()
    headers = []
    
    use_custom_header = (header_col_opt != "无 (使用自动编号)")
    if use_custom_header:
        headers = df[header_col_opt].astype(str).tolist()
    
    for i, seq in enumerate(sequences):
        # 清理序列
        seq = seq.strip().upper()
        
        # 跳过空序列
        if not seq:
            skipped_count += 1
            continue
            
        # 长度过滤
        seq_len = len(seq)
        if min_l > 0 and seq_len < min_l:
            skipped_count += 1
            continue
        if max_l > 0 and seq_len > max_l:
            seq = seq[:max_l] # 截断
        
        # 处理标题
        if use_custom_header and i < len(headers):
            header = sanitize_fasta_header(headers[i])
        else:
            header = f"{prefix}_{i+1}"
            
        # 写入 Buffer
        output_buffer.write(f">{header}\n")
        # 每行80个字符换行
        for j in range(0, len(seq), 80):
            output_buffer.write(f"{seq[j:j+80]}\n")
            
        valid_count += 1
        
    return output_buffer.getvalue(), valid_count, skipped_count

# ==========================================
# 3. 界面布局与交互
# ==========================================

# --- 侧边栏设置 ---
with st.sidebar:
    st.header("⚙️ 参数设置")
    
    sheet_name = st.text_input("工作表名称 (Sheet Name)", value="", help="留空默认读取第一个工作表")
    header_prefix = st.text_input("默认标题前缀", value="seq", help="当没有选择标题列时，生成的序列名称前缀")
    
    st.divider()
    st.subheader("长度过滤")
    min_length = st.number_input("最小长度 (0表示不限制)", min_value=0, value=0)
    max_length = st.number_input("最大长度 (0表示不限制)", min_value=0, value=0, help="超过此长度将被截断")

# --- 主区域：文件上传 ---
uploaded_file = st.file_uploader("📂 上传 Excel 文件 (.xlsx, .xls)", type=['xlsx', 'xls'])

if uploaded_file:
    try:
        # 1. 读取 Excel 文件预览
        # 如果用户指定了 sheet，尝试读取该 sheet，否则读取第0个
        sheet_arg = sheet_name if sheet_name else 0
        df = pd.read_excel(uploaded_file, sheet_name=sheet_arg)
        
        st.success(f"成功读取文件！包含 {len(df)} 行数据。")
        
        # 显示前5行预览，方便用户核对列名
        with st.expander("📊 查看数据预览", expanded=True):
            st.dataframe(df.head())

        # 2. 动态获取列名供用户选择
        all_columns = df.columns.tolist()
        default_seq_idx, default_header_idx = detect_columns(df)
        
        col1, col2 = st.columns(2)
        with col1:
            sequence_column = st.selectbox(
                "选择序列所在的列 (Sequence Column)", 
                options=all_columns,
                index=default_seq_idx
            )
        with col2:
            # 标题列选项增加一个“无”
            header_options = ["无 (使用自动编号)"] + all_columns
            # 如果检测到的header索引在范围内，则默认选中，否则选“无”
            header_default_idx = default_header_idx + 1 if default_header_idx < len(all_columns) else 0
            
            header_column = st.selectbox(
                "选择标题所在的列 (Header Column) [可选]", 
                options=header_options,
                index=header_default_idx
            )

        # 3. 执行按钮
        st.divider()
        if st.button("🚀 开始转换", type="primary"):
            with st.spinner("正在处理中..."):
                try:
                    fasta_content, count, skipped = process_dataframe(
                        df, 
                        sequence_column, 
                        header_column, 
                        header_prefix, 
                        min_length, 
                        max_length
                    )
                    
                    if count == 0:
                        st.error("未找到有效的序列数据，请检查列名选择或过滤条件。")
                    else:
                        st.balloons()
                        st.success(f"转换完成！共生成 {count} 条序列 (跳过 {skipped} 条无效/过短序列)。")
                        
                        # 生成下载文件名
                        original_name = uploaded_file.name
                        output_name = os.path.splitext(original_name)[0] + ".fasta"
                        
                        # 提供下载按钮
                        st.download_button(
                            label="📥 下载 FASTA 文件",
                            data=fasta_content,
                            file_name=output_name,
                            mime="text/plain"
                        )
                        
                        # 可选：显示结果预览
                        with st.expander("查看结果预览 (前500字符)"):
                            st.code(fasta_content[:500] + "\n...", language="text")
                            
                except Exception as e:
                    st.error(f"处理过程中发生错误: {str(e)}")
                    
    except Exception as e:
        st.error(f"读取 Excel 文件失败: {str(e)}")
        st.info("请确保上传的是有效的 Excel 文件，且工作表名称正确。")