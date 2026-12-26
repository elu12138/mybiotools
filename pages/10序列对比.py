import streamlit as st
import pandas as pd
import difflib

# ====================
# 1. 基础数据：氨基酸理化性质字典
# ====================
# 用于判断突变是否改变了氨基酸的化学性质
AA_PROPERTIES = {
    'A': {'name': 'Alanine', 'type': 'Non-polar', 'charge': 'Neutral'},
    'V': {'name': 'Valine', 'type': 'Non-polar', 'charge': 'Neutral'},
    'L': {'name': 'Leucine', 'type': 'Non-polar', 'charge': 'Neutral'},
    'I': {'name': 'Isoleucine', 'type': 'Non-polar', 'charge': 'Neutral'},
    'P': {'name': 'Proline', 'type': 'Non-polar', 'charge': 'Neutral'},
    'F': {'name': 'Phenylalanine', 'type': 'Non-polar', 'charge': 'Neutral'},
    'W': {'name': 'Tryptophan', 'type': 'Non-polar', 'charge': 'Neutral'},
    'M': {'name': 'Methionine', 'type': 'Non-polar', 'charge': 'Neutral'},
    'G': {'name': 'Glycine', 'type': 'Non-polar', 'charge': 'Neutral'},
    'S': {'name': 'Serine', 'type': 'Polar', 'charge': 'Neutral'},
    'T': {'name': 'Threonine', 'type': 'Polar', 'charge': 'Neutral'},
    'C': {'name': 'Cysteine', 'type': 'Polar', 'charge': 'Neutral'},
    'Y': {'name': 'Tyrosine', 'type': 'Polar', 'charge': 'Neutral'},
    'N': {'name': 'Asparagine', 'type': 'Polar', 'charge': 'Neutral'},
    'Q': {'name': 'Glutamine', 'type': 'Polar', 'charge': 'Neutral'},
    'D': {'name': 'Aspartic Acid', 'type': 'Acidic', 'charge': 'Negative'},
    'E': {'name': 'Glutamic Acid', 'type': 'Acidic', 'charge': 'Negative'},
    'K': {'name': 'Lysine', 'type': 'Basic', 'charge': 'Positive'},
    'R': {'name': 'Arginine', 'type': 'Basic', 'charge': 'Positive'},
    'H': {'name': 'Histidine', 'type': 'Basic', 'charge': 'Positive'},
    '-': {'name': 'Gap', 'type': 'None', 'charge': 'None'}, # 占位符
    'X': {'name': 'Unknown', 'type': 'Unknown', 'charge': 'Unknown'}
}

# ====================
# 2. 核心比对逻辑
# ====================

@st.cache_data(show_spinner=False)
def align_and_compare(seq1, seq2):
    """
    使用 difflib 进行序列比对，处理不同长度的情况 (Indels)
    """
    s = difflib.SequenceMatcher(None, seq1, seq2)
    
    display_seq1 = []
    display_seq2 = []
    display_match = [] 
    
    mutations = [] 
    
    for opcode, a0, a1, b0, b1 in s.get_opcodes():
        sub_seq1 = seq1[a0:a1]
        sub_seq2 = seq2[b0:b1]
        
        if opcode == 'equal':
            display_seq1.append(sub_seq1)
            display_seq2.append(sub_seq2)
            display_match.append("*" * len(sub_seq1))
            
        elif opcode == 'replace': # 替换突变 (重点修复：强制长度对齐)
            max_len = max(len(sub_seq1), len(sub_seq2))
            pad_seq1 = sub_seq1.ljust(max_len, '-')
            pad_seq2 = sub_seq2.ljust(max_len, '-')
            
            display_seq1.append(pad_seq1)
            display_seq2.append(pad_seq2)
            display_match.append(" " * max_len)
            
            # 记录详细突变
            for i in range(max_len):
                res1 = pad_seq1[i]
                res2 = pad_seq2[i]
                
                # 安全获取属性
                prop1 = AA_PROPERTIES.get(res1, AA_PROPERTIES['X'])
                prop2 = AA_PROPERTIES.get(res2, AA_PROPERTIES['X'])
                
                if res1 == '-':
                    mutations.append({
                        "Type": "Insertion",
                        "Position (Seq1)": f"After {a0}",
                        "From": "-",
                        "To": res2,
                        "Property Change": "Gain of Sequence",
                        "Impact": "Indel"
                    })
                elif res2 == '-':
                    mutations.append({
                        "Type": "Deletion",
                        "Position (Seq1)": str(a0 + i + 1),
                        "From": res1,
                        "To": "-",
                        "Property Change": "Loss of Sequence",
                        "Impact": "Indel"
                    })
                else:
                    impact = "Conservative" if prop1['type'] == prop2['type'] else "Radical"
                    mutations.append({
                        "Type": "Substitution",
                        "Position (Seq1)": str(a0 + i + 1),
                        "From": res1,
                        "To": res2,
                        "Property Change": f"{prop1['type']} -> {prop2['type']}",
                        "Impact": impact
                    })
                
        elif opcode == 'delete': # 缺失
            display_seq1.append(sub_seq1)
            display_seq2.append("-" * len(sub_seq1))
            display_match.append(" " * len(sub_seq1))
            mutations.append({
                "Type": "Deletion",
                "Position (Seq1)": f"{a0+1}-{a1}",
                "From": sub_seq1,
                "To": "-",
                "Property Change": "Loss of Sequence",
                "Impact": "Indel"
            })
            
        elif opcode == 'insert': # 插入
            display_seq1.append("-" * len(sub_seq2))
            display_seq2.append(sub_seq2)
            display_match.append(" " * len(sub_seq2))
            mutations.append({
                "Type": "Insertion",
                "Position (Seq1)": f"After {a0}",
                "From": "-",
                "To": sub_seq2,
                "Property Change": "Gain of Sequence",
                "Impact": "Indel"
            })

    aligned_seq1 = "".join(display_seq1)
    aligned_seq2 = "".join(display_seq2)
    aligned_match = "".join(display_match)
    
    # 计算一致性
    matches = aligned_match.count("*")
    total_len = len(aligned_seq1)
    identity = (matches / total_len) * 100 if total_len > 0 else 0
    
    return aligned_seq1, aligned_seq2, aligned_match, mutations, identity

# ====================
# 3. Streamlit 界面
# ====================

st.set_page_config(page_title="ProCompare 序列比对", page_icon="🔬", layout="wide")

st.title("🔬 蛋白质序列比对与突变分析")
st.markdown("不仅支持**点突变**检测，还能自动进行序列比对以处理**插入和缺失**，并分析氨基酸**理化性质**的改变。")

# 侧边栏说明
with st.sidebar:
    st.header("图例说明")
    st.markdown("""
    * **Conservative (保守突变)**: 氨基酸性质未变 (如 疏水 -> 疏水)，通常对结构影响较小。
    * **Radical (激进突变)**: 氨基酸性质改变 (如 疏水 -> 带电)，可能破坏蛋白功能。
    * **Indel**: 插入或缺失。
    """)

# 输入区域
col1, col2 = st.columns(2)
with col1:
    seq1_input = st.text_area("输入序列 1 (参考序列):", height=150, placeholder="例如: MKVLV...")
with col2:
    seq2_input = st.text_area("输入序列 2 (突变序列):", height=150, placeholder="例如: MKILV... (允许长度不同)")

# 示例按钮
if st.button("填入示例数据"):
    seq1_input = "MKVLVINGFGRIGRLVTRAAFNSGKVDIVAINDPFIDLNYMVYMFQYDSTHGKFHGTVKAENGKLVINGNPITIFQERDPSKIKWGDAGAEYVVESTGVFTTMEKAGAHLQGGAKRVIISAPSADAPMFVMGVNHEKYDNSLKIVSNASCTTNCLAPLAKVIHDNFGIVEGLMTTVHAITATQKTVDGPSGKLWRDGRGALQNIIPASTGAAKAVGKVIPELNGKLTGMAFRVPTANVSVVDLTCRLEKPAKYDDIKKVVKQASEGPLKGILGYTEHQVVSSDFNSDTHSSTFDAGAGIALNDHFVKLISWYDNEFGYSNRVVDLMVHMASKE"
    seq2_input = "MKILVINGFGRIGRLVTRAAFNSGKVDIVAINDPFIDLNYMVYMFQYDSTHGKFHGTVKAENGKLVINGNPITIFQERDPSKIKWGDAGAEYVVESTGVFTTMEKAGAHLQGGAKRVIISAPSADAPMFVMGVNHEKYDNSLKIVSNASCTTNCLAPLAKVIHDNFGIVEGLMTTVHAITATQKTVDGPSGKLWRDGRGALQNIIPASTGAAKAVGKVIPELNGKLTGMAFRVPTANVSVVDLTCRLEKPAKYDDIKKVVKQASEGPLKGILGYTEHQVVSSDFNSDTHSSTFDAGAGIALNDHFVKLISWYDNEFGYSNRVVDLMVHMASKEA"
    st.rerun()

if st.button("开始比对", type="primary"):
    if not seq1_input or not seq2_input:
        st.error("请确保两个输入框都有内容。")
    else:
        # 清理输入（去空格、转大写）
        s1 = seq1_input.upper().replace("\n", "").replace(" ", "").strip()
        s2 = seq2_input.upper().replace("\n", "").replace(" ", "").strip()
        
        with st.spinner("正在进行比对与分析..."):
            a_seq1, a_seq2, a_match, mutations, identity = align_and_compare(s1, s2)
            
            # --- 结果展示区 ---
            st.divider()
            
            # 1. 概览指标
            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("序列一致性 (Identity)", f"{identity:.2f}%")
            m_col2.metric("发现差异点", f"{len(mutations)} 个")
            m_col3.metric("比对后总长度", f"{len(a_seq1)} bp")
            
            # 2. 可视化比对图 (Highlight)
            st.subheader("🧬 序列比对视图")
            st.caption("每行显示 60 个字符。红色代表差异，白色代表一致。")
            
            # 将长序列分段显示，用 HTML 渲染颜色
            chunk_size = 60
            for i in range(0, len(a_seq1), chunk_size):
                sub1 = a_seq1[i:i+chunk_size]
                sub2 = a_seq2[i:i+chunk_size]
                
                html_str = "<div style='font-family: monospace; line-height: 1.2; margin-bottom: 10px;'>"
                
                # Seq 1
                html_str += "<div>Seq1: "
                # 【优化点】使用 zip 安全遍历，避免 IndexError
                for char1, char2 in zip(sub1, sub2):
                    bg = "#ffcccc" if char1 != char2 else "white"
                    html_str += f"<span style='background-color:{bg};'>{char1}</span>"
                html_str += "</div>"
                
                # Seq 2
                html_str += "<div>Seq2: "
                for char1, char2 in zip(sub1, sub2):
                    bg = "#ffcccc" if char1 != char2 else "white"
                    html_str += f"<span style='background-color:{bg};'>{char2}</span>"
                html_str += "</div></div>"
                
                st.markdown(html_str, unsafe_allow_html=True)
            
            # 3. 详细突变表
            st.subheader("📊 突变详细分析表")
            if mutations:
                df = pd.DataFrame(mutations)
                
                # 根据 Impact 着色
                def color_impact(val):
                    color = 'red' if val == 'Radical' or 'Indel' in val else 'orange'
                    return f'color: {color}'

                # 兼容不同版本的 pandas (新版本使用 map，旧版本使用 applymap)
                try:
                    styled_df = df.style.map(color_impact, subset=['Impact'])
                except AttributeError:
                    styled_df = df.style.applymap(color_impact, subset=['Impact'])

                st.dataframe(styled_df, use_container_width=True)
                
                # 下载按钮
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 下载突变分析报告 (CSV)",
                    csv,
                    "mutation_report.csv",
                    "text/csv",
                    key='download-csv'
                )
            else:
                st.success("两条序列完全一致！")