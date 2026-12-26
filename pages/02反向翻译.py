import streamlit as st
from io import StringIO

# ====================
# 1. 核心功能函数
# ====================

def parse_fasta_from_string(file_content):
    """
    解析 FASTA 格式的字符串内容
    """
    header = ''
    sequence = []
    lines = file_content.splitlines()
    
    for line in lines:
        line = line.strip()
        if not line: continue
        
        if line.startswith('>'):
            if header:
                yield header, ''.join(sequence)
                sequence = []
            header = line[1:]
        else:
            sequence.append(line)
    if header:
        yield header, ''.join(sequence)

@st.cache_data(show_spinner=False)
def reverse_complement(dna_sequence):
    """
    生成DNA序列的反向互补序列 (逻辑源自 oppo.py)
    """
    # 你的源代码中只定义了基础碱基，为了防止报错，我稍微保留了你原代码的逻辑
    complement = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C', 'N': 'N'}
    
    # 使用 get(base, 'N') 防止遇到意外字符报错
    return ''.join(complement.get(base, 'N') for base in reversed(dna_sequence.upper()))

@st.cache_data(show_spinner=False)
def translate_dna(dna_sequence):
    """
    将DNA序列翻译为氨基酸序列 (逻辑源自 oppo.py)
    """
    codon_table = {
        'ATA':'I', 'ATC':'I', 'ATT':'I', 'ATG':'M',
        'ACA':'T', 'ACC':'T', 'ACG':'T', 'ACT':'T',
        'AAC':'N', 'AAT':'N', 'AAA':'K', 'AAG':'K',
        'AGC':'S', 'AGT':'S', 'AGA':'R', 'AGG':'R',
        'CTA':'L', 'CTC':'L', 'CTG':'L', 'CTT':'L',
        'CCA':'P', 'CCC':'P', 'CCG':'P', 'CCT':'P',
        'CAC':'H', 'CAT':'H', 'CAA':'Q', 'CAG':'Q',
        'CGA':'R', 'CGC':'R', 'CGG':'R', 'CGT':'R',
        'GTA':'V', 'GTC':'V', 'GTG':'V', 'GTT':'V',
        'GCA':'A', 'GCC':'A', 'GCG':'A', 'GCT':'A',
        'GAC':'D', 'GAT':'D', 'GAA':'E', 'GAG':'E',
        'GGA':'G', 'GGC':'G', 'GGG':'G', 'GGT':'G',
        'TCA':'S', 'TCC':'S', 'TCG':'S', 'TCT':'S',
        'TTC':'F', 'TTT':'F', 'TTA':'L', 'TTG':'L',
        'TAC':'Y', 'TAT':'Y', 'TAA':'*', 'TAG':'*',
        'TGC':'C', 'TGT':'C', 'TGA':'*', 'TGG':'W',
    }

    protein = []
    # 确保大写
    dna_sequence = dna_sequence.upper()
    for i in range(0, len(dna_sequence) - 2, 3):
        codon = dna_sequence[i:i+3]
        protein.append(codon_table.get(codon, 'X'))
    return ''.join(protein)

# ====================
# 2. 界面显示逻辑
# ====================

st.set_page_config(page_title="强制反向翻译", page_icon="🔄")

st.title("🔄 DNA 强制反向互补翻译")
st.markdown("""
这个工具的功能非常直接：
它**不进行判断**，而是**强制**将上传的所有 DNA 序列先做反向互补 (Reverse Complement)，
然后再翻译成蛋白质序列。
""")

# --- 上传部分 ---
uploaded_file = st.file_uploader("请上传 FASTA 文件", type=["fasta", "fa", "txt"])

if uploaded_file is not None:
    # 读取内存中的文件
    stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
    file_content = stringio.read()
    
    st.info(f"已加载文件: {uploaded_file.name}")

    # --- 执行按钮 ---
    if st.button("开始转换 (Reverse + Translate)"):
        results_output = ""
        count = 0
        
        with st.spinner('正在进行反向互补和翻译...'):
            for header, dna in parse_fasta_from_string(file_content):
                count += 1
                
                # 1. 强制反向互补
                rc_dna = reverse_complement(dna)
                
                # 2. 翻译
                protein = translate_dna(rc_dna)
                
                # 3. 拼接结果 (保留了你原代码中的标记格式)
                results_output += f">{header} [REVERSE_COMPLEMENT_TRANSLATED]\n{protein}\n"
        
        # --- 结果展示 ---
        st.success(f"成功转换了 {count} 条序列！")
        
        st.text_area("结果预览", results_output[:500] + "...", height=200)
        
        st.download_button(
            label="📥 下载处理后的结果 (.fasta)",
            data=results_output,
            file_name=f"rc_translated_{uploaded_file.name}",
            mime="text/plain"
        )