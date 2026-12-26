import streamlit as st
from io import StringIO
import re

# ====================
# 1. 核心数据与字典 (已升级为多物种支持)
# ====================

# 标准密码子表 (DNA -> Protein, 用于正向翻译)
CODON_TABLE = {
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

# [NEW] 多物种最优密码子表 (Protein -> DNA)
# 这里的逻辑是：选择该物种中频率最高的密码子作为对应氨基酸的翻译结果
ORGANISM_CODON_SETS = {
    "标准/通用 (Standard)": {
        'A': 'GCG', 'C': 'TGC', 'D': 'GAT', 'E': 'GAA', 'F': 'TTC',
        'G': 'GGC', 'H': 'CAT', 'I': 'ATT', 'K': 'AAA', 'L': 'CTG',
        'M': 'ATG', 'N': 'AAC', 'P': 'CCG', 'Q': 'CAG', 'R': 'CGT',
        'S': 'AGC', 'T': 'ACC', 'V': 'GTG', 'W': 'TGG', 'Y': 'TAT', '*': 'TAA'
    },
    "大肠杆菌 (E. coli K12)": {
        'A': 'GCG', 'C': 'TGC', 'D': 'GAT', 'E': 'GAA', 'F': 'TTC',
        'G': 'GGC', 'H': 'CAT', 'I': 'ATT', 'K': 'AAA', 'L': 'CTG',
        'M': 'ATG', 'N': 'AAC', 'P': 'CCG', 'Q': 'CAG', 'R': 'CGC', # R不同
        'S': 'AGC', 'T': 'ACC', 'V': 'GTG', 'W': 'TGG', 'Y': 'TAT', '*': 'TAA'
    },
    "人类 (Homo sapiens)": {
        'A': 'GCC', 'C': 'TGC', 'D': 'GAC', 'E': 'GAG', 'F': 'TTC',
        'G': 'GGC', 'H': 'CAC', 'I': 'ATC', 'K': 'AAG', 'L': 'CTG',
        'M': 'ATG', 'N': 'AAC', 'P': 'CCC', 'Q': 'CAG', 'R': 'CGG',
        'S': 'AGC', 'T': 'ACC', 'V': 'GTG', 'W': 'TGG', 'Y': 'TAC', '*': 'TGA'
    },
    "酿酒酵母 (S. cerevisiae)": {
        'A': 'GCT', 'C': 'TGT', 'D': 'GAT', 'E': 'GAA', 'F': 'TTC',
        'G': 'GGT', 'H': 'CAT', 'I': 'ATT', 'K': 'AAG', 'L': 'TTG',
        'M': 'ATG', 'N': 'AAC', 'P': 'CCA', 'Q': 'CAA', 'R': 'AGA',
        'S': 'TCT', 'T': 'ACT', 'V': 'GTT', 'W': 'TGG', 'Y': 'TAC', '*': 'TAA'
    }
}

# ====================
# 2. 核心清洗与解析函数
# ====================

def parse_fasta_str(content):
    """解析字符串形式的FASTA"""
    header = ''
    sequence = []
    lines = content.strip().splitlines()
    
    for line in lines:
        line = line.strip()
        if not line: continue
        
        if line.startswith('>'):
            if header or sequence:
                yield header if header else "User_Input", ''.join(sequence)
                sequence = []
            header = line[1:].strip()
        else:
            sequence.append(line)
            
    if header or sequence:
        yield header if header else "User_Input_Sequence", ''.join(sequence)

def clean_dna_sequence(raw_seq):
    """DNA 深度清洗"""
    seq = raw_seq.upper()
    seq = seq.replace('U', 'T')
    seq = re.sub(r'[^ATCGN]', '', seq)
    return seq

@st.cache_data(show_spinner=False)
def clean_protein_sequence(raw_seq):
    """蛋白 深度清洗"""
    seq = raw_seq.upper()
    seq = re.sub(r'[^ACDEFGHIKLMNPQRSTVWY*]', '', seq)
    return seq

@st.cache_data(show_spinner=False)
def reverse_complement(dna_sequence):
    """DNA反向互补"""
    complement = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C', 
                  'N': 'N', 'R': 'Y', 'Y': 'R', 'S': 'S', 
                  'W': 'W', 'K': 'M', 'M': 'K', 'B': 'V', 
                  'D': 'H', 'H': 'D', 'V': 'B'}
    return ''.join(complement.get(base, 'N') for base in reversed(dna_sequence))

@st.cache_data(show_spinner=False)
def translate_dna_to_protein(dna_sequence):
    """DNA -> 蛋白 (通用)"""
    protein = []
    clean_seq = clean_dna_sequence(dna_sequence)
    for i in range(0, len(clean_seq) - 2, 3):
        codon = clean_seq[i:i+3]
        protein.append(CODON_TABLE.get(codon, 'X'))
    return ''.join(protein)

# [MODIFIED] 现在接收 codon_table 参数
@st.cache_data(show_spinner=False)
def translate_protein_to_dna(protein_sequence, codon_table):
    """蛋白 -> DNA (基于选定物种)"""
    dna = []
    clean_seq = clean_protein_sequence(protein_sequence)
    
    for aa in clean_seq:
        # 使用传入的 codon_table，如果找不到默认 NNN
        dna.append(codon_table.get(aa, 'NNN'))
    return ''.join(dna)

# ====================
# 3. 业务逻辑处理
# ====================

# --- 模式 A: 简易双向 ---
def smart_dna_process(header, dna):
    clean_seq = clean_dna_sequence(dna)
    
    p_fwd = translate_dna_to_protein(clean_seq)
    if p_fwd.startswith('M'):
        return f">{header}_Simple [FORWARD]\n{p_fwd}"
    
    dna_rc = reverse_complement(clean_seq)
    p_rc = translate_dna_to_protein(dna_rc)
    
    if p_rc.startswith('M'):
        return f">{header}_Simple [REVERSE_COMPLEMENT]\n{p_rc}"
    else:
        return f">{header}_Simple [RC_NO_M]\n{p_rc}"

# --- 模式 B: 6框自动筛选 ---
def get_best_orf(header, dna):
    clean_seq = clean_dna_sequence(dna)
    frames = []
    dna_rc = reverse_complement(clean_seq)

    for i in range(3):
        seq = translate_dna_to_protein(clean_seq[i:])
        frames.append({'dir': f'Fwd_{i+1}', 'full_trans': seq})
    
    for i in range(3):
        seq = translate_dna_to_protein(dna_rc[i:])
        frames.append({'dir': f'Rev_{i+1}', 'full_trans': seq})

    candidates = []
    for f in frames:
        seq = f['full_trans']
        matches = re.finditer(r'(M[^*]*)', seq)
        found_orf = False
        for m in matches:
            found_orf = True
            candidates.append({
                'dir': f['dir'], 'seq': m.group(1), 'len': len(m.group(1)), 'type': 'Valid_ORF'
            })
        if not found_orf:
             candidates.append({
                'dir': f['dir'], 'seq': seq, 'len': len(seq), 'type': 'Raw_Frame'
            })

    if not candidates:
        return f">{header}_ORF [NO_RESULT]\n"

    candidates.sort(key=lambda x: (1 if x['type']=='Valid_ORF' else 0, x['len']), reverse=True)
    best = candidates[0]
    
    info_tag = f"Frame:{best['dir']} | Len:{best['len']}aa"
    if best['type'] == 'Raw_Frame':
        info_tag += " | Warning:No_Start_Codon"
        
    return f">{header}_ORF [{info_tag}]\n{best['seq']}"

# --- 模式 C: 反向翻译 [MODIFIED] ---
def back_translate_process(header, seq, codon_table, organism_name):
    clean_seq = clean_protein_sequence(seq)
    # 传入用户选择的 codon_table
    dna_seq = translate_protein_to_dna(clean_seq, codon_table)
    return f">{header}_BackTrans [Organism:{organism_name}]\n{dna_seq}"

# [MODIFIED] 增加 codon_table 和 organism_name 参数
@st.cache_data(show_spinner=False)
def process_multi_mode(header, seq, active_modes, codon_table, organism_name):
    results = []
    
    # 模式 A: DNA -> Protein
    if 'simple' in active_modes:
        try:
            results.append(smart_dna_process(header, seq))
        except Exception as e:
            results.append(f">{header} [Simple Error] {e}")

    # 模式 B: ORF
    if 'orf' in active_modes:
        try:
            results.append(get_best_orf(header, seq))
        except Exception as e:
            results.append(f">{header} [ORF Error] {e}")

    # 模式 C: Protein -> DNA (需要 codon_table)
    if 'back' in active_modes:
        try:
            # 传递 codon_table
            results.append(back_translate_process(header, seq, codon_table, organism_name))
        except Exception as e:
            results.append(f">{header} [BackTrans Error] {e}")
                
    return "\n".join(results)

# ====================
# 4. 界面显示逻辑 (UI)
# ====================

st.set_page_config(page_title="生物序列多模态转换器 v2.1", page_icon="🧬", layout="wide")

st.title("🧬 生物序列多模态转换器 v2.1")
st.markdown("""
**增强功能：** * 支持 **密码子优化**（针对反向翻译）。
* 支持 **自动清洗** 输入文本（自动移除空格、换行、数字索引）。
* 支持 **RNA自动转DNA**。
""")

# --- 侧边栏 ---
with st.sidebar:
    st.header("⚙️ 功能选择")
    active_modes = []
    
    st.caption("正向翻译 (DNA -> Protein)")
    if st.checkbox("简易双向翻译", value=True):
        active_modes.append('simple')
    if st.checkbox("6框 ORF 自动筛选"):
        active_modes.append('orf')
    
    st.divider()
    
    st.caption("反向翻译 (Protein -> DNA)")
    # [NEW] 密码子表选择器
    is_back_active = st.checkbox("反向翻译")
    if is_back_active:
        active_modes.append('back')
        st.markdown("👇 **选择目标物种 (密码子优化):**")
        selected_organism = st.selectbox(
            "选择物种:",
            options=list(ORGANISM_CODON_SETS.keys()),
            index=0
        )
        # 获取选中的密码子表
        current_codon_table = ORGANISM_CODON_SETS[selected_organism]
    else:
        # 默认值，防止未勾选时报错，虽然不会用到
        selected_organism = "Standard"
        current_codon_table = ORGANISM_CODON_SETS["标准/通用 (Standard)"]

    st.divider()
    st.success(f"✅ 输入清洗已激活")

# --- 主界面 ---
tab1, tab2 = st.tabs(["📝 文本直接输入", "📂 批量文件上传"])

# === Tab 1 ===
with tab1:
    st.subheader("智能文本处理")
    text_input = st.text_area("输入序列:", height=200, 
        placeholder=">Seq1\nATG CGT AAA (支持 DNA 或 蛋白序列)")
    
    if st.button("开始转换", key="btn_text"):
        if not text_input.strip():
            st.error("⚠️ 请输入内容！")
        elif not active_modes:
            st.error("⚠️ 请至少勾选一种模式！")
        else:
            results = []
            for head, seq in parse_fasta_str(text_input):
                if not seq: continue
                # 执行处理，传入密码子表参数
                res = process_multi_mode(head, seq, active_modes, current_codon_table, selected_organism)
                results.append(res)
            
            final_text = "\n".join(results)
            st.success("转换完成！")
            st.text_area("输出结果:", value=final_text, height=200)
            st.download_button("下载结果 (.fasta)", data=final_text, file_name="result.fasta")

# === Tab 2 ===
with tab2:
    st.subheader("批量文件处理")
    uploaded_file = st.file_uploader("上传文件", type=["fasta", "fa", "txt"])

    if uploaded_file and st.button("开始批量处理", key="btn_file"):
        if not active_modes:
            st.error("请至少选择一种模式！")
        else:
            stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
            results_list = []
            count = 0
            
            with st.spinner('正在处理...'):
                for header, seq in parse_fasta_str(stringio.read()):
                    count += 1
                    res = process_multi_mode(header, seq, active_modes, current_codon_table, selected_organism)
                    results_list.append(res)
            
            final_output = "\n".join(results_list)
            st.success(f"处理完成！共 {count} 条序列。")
            st.download_button("下载完整结果", data=final_output, file_name=f"processed_{uploaded_file.name}")