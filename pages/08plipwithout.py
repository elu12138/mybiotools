import streamlit as st
import os
import tempfile
import sys
import subprocess
from pathlib import Path
import time

# ==========================================
# 1. 基础配置
# ==========================================
st.set_page_config(page_title="PyMOL 交互工作台", page_icon="🎮", layout="wide")

st.title("🎮 PyMOL 交互式工作台")
st.markdown("""
**设计理念**：
代码负责 **“预处理”** (格式转换、风格美化、寻找结合位点)，然后打开 PyMOL 窗口。
你负责 **“艺术创作”** (旋转视角、微调标签、按下快门)。
""")

# ==========================================
# 2. 侧边栏
# ==========================================
with st.sidebar:
    st.header("1. PyMOL 设置")
    
    default_path = "pymol"
    possible_paths = [
        r"C:\Program Files\PyMOL\PyMOLWin.exe",
        r"C:\Program Files (x86)\PyMOL\PyMOLWin.exe",
        os.path.expanduser(r"~\AppData\Local\Schrodinger\PyMOL2\PyMOLWin.exe")
    ]
    for p in possible_paths:
        if os.path.exists(p):
            default_path = p
            break
            
    pymol_path = st.text_input("PyMOLWin.exe 路径", value=default_path)
    
    st.header("2. 预设风格")
    manual_ligand = st.text_input("配体残基名 (必填)", value="UNK", help="例如 UNK, LIG, DRG")
    pocket_dist = st.slider("口袋范围 (Å)", 3.0, 8.0, 5.0)
    hbond_cutoff = st.slider("氢键计算阈值 (Å)", 2.5, 4.0, 3.5)
    
    st.divider()
    st.info("""
    **💡 操作小贴士**
    1. **旋转**: 左键拖动
    2. **平移**: 中键按住拖动
    3. **缩放**: 右键按住拖动
    4. **移动标签**: 按住 Ctrl + 右键拖动标签
    """)

# ==========================================
# 3. 核心逻辑
# ==========================================

def convert_to_pdb(input_full_path, ext):
    """调用 OpenBabel 转换格式"""
    try:
        work_dir = os.path.dirname(input_full_path)
        base_name = os.path.basename(input_full_path)
        out_name = base_name + ".converted.pdb"
        ext_name = ext.replace('.', '')
        
        cmd = ["obabel", f"-i{ext_name}", base_name, "-opdb", "-O", out_name]
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        
        subprocess.run(cmd, capture_output=True, text=True, startupinfo=si, cwd=work_dir)
        
        out_full_path = os.path.join(work_dir, out_name)
        if not os.path.exists(out_full_path):
            return None, "转换失败"
        return out_full_path, None
    except Exception as e:
        return None, str(e)

def launch_pymol_interactive(work_dir, pdb_filename, cfg):
    try:
        pml_filename = "start_session.pml"
        lig_name = cfg['manual_ligand'] if cfg['manual_ligand'] else "UNK"

        # === 构建初始化脚本 ===
        # 注意：这里我们不做 ray 和 png，只做 setup
        cmds = [
            "reinitialize",
            f"load {pdb_filename}, complex",
            "bg_color white",
            "hide all",
            
            # 1. 场景搭建
            "show cartoon, complex",
            "color white, complex",
            "set cartoon_transparency, 0.3",
            
            # 2. 选中配体
            f"select ligand, resn {lig_name}",
            "show sticks, ligand",
            "color green, ligand",
            "util.cbag ligand",
            "set stick_radius, 0.3, ligand",
            
            # 3. 选中口袋
            f"select pocket, byres (polymer within {cfg['pocket_dist']} of ligand)",
            "show sticks, pocket",
            "util.cbac pocket",
            "set stick_radius, 0.15, pocket",
            "hide (h. and (e. c extend 1))", # 隐藏口袋上的非极性氢
            
            # 4. 计算并显示氢键 (预设好，方便你看)
            f"dist hbonds, ligand, pocket, {cfg['hbond_cutoff']}, mode=2",
            "color magenta, hbonds",
            "set dash_radius, 0.15",
            "hide labels, hbonds", # 距离数字默认隐藏，想看自己在右侧点 show
            
            # 5. 初始标签 (你可以手动移)
            "label pocket and name CA, '%s-%s' % (resn, resi)",
            "set label_size, 18",
            "set label_color, black",
            "set label_font_id, 7",
            
            # 6. 视角初始化
            "zoom ligand, 5",
            "orient ligand",
            "deselect"
        ]
        
        # 写入脚本
        pml_path = os.path.join(work_dir, pml_filename)
        with open(pml_path, "w") as f:
            f.write("\n".join(cmds))
            
        # === 关键修改：使用 Popen 异步启动 ===
        # 我们不等待 PyMOL 关闭，而是启动它就完事了
        cmd = [cfg['pymol_path'], pml_filename] # 注意：去掉了 -q (安静模式) 和 -c (命令行模式)
        
        subprocess.Popen(cmd, cwd=work_dir)
        
        return True, "PyMOL 已启动！"

    except Exception as e:
        return False, str(e)

# ==========================================
# 4. 主流程
# ==========================================
col1, col2 = st.columns([1, 2])

with col1:
    uploaded_file = st.file_uploader("上传 PDB/PDBQT", type=["pdb", "pdbqt"])

if uploaded_file:
    # 临时目录
    work_dir = tempfile.mkdtemp()
    
    ext = Path(uploaded_file.name).suffix.lower()
    input_path = os.path.join(work_dir, "input" + ext)
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getvalue())
    
    # 格式转换
    target_pdb = input_path
    if ext != ".pdb":
        with st.spinner("格式转换..."):
            conv_path, err = convert_to_pdb(input_path, ext)
            if err:
                st.error(err)
                st.stop()
            target_pdb = conv_path
            
    with col2:
        st.write("### 准备就绪")
        st.write(f"文件已处理: `{os.path.basename(target_pdb)}`")
        
        if st.button("🚀 启动 PyMOL 开始创作", type="primary"):
            cfg = {
                'pymol_path': pymol_path,
                'manual_ligand': manual_ligand.strip(),
                'pocket_dist': pocket_dist,
                'hbond_cutoff': hbond_cutoff
            }
            
            success, msg = launch_pymol_interactive(work_dir, os.path.basename(target_pdb), cfg)
            
            if success:
                st.balloons()
                st.success("PyMOL 窗口正在打开... 请在任务栏查看。")
                st.markdown("""
                ---
                ### 📸 如何获得最佳截图？
                
                PyMOL 打开后，请按以下步骤操作：
                
                1.  **调整视角**：用鼠标左键旋转，右键缩放，找到最帅的角度。
                2.  **移动标签**：
                    * 右下角看到 **"Mouse Mode"** 吗？
                    * 点击它，直到显示 **"Editing"** 模式。
                    * 按住 **Ctrl + 鼠标右键** 拖动标签，把它们放在不挡路的地方。
                3.  **高清渲染**：
                    * 在 PyMOL 上方命令行输入：`ray 2400, 1800` (回车)
                    * 等待几秒，画面会变得非常精细。
                4.  **保存图片**：
                    * 输入：`png my_result.png` (回车)
                    * 或者直接点击菜单 `File -> Export Image -> PNG`。
                """)
            else:
                st.error(f"启动失败: {msg}")