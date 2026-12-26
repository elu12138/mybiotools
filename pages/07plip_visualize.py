import streamlit as st
import os
import tempfile
import sys
import subprocess
from pathlib import Path
import shutil
import time

# ==========================================
# 1. 基础配置
# ==========================================
st.set_page_config(page_title="PLIP 可视化 (完美版)", page_icon="🎨", layout="wide")

st.title("🎨 PLIP + PyMOL (坐标绘图版)")
st.markdown("""
**更新重点**：
1. **去除粉色方块**：已添加 `deselect` 命令。
2. **强制绘图**：不再依赖原子编号，直接根据 **3D坐标** 绘制相互作用，确保 100% 出图。
3. **防崩溃预览**：优化图片加载逻辑，避免 Streamlit 连接中断。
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
            
    pymol_path = st.text_input("PyMOL 路径", value=default_path)
    
    st.header("2. 视觉微调")
    show_surf = st.checkbox("显示表面 (Surface)", value=False)
    # 建议默认关闭光线追踪，确保快速出图，没问题了再开
    ray_trace = st.checkbox("光线追踪 (Ray Tracing)", value=False)
    
    st.divider()
    keep_open = st.checkbox("调试：保持窗口打开", value=False)

# ==========================================
# 3. 核心逻辑
# ==========================================

def get_safe_interactions(interactions, attr_list):
    """提取相互作用列表"""
    result_list = []
    for attr in attr_list:
        if hasattr(interactions, attr):
            val = getattr(interactions, attr)
            if val: result_list.extend(val)
    return result_list

def get_coords(obj):
    """
    【核心黑科技】
    尝试从 PLIP 对象中提取 (x, y, z) 坐标。
    兼容性极强，支持 tuple, list, 或带 .x .y .z 属性的对象。
    """
    # 情况1: 本身就是坐标元组 (x, y, z)
    if isinstance(obj, (tuple, list)) and len(obj) == 3:
        return obj
    # 情况2: 对象有 coords 属性
    if hasattr(obj, 'coords'):
        return obj.coords
    # 情况3: 对象有 center 属性 (如 ring)
    if hasattr(obj, 'center'):
        return obj.center
    # 情况4: 对象有 x, y, z 属性 (如 atom)
    if hasattr(obj, 'x') and hasattr(obj, 'y') and hasattr(obj, 'z'):
        return (obj.x, obj.y, obj.z)
    return None

def convert_to_pdb(input_full_path, ext):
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
            return None, "OpenBabel 转换失败"
        return out_full_path, None
    except Exception as e:
        return None, str(e)

def run_plip(pdb_path):
    try:
        from plip.structure.preparation import PDBComplex
        mol = PDBComplex()
        mol.load_pdb(pdb_path)
        if not mol.ligands: return None, None, "未找到配体"
        mol.analyze()
        if not mol.interaction_sets: return None, None, "未检测到相互作用"
        
        site_key = list(mol.interaction_sets.keys())[0]
        # 解析配体信息用于选择
        parts = site_key.split(':')
        lig_info = {'resn': parts[0], 'chain': parts[1], 'resi': parts[2]}
        
        return mol.interaction_sets[site_key], lig_info, None
    except Exception as e:
        return None, None, f"PLIP 错误: {str(e)}"

def run_pymol_in_dir(work_dir, pdb_filename, interactions, lig_info, cfg):
    try:
        pml_filename = "script.pml"
        png_filename = "result.png"
        
        # === 1. 初始化脚本 ===
        cmds = [
            "reinitialize",
            f"load {pdb_filename}, complex",
            "bg_color white",
            "hide all",
            "show cartoon, complex",
            "color gray80, complex"
        ]
        
        # === 2. 精准选中配体 ===
        # resn 可能包含特殊字符，加括号保护
        cmds.append(f"select ligand, (resn {lig_info['resn']} and chain {lig_info['chain']} and resi {lig_info['resi']})")
        cmds.append("show sticks, ligand")
        cmds.append("color green, ligand")
        
        # === 3. 绘制相互作用 (坐标模式) ===
        # 这种方式不依赖残基编号，只依赖空间位置，极度稳健
        
        if interactions:
            # 定义画线辅助函数 (Python内部)
            def add_interaction(start_obj, end_obj, name_prefix, color):
                c1 = get_coords(start_obj)
                c2 = get_coords(end_obj)
                if c1 and c2:
                    p1_name = f"{name_prefix}_p1"
                    p2_name = f"{name_prefix}_p2"
                    # 创建两个隐形的伪原子
                    cmds.append(f"pseudoatom {p1_name}, pos=[{c1[0]},{c1[1]},{c1[2]}]")
                    cmds.append(f"pseudoatom {p2_name}, pos=[{c2[0]},{c2[1]},{c2[2]}]")
                    # 连线
                    cmds.append(f"dist {name_prefix}, {p1_name}, {p2_name}")
                    cmds.append(f"color {color}, {name_prefix}")
                    # 隐藏端点，只留线
                    cmds.append(f"hide nonbonded, {p1_name} {p2_name}")

            # --- A. 氢键 ---
            hbonds = get_safe_interactions(interactions, ['hbonds_p', 'hbonds_l', 'hbonds_pdo', 'hbonds_ldo', 'hbonds'])
            for i, hb in enumerate(hbonds):
                # 氢键通常在 a (acceptor) 和 d (donor) 之间
                # 注意：PLIP 的 a 和 d 对象通常包含 coords
                add_interaction(hb.a, hb.d, f"hb_{i}", "blue")

            # --- B. 疏水 ---
            hydro = get_safe_interactions(interactions, ['hydrophobic_contacts'])
            for i, hp in enumerate(hydro):
                # 疏水: bs (binding site) <-> ligand
                add_interaction(hp.bs, hp.ligand, f"hp_{i}", "gray70")

            # --- C. 盐桥 ---
            salts = get_safe_interactions(interactions, ['saltbridge_p', 'saltbridge_l', 'saltbridges'])
            for i, sb in enumerate(salts):
                # 盐桥: positive <-> negative
                add_interaction(sb.positive, sb.negative, f"sb_{i}", "yellow")
            
            # --- D. Pi堆积 ---
            pi = get_safe_interactions(interactions, ['pistacking'])
            for i, ps in enumerate(pi):
                add_interaction(ps.proteinring, ps.ligandring, f"pi_{i}", "hotpink")
            
            # --- E. 卤键 ---
            halo = get_safe_interactions(interactions, ['halogen_bonds'])
            for i, xb in enumerate(halo):
                add_interaction(xb.acc, xb.don, f"xb_{i}", "cyan")

        # === 4. 收尾美化 ===
        cmds.append("zoom ligand, 5")
        
        # 【关键修复】取消选择高亮 (去除粉色方块)
        cmds.append("deselect") 
        
        # 隐藏距离标签，让画面更干净
        cmds.append("hide labels")
        
        # 设置线条粗细
        cmds.append("set dash_radius, 0.1") 
        
        if cfg['show_surf']:
            cmds.append("show surface, complex")
            cmds.append("set transparency, 0.5")
            
        if cfg['ray_trace']:
            cmds.append("ray 1200, 900")
            
        cmds.append(f"png {png_filename}")
        
        if not cfg['keep_open']:
            cmds.append("quit")
            
        # 写入文件
        pml_path = os.path.join(work_dir, pml_filename)
        with open(pml_path, "w") as f:
            f.write("\n".join(cmds))
            
        # 执行
        cmd = [cfg['pymol_path'], "-q", pml_filename]
        subprocess.run(cmd, cwd=work_dir, timeout=60)
        
        # 等待文件写入
        time.sleep(3)
        
        result_png_path = os.path.join(work_dir, png_filename)
        if os.path.exists(result_png_path) and os.path.getsize(result_png_path) > 0:
            return True, result_png_path
        else:
            return False, f"未生成图片。\n命令: {cmd}"
            
    except Exception as e:
        return False, str(e)

# ==========================================
# 4. 主流程
# ==========================================
uploaded_file = st.file_uploader("上传复合物 (PDB/PDBQT/MOL2)", type=["pdb", "pdbqt", "mol2"])

if uploaded_file and st.button("🚀 开始分析"):
    
    # 1. 准备环境
    work_dir = tempfile.mkdtemp()
    
    ext = Path(uploaded_file.name).suffix.lower()
    input_path = os.path.join(work_dir, "input" + ext)
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getvalue())
        
    target_pdb = input_path
    
    # 2. 格式转换
    if ext != ".pdb":
        with st.spinner("格式转换..."):
            conv_path, err = convert_to_pdb(input_path, ext)
            if err:
                st.error(err)
                st.stop()
            target_pdb = conv_path

    target_pdb_filename = os.path.basename(target_pdb)

    # 3. PLIP 分析
    with st.spinner("PLIP 分析中..."):
        try:
            interactions, lig_info, err = run_plip(target_pdb)
            if err:
                st.error(err)
                st.stop()
            st.success(f"配体: {lig_info['resn']} ({lig_info['chain']}-{lig_info['resi']})")
        except ImportError:
            st.error("缺失 PLIP 库")
            st.stop()
            
    # 4. PyMOL 绘图
    with st.spinner("PyMOL 渲染中..."):
        cfg = {
            'pymol_path': pymol_path,
            'show_surf': show_surf,
            'ray_trace': ray_trace,
            'keep_open': keep_open
        }
        
        success, res = run_pymol_in_dir(work_dir, target_pdb_filename, interactions, lig_info, cfg)
        
        if success:
            # 【关键修复】先读入内存，防止 Streamlit 读取时文件被锁定或删除
            with open(res, "rb") as f:
                img_bytes = f.read()
            
            st.image(img_bytes, caption="相互作用图 (绿色=配体, 蓝色=氢键, 黄色=盐桥, 灰色=疏水)")
            st.download_button("下载图片", img_bytes, "interaction.png", mime="image/png")
        else:
            st.error("绘图失败")
            st.code(res)