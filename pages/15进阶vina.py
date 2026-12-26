import streamlit as st
import os
import subprocess
import pandas as pd
import numpy as np
import re
from datetime import datetime
from pathlib import Path
import concurrent.futures
import shutil

# 尝试导入可视化库
try:
    from stmol import showmol
    import py3Dmol
    HAS_VIS = True
except ImportError:
    HAS_VIS = False

# ====================
# 1. 核心逻辑引擎 (Backend)
# ====================

def _file_aware_hash(s):
    """缓存辅助: 对文件路径参数, 用 [绝对路径+大小+mtime] 做哈希,
    文件内容更新后缓存自动失效; 非文件参数原样返回。"""
    if isinstance(s, str) and os.path.isfile(s):
        try:
            st_info = os.stat(s)
            return f"{os.path.abspath(s)}|{st_info.st_size}|{st_info.st_mtime_ns}"
        except Exception:
            return s
    return s

class DockingCore:
    def __init__(self, vina_path):
        self.vina_path = vina_path

    @staticmethod
    def check_env(vina_path):
        errors = []
        if not os.path.exists(vina_path):
            errors.append(f"❌ 找不到 Vina 可执行文件: {vina_path}")
        try:
            res = subprocess.run("obabel -V", shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8', errors='ignore')
            if res.returncode != 0:
                 errors.append("⚠️ OpenBabel (obabel) 可能未正确安装，格式转换将失效。")
        except Exception as e:
            errors.append(f"⚠️ 无法检测 OpenBabel: {e}")
        return errors

    @staticmethod
    def clean_protein(input_file, output_dir, keep_hetatm=False):
        try:
            basename = Path(input_file).stem
            suffix = "_with_cofactors" if keep_hetatm else "_pure"
            clean_file = os.path.join(output_dir, f"{basename}{suffix}.pdb")
            
            if os.path.exists(clean_file) and os.path.getsize(clean_file) > 0:
                return clean_file
            
            with open(input_file, 'r', encoding='utf-8', errors='ignore') as f_in, \
                 open(clean_file, 'w', encoding='utf-8') as f_out:
                for line in f_in:
                    if line.startswith(('TER', 'END', 'MODEL')):
                        f_out.write(line)
                    elif line.startswith('ATOM'):
                        f_out.write(line)
                    elif line.startswith('HETATM'):
                        if keep_hetatm:
                            res_name = line[17:20].strip()
                            if res_name not in ['HOH', 'WAT', 'TIP', 'SOL']:
                                f_out.write(line)
            return clean_file
        except Exception as e:
            print(f"Clean Warning: {e}")
            return input_file

    @staticmethod
    def convert_pdbqt(input_file, output_file, is_ligand=False, ph=7.4):
        if os.path.exists(output_file) and os.path.getsize(output_file) > 100:
            return True, "Used Cache"
        
        input_safe = f'"{input_file}"'
        output_safe = f'"{output_file}"'
        args = f"--gen3d -h --partialcharge gasteiger -p {ph}" if is_ligand else f"-xr -p {ph}"
        cmd = f'obabel {input_safe} -O {output_safe} {args}'
        
        try:
            result = subprocess.run(
                cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, 
                text=True, encoding='utf-8', errors='ignore', timeout=180
            )
            if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
                return True, "Success"
            else:
                return False, f"Obabel Err: {result.stderr[:200]}" 
        except subprocess.TimeoutExpired:
            return False, "Obabel Timeout"
        except Exception as e:
            return False, str(e)

    @staticmethod
    @st.cache_data(show_spinner=False)
    def calculate_box(protein_file, method='blind', manual_size=None, target_residues=None):
        coords = []
        selected_coords = [] 
        try:
            with open(protein_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.startswith(('ATOM', 'HETATM')):
                        try: res_seq = int(line[22:26].strip())
                        except: res_seq = -1
                        try:
                            curr_pos = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                            coords.append(curr_pos)
                            if method == 'active_site' and target_residues and (res_seq in target_residues):
                                selected_coords.append(curr_pos)
                        except: continue
            
            if not coords:
                return {'center_x':0, 'center_y':0, 'center_z':0, 'size_x':30, 'size_y':30, 'size_z':30}

            coords_arr = np.array(coords)
            
            if manual_size:
                size = manual_size
                if selected_coords:
                    center = np.array(selected_coords).mean(axis=0)
                else:
                    center = coords_arr.mean(axis=0)
            else:
                if method == 'active_site':
                    if selected_coords:
                        sel_arr = np.array(selected_coords)
                        center = sel_arr.mean(axis=0)
                        min_c = sel_arr.min(axis=0)
                        max_c = sel_arr.max(axis=0)
                        calc_size = (max_c - min_c) + 12.0 
                        size = [max(s, 20.0) for s in calc_size]
                    else:
                        center = coords_arr.mean(axis=0)
                        size = [22.5, 22.5, 22.5]
                elif method == 'centroid':
                    center = coords_arr.mean(axis=0)
                    size = [22.5, 22.5, 22.5] 
                else: 
                    center = coords_arr.mean(axis=0)
                    min_c = coords_arr.min(axis=0)
                    max_c = coords_arr.max(axis=0)
                    size = (max_c - min_c) + 10.0

            return {
                'center_x': round(center[0], 3), 'center_y': round(center[1], 3), 'center_z': round(center[2], 3),
                'size_x': round(size[0], 1), 'size_y': round(size[1], 1), 'size_z': round(size[2], 1)
            }
        except Exception as e:
            return {'center_x':0,'center_y':0,'center_z':0, 'size_x':30,'size_y':30,'size_z':30}

    @staticmethod
    def run_vina_process(vina_path, config_file, cpu=1):
        cmd = f'"{vina_path}" --config "{config_file}" --cpu {cpu}'
        try:
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, 
                encoding='utf-8', errors='ignore', timeout=1200
            )
            if result.returncode == 0:
                return True, result.stdout
            else:
                return False, f"Code {result.returncode}\nSTDERR: {result.stderr}\nSTDOUT: {result.stdout}"
        except subprocess.TimeoutExpired:
            return False, "Vina Timeout"
        except Exception as e:
            return False, f"Exec Error: {str(e)}"

    @staticmethod
    def parse_score(file_path):
        """兼容读取 pdbqt 输出文件和 log 文件中的结合能"""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            # 模式 1: 匹配终端/log表格
            log_match = re.search(r"^\s*1\s+([-+]?\d+\.\d+)\s+", content, re.MULTILINE)
            if log_match: return float(log_match.group(1))
            # 模式 2: 匹配 pdbqt REMARK 头部
            pdbqt_match = re.search(r"REMARK VINA RESULT:\s+([-+]?\d+\.\d+)", content)
            if pdbqt_match: return float(pdbqt_match.group(1))
        except: return None
        return None

# ====================
# 2. 界面与流程 (Frontend)
# ====================

st.set_page_config(page_title="Vina 进阶版", page_icon="🧬", layout="wide")
st.title("🧬 Vina 进阶对接与结果分析")

if not HAS_VIS:
    st.warning("⚠️ 未检测到可视化库 (py3Dmol/stmol)")

# State Init
if 'logs' not in st.session_state: st.session_state['logs'] = []
if 'results' not in st.session_state: st.session_state['results'] = []
if 'is_running' not in st.session_state: st.session_state['is_running'] = False
if 'analysis_df' not in st.session_state: st.session_state['analysis_df'] = pd.DataFrame()

def add_log(msg, level="INFO"):
    t = datetime.now().strftime('%H:%M:%S')
    entry = f"[{t}] [{level}] {msg}"
    if len(st.session_state['logs']) > 300: st.session_state['logs'].pop(0)
    st.session_state['logs'].append(entry)

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ 环境配置")
    vina_path = st.text_input("Vina 路径", value=r"C:\Program Files (x86)\MGLTools-1.5.7\vina.exe")
    
    st.divider()
    st.header("📦 盒子策略 (Box Strategy)")
    box_mode_sel = st.radio("定位模式", ["Blind (全盲 - 包裹全身)", "Centroid (几何中心 - 固定大小)", "Active Site (指定活性位点)"], index=1)
    
    target_res_str = ""
    if "Active Site" in box_mode_sel:
        target_res_str = st.text_input("活性残基编号 (逗号分隔)", placeholder="e.g. 45, 102")
    
    use_manual = st.checkbox("强制覆盖盒子尺寸 (Å)")
    manual_dim = None
    if use_manual:
        c1,c2,c3 = st.columns(3)
        manual_dim = [c1.number_input("X", 10.0, 300.0, 30.0), c2.number_input("Y", 10.0, 300.0, 30.0), c3.number_input("Z", 10.0, 300.0, 30.0)]
    
    st.divider()
    st.header("🧪 预处理")
    clean_mode = st.checkbox("清洗 PDB", value=True)
    keep_hetatm = st.checkbox("保留辅因子", value=False) if clean_mode else False
    ph_val = st.number_input("质子化 pH", 0.0, 14.0, 7.4)
    
    st.divider()
    st.header("🚀 性能")
    col_cpu1, col_cpu2 = st.columns(2)
    max_workers = col_cpu1.slider("并发任务", 1, 32, 1)
    vina_cpu = col_cpu2.slider("单任务 CPU", 1, 16, 4)
    exhaustiveness = st.slider("搜索深度", 4, 64, 8)
    skip_exist = st.checkbox("跳过已完成", value=True)

# 默认输出路径生成
default_out_dir = f"Result_{datetime.now().strftime('%Y%m%d_%H%M')}"

# ====================
# 主界面切分：使用 Tabs
# ====================
tab_docking, tab_analysis = st.tabs(["🚀 1. 批量对接 (Docking)", "📊 2. 结果提取与筛选 (Analysis)"])

# --------------------
# TAB 1: 批量对接执行
# --------------------
with tab_docking:
    c1, c2 = st.columns(2)
    with c1: p_dir = st.text_input("📂 蛋白质文件夹", placeholder="绝对路径...")
    with c2: l_dir = st.text_input("📂 配体文件夹", placeholder="绝对路径...")
    out_dir = st.text_input("📂 输出路径", value=default_out_dir)

    def run_task(p_path, l_path, out_dir, vina_exec, box_cfg, run_cfg):
        res = { "p": Path(p_path).stem, "l": Path(l_path).stem, "status": "init", "score": None, "box_info": "", "error": "" }
        try:
            p_name, l_name = res["p"], res["l"]
            job_dir = out_dir 
            p_pdbqt = os.path.join(job_dir, f"{p_name}.pdbqt")
            l_pdbqt = os.path.join(job_dir, f"{l_name}.pdbqt")
            out_pdbqt = os.path.join(job_dir, f"out_{p_name}_{l_name}.pdbqt")
            conf_file = os.path.join(job_dir, f"conf_{p_name}_{l_name}.txt")
            
            res["out_file"] = out_pdbqt; res["rec_file"] = p_pdbqt

            if run_cfg['skip'] and os.path.exists(out_pdbqt):
                score = DockingCore.parse_score(out_pdbqt)
                if score is not None:
                    res["status"] = "skipped"; res["score"] = score; return res

            # Prep
            if p_path.lower().endswith('.pdbqt'):
                if os.path.abspath(p_path) != os.path.abspath(p_pdbqt): shutil.copy2(p_path, p_pdbqt)
            else:
                inp = DockingCore.clean_protein(p_path, out_dir, run_cfg['keep_hetatm']) if run_cfg['clean'] else p_path
                ok, msg = DockingCore.convert_pdbqt(inp, p_pdbqt, False, run_cfg['ph'])
                if not ok: res["status"] = "fail_prep_rec"; res["error"] = msg; return res
                
            if l_path.lower().endswith('.pdbqt'):
                if os.path.abspath(l_path) != os.path.abspath(l_pdbqt): shutil.copy2(l_path, l_pdbqt)
            else:
                ok, msg = DockingCore.convert_pdbqt(l_path, l_pdbqt, True, run_cfg['ph'])
                if not ok: res["status"] = "fail_prep_lig"; res["error"] = msg; return res

            # Box Calc
            target_res = []
            if box_cfg['method'] == 'active_site' and box_cfg['res_str']:
                try: target_res = [int(x.strip()) for x in box_cfg['res_str'].replace('，',',').split(',') if x.strip().isdigit()]
                except: pass
                
            box = DockingCore.calculate_box(p_pdbqt, box_cfg['method'], box_cfg['manual'], target_res)
            res["box_info"] = f"{box['size_x']}x{box['size_y']}x{box['size_z']}"
            
            # Config & Run
            with open(conf_file, "w") as f:
                f.write(f"receptor = {p_pdbqt}\nligand = {l_pdbqt}\nout = {out_pdbqt}\n"
                        f"center_x = {box['center_x']}\ncenter_y = {box['center_y']}\ncenter_z = {box['center_z']}\n"
                        f"size_x = {box['size_x']}\nsize_y = {box['size_y']}\nsize_z = {box['size_z']}\n"
                        f"exhaustiveness = {run_cfg['exhaustiveness']}\n")

            ok, out = DockingCore.run_vina_process(vina_exec, conf_file, run_cfg['cpu'])
            if ok: res["status"] = "success"; res["score"] = DockingCore.parse_score(out_pdbqt)
            else: res["status"] = "fail_vina"; res["error"] = out

        except Exception as e: res["status"] = "crash"; res["error"] = str(e)
        return res

    st.divider()
    start = st.button("🚀 开始批量对接", type="primary", disabled=st.session_state['is_running'])

    if start:
        total_cores = max_workers * vina_cpu
        phys_cores = os.cpu_count() or 4
        if total_cores > phys_cores: st.warning(f"⚠️ 高负载警告: 请求 {total_cores} 核 > 系统 {phys_cores} 核")

        st.session_state['is_running'] = True
        st.session_state['logs'] = []; st.session_state['results'] = []
        
        if not p_dir or not l_dir: st.error("请填写路径"); st.stop()
        errs = DockingCore.check_env(vina_path)
        if errs: 
            for e in errs: st.error(e)
            st.stop()
            
        os.makedirs(out_dir, exist_ok=True)
        proteins = [f.path for f in os.scandir(p_dir) if f.name.lower().endswith(('.pdb', '.pdbqt'))]
        ligands = [f.path for f in os.scandir(l_dir) if f.name.lower().endswith(('.sdf', '.mol2', '.pdb', '.pdbqt'))]
        if not proteins or not ligands: st.error("未找到文件"); st.stop()
        
        if "Blind" in box_mode_sel: mode_key = "blind"
        elif "Centroid" in box_mode_sel: mode_key = "centroid"
        else: mode_key = "active_site"

        box_cfg = { "method": mode_key, "res_str": target_res_str, "manual": manual_dim }
        run_cfg = { "cpu": vina_cpu, "exhaustiveness": exhaustiveness, "skip": skip_exist, 
                    "clean": clean_mode, "keep_hetatm": keep_hetatm, "ph": ph_val }
        
        tasks = [(p, l, out_dir, vina_path, box_cfg, run_cfg) for p in proteins for l in ligands]
        add_log(f"任务开始: {len(tasks)} items")
        
        prog = st.progress(0); log_ui = st.empty(); stat_ui = st.empty()
        done = 0; fails = 0; buffer = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers) as ex:
            futures = {ex.submit(run_task, *t): t for t in tasks}
            for f in concurrent.futures.as_completed(futures):
                res = f.result()
                done += 1
                prog.progress(done / len(tasks))
                
                if res['status'] == 'success': add_log(f"✅ {res['p']}|{res['l']} : {res['score']}")
                elif res['status'] == 'skipped': add_log(f"⏭️ {res['p']}|{res['l']} : Skipped")
                else: fails += 1; add_log(f"❌ {res['p']}|{res['l']} : {res['error'][:30]}...", "ERR")
                
                buffer.append(res)
                log_ui.text("\n".join(st.session_state['logs'][-6:]))
                stat_ui.caption(f"Done: {done}/{len(tasks)} | Fail: {fails}")
                
        st.session_state['results'] = buffer
        st.session_state['is_running'] = False
        st.success("对接任务全部完成！请前往『结果提取与筛选』标签页查看。")

# --------------------
# TAB 2: 结果提取与排序分析
# --------------------
with tab_analysis:
    st.markdown("### 🔍 批量结果扫描与排序")
    
    col_dir, col_thresh = st.columns([3, 1])
    with col_dir:
        # 默认填入当前 session 的输出路径，也允许用户自己填以前跑过的路径
        target_eval_dir = st.text_input("📁 对接结果所在文件夹", value=out_dir if out_dir else default_out_dir)
    with col_thresh:
        energy_threshold = st.number_input("⚡ 结合能阈值 (kcal/mol)", value=-6.0, step=0.5, help="只显示结合能小于等于该值的分子")

    if st.button("📊 扫描文件夹并生成排名", type="primary"):
        if not os.path.exists(target_eval_dir):
            st.error(f"找不到文件夹: {target_eval_dir}")
        else:
            with st.spinner("正在递归扫描文件夹，提取结合能..."):
                extracted_data = []
                # 扫描目录下所有的 out_*.pdbqt 文件
                target_path = Path(target_eval_dir)
                for file_path in target_path.rglob("out_*.pdbqt"):
                    score = DockingCore.parse_score(str(file_path))
                    if score is not None:
                        # 尝试从文件名推断蛋白和配体，例如 out_protein_ligand.pdbqt
                        filename = file_path.stem
                        parts = filename.replace("out_", "").split("_")
                        
                        rec_file = os.path.join(file_path.parent, f"{parts[0]}.pdbqt") if len(parts)>0 else ""
                        
                        extracted_data.append({
                            "Protein": parts[0] if len(parts) > 0 else "Unknown",
                            "Ligand": "_".join(parts[1:]) if len(parts) > 1 else filename,
                            "Binding Energy": score,
                            "Complex Name": filename,
                            "Out File": str(file_path),
                            "Rec File": rec_file
                        })
                
                if not extracted_data:
                    st.warning("⚠️ 在目标文件夹中未提取到任何有效数据。")
                else:
                    df = pd.DataFrame(extracted_data)
                    # 排序逻辑：结合能越低（负值越大）越好
                    df_sorted = df.sort_values(by="Binding Energy", ascending=True).reset_index(drop=True)
                    st.session_state['analysis_df'] = df_sorted
                    st.success(f"✅ 成功提取 {len(df_sorted)} 个有效对接结果！")

    # 展示结果与可视化
    if not st.session_state['analysis_df'].empty:
        df_show = st.session_state['analysis_df']
        
        # 过滤阈值
        df_filtered = df_show[df_show["Binding Energy"] <= energy_threshold]
        
        st.divider()
        st.markdown(f"**🏆 满足阈值 (<= {energy_threshold} kcal/mol) 的 Top 分子排名 (共 {len(df_filtered)} 个):**")
        
        # DataFrame 渲染
        st.dataframe(
            df_filtered[["Protein", "Ligand", "Binding Energy"]], 
            use_container_width=True
        )
        
        # 提供完整 CSV 下载
        st.download_button(
            "📥 下载完整排名 CSV", 
            df_show.to_csv(index=False).encode('utf-8'), 
            f"Vina_Ranking_{datetime.now().strftime('%Y%m%d')}.csv", 
            "text/csv"
        )
        
        # 3D 联动可视化
        if HAS_VIS and not df_filtered.empty:
            st.divider()
            st.markdown("### 👁️ 3D 构象检视 (Top Results)")
            
            # 创建下拉菜单，格式如: "Protein_Ligand (-9.5 kcal/mol)"
            view_options = df_filtered.apply(lambda x: f"{x['Complex Name']} ({x['Binding Energy']} kcal/mol)", axis=1).tolist()
            sel_view = st.selectbox("选择要查看的复合物对接构象", view_options)
            
            if sel_view:
                # 定位选中的行
                idx = view_options.index(sel_view)
                row = df_filtered.iloc[idx]
                
                v = py3Dmol.view(width=800, height=500)
                # 加载受体
                if os.path.exists(row['Rec File']): 
                    v.addModel(open(row['Rec File']).read(), "pdbqt")
                    v.setStyle({'model': -1}, {'cartoon': {'color': 'white', 'opacity': 0.7}})
                # 加载配体
                if os.path.exists(row['Out File']): 
                    v.addModel(open(row['Out File']).read(), "pdbqt")
                    v.setStyle({'model': -1}, {'stick': {'colorscheme': 'greenCarbon', 'radius': 0.15}})
                
                v.zoomTo()
                showmol(v, height=500, width=800)