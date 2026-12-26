import os
import shutil
import subprocess
import pandas as pd
import tempfile
import glob
import re
import psutil
import time
import streamlit as st
from Bio.PDB import PDBParser, PDBIO, Select, NeighborSearch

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

class FoldXEngine:
    def __init__(self, foldx_exe, rotabase_path):
        self.foldx_exe = os.path.abspath(foldx_exe)
        self.rotabase_path = os.path.abspath(rotabase_path)
        
        # 氨基酸映射
        self.aa_map = {
            'ALA':'A', 'CYS':'C', 'ASP':'D', 'GLU':'E', 'PHE':'F', 'GLY':'G',
            'HIS':'H', 'ILE':'I', 'LYS':'K', 'LEU':'L', 'MET':'M', 'ASN':'N',
            'PRO':'P', 'GLN':'Q', 'ARG':'R', 'SER':'S', 'THR':'T', 'VAL':'V',
            'TRP':'W', 'TYR':'Y', 'SEC':'U', 'PYL':'O'
        }
        
        if not os.path.exists(self.foldx_exe):
            raise FileNotFoundError(f"找不到 FoldX: {self.foldx_exe}")
        if not os.path.exists(self.rotabase_path):
            raise FileNotFoundError(f"找不到 rotabase.txt: {self.rotabase_path}")

    def _setup_workspace(self):
        work_dir = tempfile.mkdtemp(prefix="foldx_run_")
        shutil.copy(self.rotabase_path, os.path.join(work_dir, "rotabase.txt"))
        return work_dir

    def _run_command_stream(self, work_dir, cmd):
        """流式执行命令，实时 Yield 日志行"""
        si = None
        # 兼容跨平台，仅在 Windows 上隐藏命令行黑框
        if os.name == 'nt':
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        
        process = subprocess.Popen(
            cmd, 
            cwd=work_dir, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT, 
            text=True,
            startupinfo=si,
            bufsize=1
        )
        
        while True:
            line = process.stdout.readline()
            if not line and process.poll() is not None:
                break
            if line:
                yield line.strip()
        return process.poll()

    def _parse_fxout(self, filepath):
        """
        ✨ 核心修复：通用 FoldX 结果解析器
        兼容 FoldX 4 (8行注释) 和 FoldX 5 (15行以上注释)
        自动识别真正的表头，彻底抛弃死板的 skiprows。
        """
        data = []
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                # 智能跳过 FoldX 的星号框注释、空行、或者无分隔符的行
                if line.startswith('*') or line.startswith('==') or not line.strip():
                    continue
                # 识别有效数据行（FoldX 的数据行必然包含多个 tab）
                if '\t' in line:
                    data.append(line.strip('\n').split('\t'))
        
        if len(data) < 2:
            raise ValueError("结果文件缺少有效数据行 (可能是 FoldX 运行中途失败)")
        
        # 第一行作为列名
        df = pd.DataFrame(data[1:], columns=data[0])
        
        # 将所有非字符串列自动转换为数值型
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='ignore')
            
        return df

    # --- 辅助功能 ---
    def normalize_pdb(self, input_pdb_path):
        try:
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure("input", input_pdb_path)
            existing_chains = {chain.id for chain in structure.get_chains()}
            alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            next_chain_idx = 0
            for model in structure:
                for chain in model:
                    if not chain.id.strip():
                        while alphabet[next_chain_idx] in existing_chains:
                            next_chain_idx += 1
                        chain.id = alphabet[next_chain_idx]
                        existing_chains.add(chain.id)
            io = PDBIO()
            io.set_structure(structure)
            class NotWater(Select):
                def accept_residue(self, r): return r.id[0] != "W"
            work_dir = os.path.dirname(input_pdb_path)
            std_name = os.path.basename(input_pdb_path).replace(".pdb", "_Std.pdb")
            std_path = os.path.join(work_dir, std_name)
            io.save(std_path, select=NotWater())
            return True, std_path, "标准化成功"
        except Exception as e: return False, None, str(e)

    @st.cache_data(show_spinner=False)
    def extract_sequence_info(self, pdb_path):
        try:
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure("seq", pdb_path)
            atoms = list(structure.get_atoms())
            if not atoms: return pd.DataFrame()
            ns = NeighborSearch(atoms)
            data = []
            for model in structure:
                for chain in model:
                    for residue in chain:
                        if residue.id[0] != " ": continue
                        res_name_3 = residue.get_resname()
                        res_code = self.aa_map.get(res_name_3, 'X')
                        res_id = residue.id[1]
                        is_interface = False
                        center_atom = residue['CA'] if 'CA' in residue else list(residue.get_atoms())[0]
                        neighbors = ns.search(center_atom.coord, 6.0, level='C')
                        for n in neighbors:
                            if n.id != chain.id:
                                is_interface = True; break
                        data.append({"Chain": chain.id, "ResID": res_id, "ResName": res_name_3, "Code": res_code, "Is_Interface": is_interface, "Display": f"{res_code}{res_id}"})
                break 
            return pd.DataFrame(data)
        except: return pd.DataFrame()

    def map_ddg_to_bfactor(self, pdb_path, ddg_map, out_path):
        try:
            parser = PDBParser(QUIET=True)
            s = parser.get_structure("m", pdb_path)
            for m in s:
                for c in m:
                    for r in c:
                        k = f"{c.id}{r.id[1]}"
                        v = ddg_map.get(k, 0.0)
                        for a in r: a.set_bfactor(v)
            io = PDBIO(); io.set_structure(s); io.save(out_path)
            return True
        except: return False

    @st.cache_data(show_spinner=False)
    def validate_mutations(self, pdb_path, mutation_list):
        structure_map = {}
        try:
            with open(pdb_path, 'r') as f:
                for line in f:
                    if line.startswith("ATOM") and " CA " in line:
                        chain = line[21].strip() or '_'
                        try:
                            seq = int(line[22:26].strip())
                            code = self.aa_map.get(line[17:20].strip(), '?')
                            if chain not in structure_map: structure_map[chain] = {}
                            structure_map[chain][seq] = code
                        except: continue
        except: return False, "PDB 读取失败"
        regex = re.compile(r"([A-Z])([A-Za-z0-9])(\d+)([A-Z])")
        errors = []
        for mut in mutation_list:
            match = regex.match(mut.strip())
            if match:
                wt, chain, num, mt = match.groups()
                num = int(num)
                if chain not in structure_map:
                    errors.append(f"❌ '{mut}': 找不到链 {chain}")
                elif num not in structure_map[chain]:
                    errors.append(f"❌ '{mut}': 链 {chain} 无残基 {num}")
                elif structure_map[chain][num] != wt:
                    errors.append(f"❌ '{mut}': {chain}{num} 是 {structure_map[chain][num]} 非 {wt}")
            else:
                errors.append(f"❌ '{mut}': 格式错误 (需 WT-Chain-Num-Mut)")
        return (False, "\n".join(errors)) if errors else (True, "通过")

    # ================= 核心任务流式化 =================

    def run_repair_stream(self, pdb_file):
        work_dir = self._setup_workspace()
        yield f"正在工作目录 {work_dir} 初始化..."
        local_pdb = os.path.join(work_dir, os.path.basename(pdb_file))
        shutil.copy(pdb_file, local_pdb)
        is_std, std_pdb, msg = self.normalize_pdb(local_pdb)
        if not is_std:
            yield f"错误: {msg}"
            yield (False, None, msg) # 结束信号
            return
            
        yield f"标准化完成，开始运行 FoldX Repair..."
        pdb_name = os.path.basename(std_pdb)
        cmd = [self.foldx_exe, "--command=RepairPDB", f"--pdb={pdb_name}", "--ionStrength=0.05", "--pH=7.0", "--water=CRYSTAL", "--vdwDesign=2"]
        
        full_log = []
        for line in self._run_command_stream(work_dir, cmd):
            full_log.append(line)
            yield line
            
        candidates = glob.glob(os.path.join(work_dir, "*_Repair.pdb"))
        if candidates:
            yield (True, candidates[0], work_dir)
        else:
            yield (False, None, "\n".join(full_log))

    def run_build_model_stream(self, pdb_path, mutation_list):
        # 1. 自检
        valid, msg = self.validate_mutations(pdb_path, mutation_list)
        if not valid:
            yield f"🛑 自检失败：\n{msg}"
            yield (False, None, msg)
            return

        work_dir = self._setup_workspace()
        yield f"工作目录: {work_dir}"
        pdb_name = "WT.pdb"
        shutil.copy(pdb_path, os.path.join(work_dir, pdb_name))
        
        with open(os.path.join(work_dir, "individual_list.txt"), "w") as f:
            for m in mutation_list: f.write(f"{m};\n")
        
        cmd = [self.foldx_exe, "--command=BuildModel", f"--pdb={pdb_name}", "--mutant-file=individual_list.txt", "--numberOfRuns=3", "--pH=7.0"]
        
        yield f"开始计算 {len(mutation_list)} 个突变 (x3 runs)..."
        full_log = []
        for line in self._run_command_stream(work_dir, cmd):
            full_log.append(line)
            yield line
        
        # 结果解析 (适配 FoldX 5.0 的文件名称)
        dif = glob.glob(os.path.join(work_dir, "Dif_*.fxout"))
        if dif:
            try:
                df = self._parse_fxout(dif[0])
                # ✨ 核心修复：防止前台因找不到列名崩溃。强制将前两列改名为 Model 和 Total(ddG)
                cols = list(df.columns)
                if len(cols) >= 2:
                    cols[0] = "Model"
                    cols[1] = "Total(ddG)"
                    df.columns = cols
                    
                yield (True, df, work_dir)
            except Exception as e:
                 yield (False, None, f"解析失败: {e}")
        else:
            yield (False, None, "\n".join(full_log))

    def run_analyse_complex_stream(self, pdb_path):
        work_dir = self._setup_workspace()
        yield f"工作目录: {work_dir}"
        shutil.copy(pdb_path, os.path.join(work_dir, os.path.basename(pdb_path)))
        cmd = [self.foldx_exe, "--command=AnalyseComplex", f"--pdb={os.path.basename(pdb_path)}", "--computeInteractionEnergy=true"]
        
        full_log = []
        for line in self._run_command_stream(work_dir, cmd):
            full_log.append(line)
            yield line
            
        # ✨ 适配 FoldX 5 可能会生成的 Summary_* 或 Interaction_*
        files = glob.glob(os.path.join(work_dir, "Summary_*.fxout")) + \
                glob.glob(os.path.join(work_dir, "Interaction_*.fxout")) + \
                glob.glob(os.path.join(work_dir, "Indiv_energies_*.fxout"))
        if files:
            try:
                df = self._parse_fxout(files[0])
                yield (True, df, work_dir)
            except Exception as e:
                yield (False, None, f"结果文件解析失败: {e}")
        else:
             yield (False, None, "\n".join(full_log))

    def run_stability_stream(self, pdb_path):
        work_dir = self._setup_workspace()
        yield f"工作目录: {work_dir}"
        shutil.copy(pdb_path, os.path.join(work_dir, os.path.basename(pdb_path)))
        cmd = [self.foldx_exe, "--command=Stability", f"--pdb={os.path.basename(pdb_path)}"]
        
        full_log = []
        for line in self._run_command_stream(work_dir, cmd):
            full_log.append(line)
            yield line
            
        # ✨ 适配 FoldX 5 默认生成的 Raw_{pdb}.fxout (替代旧版的 _0.fxout)
        files = glob.glob(os.path.join(work_dir, "Raw_*.fxout")) + glob.glob(os.path.join(work_dir, "*_0.fxout"))
        if files:
            try:
                df = self._parse_fxout(files[0])
                yield (True, df, work_dir)
            except Exception as e:
                yield (False, None, f"结果文件解析失败: {e}")
        else:
             yield (False, None, "\n".join(full_log))