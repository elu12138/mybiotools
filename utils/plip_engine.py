import os
import subprocess
import sys
from plip.structure.preparation import PDBComplex
# 兼容不同版本的 PLIP 导入路径
try:
    from plip.exchange.report import BindingSiteReport
except ImportError:
    from plip.structure.preparation import BindingSiteReport

class PLIPAnalyzer:
    """PLIP 分析引擎"""
    def __init__(self):
        pass

    def analyze_pdb(self, pdb_file, ligand_chain=None, ligand_id=None):
        try:
            mol = PDBComplex()
            mol.load_pdb(pdb_file)

            # 自动寻找配体
            if ligand_id:
                mol.analyze_ligand(ligand_id, chain=ligand_chain)
            else:
                ligands = mol.ligands
                if not ligands:
                    return {"error": "未检测到配体！请检查 PDB 文件是否包含 HETATM 记录。"}
                # 默认分析第一个配体
                mol.analyze()

            # 提取结果
            if not mol.interaction_sets:
                return {"error": "未检测到显著的相互作用。"}
            
            site_id = list(mol.interaction_sets.keys())[0]
            interactions = mol.interaction_sets[site_id]
            
            data = {
                'ligand_code': site_id.split(':')[0],
                'residues': [],
                'bonds': []
            }

            # --- 提取各类作用力 ---
            # 1. 氢键
            for hb in interactions.hbonds_p + interactions.hbonds_l:
                data['bonds'].append({
                    'type': 'hbond',
                    'start': hb.a.coords, 
                    'end': hb.d.coords
                })
                data['residues'].append(f"{hb.reschain}/{hb.resnr_p}")

            # 2. 疏水作用
            for hp in interactions.hydrophobic_contacts:
                data['bonds'].append({
                    'type': 'hydrophobic',
                    'start': hp.bs.coords,
                    'end': hp.ligand.coords
                })
                data['residues'].append(f"{hp.reschain}/{hp.resnr}")

            # 3. π-堆积
            for stack in interactions.pistacking:
                data['bonds'].append({
                    'type': 'pistack',
                    'start': stack.proteinring.center,
                    'end': stack.ligandring.center
                })
                data['residues'].append(f"{stack.reschain}/{stack.resnr}")

            # 4. 盐桥
            for sb in interactions.saltbridge_l + interactions.saltbridge_p:
                data['bonds'].append({
                    'type': 'saltbridge',
                    'start': sb.negative.center,
                    'end': sb.positive.center
                })
                data['residues'].append(f"{sb.reschain}/{sb.resnr}")
            
            # 5. 卤键
            for hb in interactions.halogen_bonds:
                data['bonds'].append({
                    'type': 'halogen',
                    'start': hb.don.coords,
                    'end': hb.acc.coords
                })
                data['residues'].append(f"{hb.reschain}/{hb.resnr}")

            data['residues'] = list(set(data['residues']))
            return data
            
        except Exception as e:
            return {"error": str(e)}

class PyMOLPlotter:
    """PyMOL 绘图指令生成器"""
    
    # 默认配置
    DEFAULT_CONFIG = {
        'pymol_path': 'pymol', # 默认命令
        'color_bg': 'white',
        'color_ligand': 'green',
        'color_protein': 'gray80',
        'color_res_carbon': 'cyan',
        'color_hbond': 'blue',
        'color_hydrophobic': 'gray70',
        'color_pistack': 'hotpink',
        'color_saltbridge': 'yellow',
        'color_halogen': 'purple',
        'show_surface': False,
        'surface_transparency': 0.5,
        'show_labels': True,
        'label_size': 20,
        'zoom_buffer': 5.0,
        'ray_trace': True,
        'ray_dpi': 300
    }

    def __init__(self, user_config=None):
        self.config = self.DEFAULT_CONFIG.copy()
        if user_config:
            self.config.update(user_config)

    def _hex_to_pymol(self, hex_color):
        """将 #RRGGBB 转换为 PyMOL 识别的 0xRRGGBB"""
        if isinstance(hex_color, str) and hex_color.startswith('#'):
            return hex_color.replace('#', '0x')
        return hex_color

    def generate_pml(self, pdb_file, interaction_data, output_img):
        """生成 PML 脚本内容"""
        cfg = self.config
        cmds = []
        
        # 路径标准化 (防止 Windows 反斜杠问题)
        pdb_file = os.path.abspath(pdb_file).replace('\\', '/')
        output_img = os.path.abspath(output_img).replace('\\', '/')
        pse_file = output_img.replace('.png', '.pse')
        
        cmds.append("reinitialize")
        cmds.append(f"load {pdb_file}, complex")
        cmds.append(f"bg_color {self._hex_to_pymol(cfg['color_bg'])}")
        cmds.append("set ray_opaque_background, 0")
        
        # 基础展示
        cmds.append("hide all")
        cmds.append("show cartoon, complex")
        cmds.append(f"color {self._hex_to_pymol(cfg['color_protein'])}, complex")
        cmds.append("select ligand, organic")
        cmds.append("show sticks, ligand")
        cmds.append(f"color {self._hex_to_pymol(cfg['color_ligand'])}, ligand")
        
        # 关键残基
        if interaction_data['residues']:
            res_sel = " or ".join([f"(chain {r.split('/')[0]} and resi {r.split('/')[1]})" for r in interaction_data['residues']])
            cmds.append(f"select key_residues, {res_sel}")
            cmds.append("show sticks, key_residues")
            cmds.append(f"color {self._hex_to_pymol(cfg['color_res_carbon'])}, key_residues and elem C")
            cmds.append("util.cnc key_residues") # 非碳原子保持 CPK 颜色
            
            if cfg['show_labels']:
                cmds.append("label key_residues and name CA, '%s-%s' % (resn, resi)")
                cmds.append(f"set label_size, {cfg['label_size']}")
                cmds.append("set label_color, black")

        # 相互作用连线
        for i, bond in enumerate(interaction_data['bonds']):
            dist_name = f"bond_{bond['type']}_{i}"
            p1 = bond['start']
            p2 = bond['end']
            
            # 使用 pseudoatom 画线
            cmds.append(f"pseudoatom p1_{i}, pos=[{p1[0]}, {p1[1]}, {p1[2]}]")
            cmds.append(f"pseudoatom p2_{i}, pos=[{p2[0]}, {p2[1]}, {p2[2]}]")
            cmds.append(f"distance {dist_name}, p1_{i}, p2_{i}")
            cmds.append(f"hide labels, {dist_name}")
            
            # 颜色映射
            c_key = f"color_{bond['type']}"
            color = self._hex_to_pymol(cfg.get(c_key, 'gray'))
            cmds.append(f"color {color}, {dist_name}")

        # 视角与表面
        cmds.append(f"zoom ligand, {cfg['zoom_buffer']}")
        cmds.append("orient ligand")
        
        if cfg['show_surface']:
            cmds.append("show surface, complex")
            cmds.append(f"set transparency, {cfg['surface_transparency']}")

        # 保存 Session
        cmds.append(f"save {pse_file}")

        # 渲染
        if cfg['ray_trace']:
            # 300 dpi approx width 2400
            w = int(cfg['ray_dpi'] * 8) 
            h = int(cfg['ray_dpi'] * 6)
            cmds.append(f"ray {w}, {h}")
        
        cmds.append(f"png {output_img}")
        
        return "\n".join(cmds)

    def run(self, pdb_file, data, output_img):
        """调用系统 PyMOL 执行"""
        script_content = self.generate_pml(pdb_file, data, output_img)
        pml_path = os.path.abspath("temp_script.pml")
        
        with open(pml_path, "w") as f:
            f.write(script_content)
            
        # 调用 PyMOL (Headless)
        # 尝试不同的调用方式
        pymol_cmd = self.config['pymol_path']
        
        # 这里的 -c 是命令行模式，-q 是静默模式
        cmd = [pymol_cmd, "-c", "-q", pml_path]
        
        try:
            subprocess.run(cmd, check=True, timeout=300)
            return True, pml_path
        except Exception as e:
            return False, str(e)