import streamlit as st
import subprocess
import os
import tempfile
import zipfile
import shutil
from pathlib import Path

# ==========================================
# 🛑 关键：set_page_config 必须放在所有逻辑之前
# ==========================================
st.set_page_config(
    page_title="PDBQT 转 GROMACS 工具",
    layout="wide",
    page_icon="🧬"
)

# ==========================================
# 1. 辅助函数：资源路径自动定位
# ==========================================
@st.cache_data(show_spinner=False)
def get_default_paths():
    """
    自动推断外部工具的默认路径。
    """
    try:
        # 获取当前脚本所在目录 (pages)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 获取项目根目录 (mybiotools)
        project_root = os.path.dirname(current_dir)
        
        # 1. 推断 Sobtop 路径
        candidates = [
            "sobtop_1.0_dev5",
            "sobtop_1.0(dev5)",
            "sobtop",
            "sobtop_1.0"
        ]
        
        sobtop_rel = "sobtop.exe" # 默认回退
        for folder in candidates:
            # 尝试拼接路径
            path_guess = os.path.join(project_root, "resources", folder, "sobtop.exe")
            if os.path.exists(path_guess):
                sobtop_rel = path_guess
                break
        
        # 2. 推断 OpenBabel 路径
        obabel_rel = os.path.join(project_root, "resources", "OpenBabel-3.1.1", "obabel.exe")
        if not os.path.exists(obabel_rel):
            obabel_rel = "obabel" 

        return sobtop_rel, obabel_rel
    except Exception:
        return "sobtop.exe", "obabel"

# ==========================================
# 2. 核心逻辑：主界面
# ==========================================
def main():
    st.title("🧬 PDBQT to GROMACS 自动化转换器")
    st.markdown("""
    该工具整合了 **OpenBabel** (格式转换/加氢) 和 **Sobtop** (生成拓扑)，
    可一键将 Vina 对接结果 (`.pdbqt`) 转换为 GROMACS MD 所需的 (`.gro`, `.itp`, `.top`) 文件。
    """)

    default_sobtop, default_obabel = get_default_paths()

    # --- 侧边栏：配置 ---
    with st.sidebar:
        st.header("⚙️ 环境配置")
        
        # 1. OpenBabel 配置
        obabel_path = st.text_input(
            "OpenBabel 路径", 
            value=default_obabel,
            help="如果是系统已安装，直接填 'obabel'。"
        )
        if shutil.which(obabel_path) or os.path.exists(obabel_path):
            st.caption("✅ OpenBabel 就绪")
        else:
            st.caption("⚠️ 未检测到 OpenBabel")

        # 2. Sobtop 配置
        sobtop_path = st.text_input(
            "Sobtop 路径", 
            value=default_sobtop,
            help="指向 sobtop.exe 的绝对路径。"
        )
        
        # 路径检查逻辑
        sobtop_ready = False
        if not os.path.exists(sobtop_path):
            st.error("❌ 路径不存在！请检查 resources 文件夹。")
        elif os.path.isdir(sobtop_path):
            st.error("❌ 路径指向的是文件夹，必须指向 sobtop.exe 文件！")
        elif not sobtop_path.lower().endswith(".exe"):
             st.warning("⚠️ 路径似乎不是 .exe 文件")
             sobtop_ready = True
        else:
            st.caption("✅ Sobtop 就绪")
            sobtop_ready = True

        st.markdown("---")
        st.subheader("Sobtop 参数")
        atom_type_choice = st.radio(
            "GAFF 原子类型菜单位置", 
            [1, 2], 
            index=0, 
            help="不同版本的 Sobtop 菜单顺序可能不同。通常选择 1 或 2。"
        )

    # --- 主界面 ---
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📂 步骤 1：上传文件")
        uploaded_file = st.file_uploader("上传对接后的配体文件 (.pdbqt)", type=["pdbqt"])

    with col2:
        st.subheader("🚀 步骤 2：执行转换")
        st.write("确认配置无误后点击下方按钮：")
        run_btn = st.button('开始处理任务', disabled=(uploaded_file is None or not sobtop_ready))

    # --- 任务处理 ---
    if run_btn and uploaded_file:
        process_task(uploaded_file, obabel_path, sobtop_path, atom_type_choice)

# ==========================================
# 3. 核心逻辑：任务处理函数
# ==========================================
def process_task(uploaded_file, obabel_path, sobtop_path, atom_type_choice):
    """
    执行具体转换任务的函数 (修复版：移除不兼容参数)
    """
    with st.spinner("正在处理任务，请稍候..."):
        log_expander = st.expander("📜 运行日志 (实时更新)", expanded=True)
        
        try:
            # 1. 路径预检
            sobtop_exec = os.path.abspath(sobtop_path)
            sobtop_dir = os.path.dirname(sobtop_exec)
            
            if not os.path.exists(sobtop_dir):
                st.error(f"❌ Sobtop 目录不存在: {sobtop_dir}\n请在侧边栏检查路径设置。")
                return
            
            # 创建临时目录
            with tempfile.TemporaryDirectory() as tmpdir:
                
                # --- 0. 准备文件 (使用安全文件名) ---
                original_stem = Path(uploaded_file.name).stem
                safe_base_name = "ligand_temp"
                input_path = os.path.join(tmpdir, f"{safe_base_name}.pdbqt")
                
                with open(input_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                log_expander.write(f"📄 文件已上传，内部处理名为: {safe_base_name}")

                # --- 1. 运行 OpenBabel ---
                log_expander.write("🔄 正在运行 OpenBabel (加氢并计算 Gasteiger 电荷)...")
                mol2_filename = f"{safe_base_name}.mol2"
                mol2_path = os.path.join(tmpdir, mol2_filename)

                ob_cmd = [
                    obabel_path,
                    "-ipdbqt", input_path,
                    "-omol2", "-O", mol2_path,
                    "-f", "1", "-l", "1",
                    "-h",
                    "--partialcharge", "gasteiger"
                ]

                # Windows 下可能需要 shell=True
                use_shell = True if os.name == 'nt' else False
                ob_proc = subprocess.run(ob_cmd, capture_output=True, text=True, shell=use_shell)
                
                if ob_proc.returncode != 0:
                    st.error("❌ OpenBabel 运行失败")
                    st.text_area("错误日志", ob_proc.stderr)
                    return
                
                if not os.path.exists(mol2_path):
                    st.error("❌ 转换失败：未生成 .mol2 文件")
                    return

                # --- 2. 运行 Sobtop ---
                log_expander.write(f"🔄 准备运行 Sobtop (目录: {sobtop_dir})...")
                
                mol2_in_sobtop_dir = os.path.join(sobtop_dir, mol2_filename)
                
                try:
                    # 复制文件
                    shutil.copy(mol2_path, mol2_in_sobtop_dir)
                    
                    # 构造输入序列 (2-1-2-4 流程 + 回车防卡死)
                    input_seq = f"{mol2_filename}\n2\n\n1\n2\n4\n\n\n\n"
                    
                    # 运行 Sobtop
                    sob_proc = subprocess.Popen(
                        [sobtop_exec],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        cwd=sobtop_dir,
                        shell=False
                    )
                    
                    stdout, stderr = sob_proc.communicate(input=input_seq)
                    
                    # --- 3. 回收结果 ---
                    src_gro = os.path.join(sobtop_dir, f"{safe_base_name}.gro")
                    src_itp = os.path.join(sobtop_dir, f"{safe_base_name}.itp")
                    src_top = os.path.join(sobtop_dir, f"{safe_base_name}.top")
                    
                    target_gro = os.path.join(tmpdir, f"{original_stem}.gro")
                    target_itp = os.path.join(tmpdir, f"{original_stem}.itp")
                    target_top = os.path.join(tmpdir, f"{original_stem}.top")
                    
                    success_flag = False
                    if os.path.exists(src_gro) and os.path.exists(src_itp):
                        if os.path.exists(target_gro): os.remove(target_gro)
                        shutil.move(src_gro, target_gro)
                        
                        if os.path.exists(target_itp): os.remove(target_itp)
                        shutil.move(src_itp, target_itp)
                        
                        if os.path.exists(src_top):
                            if os.path.exists(target_top): os.remove(target_top)
                            shutil.move(src_top, target_top)
                            
                        success_flag = True
                    
                    if success_flag:
                        st.success("🎉 转换成功！")
                        log_expander.write("✅ Sobtop 运行结束，结果已打包")
                        
                        zip_filename = f"{original_stem}_gmx_files.zip"
                        zip_path = os.path.join(tmpdir, zip_filename)
                        
                        with zipfile.ZipFile(zip_path, 'w') as zipf:
                            zipf.write(target_gro, f"{original_stem}.gro")
                            zipf.write(target_itp, f"{original_stem}.itp")
                            if os.path.exists(target_top):
                                zipf.write(target_top, f"{original_stem}.top")
                        
                        with open(zip_path, "rb") as f:
                            # 修复：移除了 type="primary" 参数
                            st.download_button(
                                label="📥 下载结果包",
                                data=f,
                                file_name=zip_filename,
                                mime="application/zip"
                            )
                        
                        with st.expander("查看 Sobtop 输出详情"):
                            st.text(stdout)
                    else:
                        st.error("❌ Sobtop 未能生成预期文件")
                        st.write("未能找到生成的 .gro 或 .itp 文件。")
                        st.text_area("Sobtop 标准输出", stdout, height=200)
                        st.text_area("Sobtop 错误输出", stderr, height=100)

                finally:
                    # --- 4. 强制清理 ---
                    if os.path.exists(mol2_in_sobtop_dir):
                        try:
                            os.remove(mol2_in_sobtop_dir)
                        except Exception as e:
                            print(f"清理临时文件失败: {e}")

        except Exception as e:
            st.error(f"❌ 系统异常: {e}")

if __name__ == "__main__":
    main()