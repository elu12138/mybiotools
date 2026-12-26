import streamlit as st
import os
import sys
import time
import subprocess
import importlib
import time
from collections import deque
import html  # 用于转义日志中的特殊字符

# ==========================================
# 0. 优先执行：兼容旧版 Streamlit
# ==========================================
if not hasattr(st, "rerun"):
    st.rerun = st.experimental_rerun

# ==========================================
# 1. 自动依赖安装与环境自检
# ==========================================
PACKAGE_MAPPING = {
    "pandas": "pandas",
    "biopython": "Bio",
    "seaborn": "seaborn",
    "matplotlib": "matplotlib",
    "psutil": "psutil"
}

def install_packages():
    missing = []
    for pip_name, import_name in PACKAGE_MAPPING.items():
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing.append(pip_name)
    
    if missing:
        placeholder = st.empty()
        placeholder.warning(f"检测到缺失依赖: {', '.join(missing)}，正在自动安装...")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install"] + missing + ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]
            )
            placeholder.success("依赖安装完成！即将刷新页面...")
            time.sleep(1)
            st.rerun()
        except Exception as e:
            placeholder.error(f"自动安装失败: {e}\n\n请手动运行:\n{sys.executable} -m pip install {' '.join(missing)}")
            st.stop()

install_packages()

import pandas as pd
import psutil
import seaborn as sns
import matplotlib.pyplot as plt
import re

# 引入后端
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.foldx_engine import FoldXEngine

st.set_page_config(page_title="FoldX Pro Monitor", page_icon="🧬", layout="wide")

# ==========================================
# 3. 核心组件：通用流程监控器 (HTML 渲染版)
# ==========================================
import time
from collections import deque # 需要在文件顶部引入

# ==========================================
# 4. 核心组件：通用流程监控器 (性能优化版)
# ==========================================
def monitor_process(generator_func, task_name="任务"):
    col_p, col_t, col_c, col_m = st.columns([4, 2, 2, 2])
    with col_p:
        prog_bar = st.progress(0, text=f"{task_name} 初始化...")
    with col_t:
        time_metric = st.empty()
    with col_c:
        cpu_metric = st.empty()
    with col_m:
        ram_metric = st.empty()
    
    with st.expander(f"📜 {task_name} 实时日志 (仅显示最新200行以防止卡顿)", expanded=True):
        log_placeholder = st.empty()
    
    start_time = time.time()
    last_update_time = 0  # 记录上次刷新UI的时间
    
    # 【优化点1】：使用双端队列，只保留最后 200 行日志，防止浏览器 DOM 爆炸
    log_buffer = deque(maxlen=200) 
    
    # 黑色终端风格日志框
    log_style = """
    <div style="
        height: 300px;
        overflow-y: auto;
        background-color: #0e1117; 
        color: #fafafa;
        padding: 10px;
        border-radius: 5px;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 12px;
        line-height: 1.5;
        white-space: pre-wrap;
        border: 1px solid #333;
        display: flex;
        flex-direction: column-reverse; /* 让滚动条默认在最底部 */
    ">
    """
    
    try:
        for item in generator_func:
            if isinstance(item, tuple):
                # 任务结束，执行最后一次满进度刷新
                elapsed = time.time() - start_time
                prog_bar.progress(100, text=f"{task_name} 完成")
                time_metric.metric("总耗时", f"{elapsed:.1f}s")
                
                safe_log = html.escape("\n".join(log_buffer))
                log_placeholder.markdown(f'{log_style}<div>{safe_log}</div></div>', unsafe_allow_html=True)
                return item
            else:
                line = item
                log_buffer.append(line)
                
                current_time = time.time()
                
                # 【优化点2】：节流 (Throttle) - 每 0.5 秒才向浏览器发送一次渲染指令
                if current_time - last_update_time > 0.5:
                    # 实时刷新 HTML
                    safe_log = html.escape("\n".join(log_buffer))
                    log_placeholder.markdown(f'{log_style}<div>{safe_log}</div></div>', unsafe_allow_html=True)
                    
                    elapsed = current_time - start_time
                    time_metric.metric("已用时间", f"{elapsed:.1f}s")
                    
                    try:
                        cpu = psutil.cpu_percent(interval=None)
                        ram = psutil.virtual_memory().percent
                        cpu_metric.metric("CPU", f"{cpu}%")
                        ram_metric.metric("内存", f"{ram}%")
                    except: pass
                    
                    # 假进度条动画
                    prog_val = int((time.time() * 10) % 100)
                    prog_bar.progress(prog_val, text=f"{task_name} 运行中... {line[:30]}...")
                    
                    last_update_time = current_time
                
    except Exception as e:
        st.error(f"运行流中断: {e}")
        return False, None, str(e)

# ==========================================
# 4. 侧边栏配置
# ==========================================
with st.sidebar:
    st.header("⚙️ 引擎配置")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_foldx = os.path.join(base_dir, "resources", "foldx.exe")
    default_rota = os.path.join(base_dir, "resources", "rotabase.txt")
    
    foldx_path = st.text_input("FoldX 路径", value=default_foldx if os.path.exists(default_foldx) else "")
    rota_path = st.text_input("Rotabase.txt 路径", value=default_rota if os.path.exists(default_rota) else "")
    
    if foldx_path and os.path.exists(foldx_path):
        engine = FoldXEngine(foldx_path, rota_path)
        st.success("✅ 引擎就绪")
    else:
        st.error("❌ 请配置 FoldX")
        st.stop()
    
    st.divider()
    st.info("提示：首次在新电脑运行会自动安装依赖。")

if "current_pdb" not in st.session_state: st.session_state.current_pdb = None
if "pdb_name" not in st.session_state: st.session_state.pdb_name = ""

st.title("🧬 FoldX 全流程监控工作站")

# ==========================================
# 5. 主界面 Tabs
# ==========================================
tabs = st.tabs(["🛠️ 修复 (Repair)", "🧬 突变 (Mutate)", "🤝 结合能 (Interaction)", "⚖️ 稳定性 (Stability)"])

# --- Tab 1: 修复 ---
with tabs[0]:
    st.header("Step 1: 结构修复")
    uploaded_file = st.file_uploader("上传 PDB", type=["pdb"])
    
    if uploaded_file:
        if st.button("🚀 启动修复任务", type="primary"):
            raw_path = os.path.join("temp_raw.pdb")
            with open(raw_path, "wb") as f:
                f.write(uploaded_file.getvalue())
            
            result = monitor_process(engine.run_repair_stream(raw_path), "RepairPDB")
            
            if result:
                success, rep_pdb, wd = result
                if success:
                    st.session_state.current_pdb = rep_pdb
                    st.session_state.pdb_name = uploaded_file.name
                    st.success("✅ 修复完成")
                else:
                    st.error("修复失败")
                    # 使用 HTML 显示错误信息，保持风格统一且可滚动
                    st.markdown(f'<div style="height:200px;overflow-y:auto;background:#ffeeee;color:#aa0000;padding:10px;white-space:pre-wrap;">{html.escape(wd)}</div>', unsafe_allow_html=True)

    if st.session_state.current_pdb:
        st.success(f"当前加载: {st.session_state.pdb_name}")
        with open(st.session_state.current_pdb, "rb") as f:
            st.download_button("📥 下载修复后 PDB", f, "Repaired.pdb")

# --- Tab 2: 突变 ---
with tabs[1]:
    st.header("🧬 突变预测与分析")
    if not st.session_state.current_pdb: 
        st.warning("⚠️ 请先在 [🛠️ 修复 (Repair)] 标签页中完成结构修复并加载 PDB。")
        st.stop()
    
    seq_df = engine.extract_sequence_info(st.session_state.current_pdb)
    
    # 初始化更稳健的列表状态管理
    if "mut_list" not in st.session_state: 
        st.session_state.mut_list = []
        
    col_left, col_right = st.columns([1.2, 1])
    
    # ==========================================
    # 左侧：突变任务构建区
    # ==========================================
    with col_left:
        st.subheader("🛠️ 突变任务构建")
        
        if not seq_df.empty:
            # 引入子标签页隔离不同的任务构建方式
            build_tabs = st.tabs(["🎯 手动单点突变", "🌊 全序列自动扫描"])
            
            # --- 模式 1: 单点手动 ---
            with build_tabs[0]:
                opts = seq_df.apply(lambda x: f"{x['Chain']}链 {x['Code']}{x['ResID']} {'(界面)' if x['Is_Interface'] else ''}", axis=1)
                sel = st.selectbox("1. 选择要突变的位点 (Wild Type)", opts)
                row = seq_df.iloc[opts[opts==sel].index[0]]
                
                aa = st.selectbox("2. 选择目标氨基酸 (Mutant)", list("ARNDCQEGHILKMFPSTWYV"))
                code = f"{row['Code']}{row['Chain']}{row['ResID']}{aa}"
                
                if st.button("➕ 添加到突变列表"):
                    if code[0] == code[-1]:
                        st.warning("⚠️ 突变前后氨基酸相同，无需添加。")
                    elif code not in st.session_state.mut_list:
                        st.session_state.mut_list.append(code)
                        st.success(f"已添加: {code}")
                    else:
                        st.info("该突变已在列表中。")

            # --- 模式 2: 全序列批量扫描 (全新功能) ---
            with build_tabs[1]:
                st.info("💡 自动遍历选定链的所有残基，生成高通量突变队列。")
                chains = seq_df['Chain'].unique()
                target_chain = st.selectbox("1. 选择要扫描的链", chains)
                
                scan_mode = st.radio("2. 选择扫描策略", [
                    "🅰️ 丙氨酸扫描 (Alanine Scan) - 将所有非A残基突变为A，探究关键残基 (推荐)", 
                    "🌈 深度饱和扫描 (Deep Mutational Scan) - 将每个位点突变为其余19种氨基酸 (⚠️耗时极长)"
                ])
                
                if st.button("⚡ 一键生成全序列任务"):
                    chain_df = seq_df[seq_df['Chain'] == target_chain]
                    new_muts = []
                    
                    if "丙氨酸" in scan_mode:
                        for _, r in chain_df.iterrows():
                            if r['Code'] != 'A' and r['Code'] != 'X': # 排除未识别残基
                                new_muts.append(f"{r['Code']}{r['Chain']}{r['ResID']}A")
                    else:
                        for _, r in chain_df.iterrows():
                            if r['Code'] == 'X': continue
                            for target_aa in "ARNDCQEGHILKMFPSTWYV":
                                if target_aa != r['Code']:
                                    new_muts.append(f"{r['Code']}{r['Chain']}{r['ResID']}{target_aa}")
                                    
                    # 覆盖现有列表并刷新
                    st.session_state.mut_list = new_muts
                    st.success(f"✅ 成功生成 {len(new_muts)} 个突变任务！请在下方列表确认。")
                    st.rerun()

            # --- 底部共享区域：列表管理 ---
            st.divider()
            c_btn1, c_btn2 = st.columns([1, 1])
            with c_btn1:
                st.caption(f"当前队列: **{len(st.session_state.mut_list)}** 个突变")
            with c_btn2:
                if st.button("🗑️ 清空列表"):
                    st.session_state.mut_list = []
                    st.rerun()
                    
        # 文本框与内部 List 双向绑定同步
        mut_text_val = "\n".join(st.session_state.mut_list)
        mut_text = st.text_area("待执行突变队列 (支持手动修改/粘贴，每行一个)", value=mut_text_val, height=200)
        
        current_muts = [m.strip() for m in mut_text.split('\n') if m.strip()]
        if current_muts != st.session_state.mut_list:
            st.session_state.mut_list = current_muts

    # ==========================================
    # 右侧：计算与执行区
    # ==========================================
    with col_right:
        st.subheader("🚀 执行计算")
        
        st.markdown("**📌 模式 A：执行左侧任务队列 (ddG 计算)**")
        if st.button("开始计算队列中的突变", type="primary"):
            if not st.session_state.mut_list:
                st.error("请先在左侧添加突变任务！")
            else:
                # 提示用户如果任务过多可能需要的时间
                if len(st.session_state.mut_list) > 100:
                    st.warning(f"⚠️ 任务量较大 ({len(st.session_state.mut_list)}个)，预计需要较长时间，请耐心等待网页保持开启。")
                    
                result = monitor_process(engine.run_build_model_stream(st.session_state.current_pdb, st.session_state.mut_list), "BuildModel")
                if result:
                    success, df, wd = result
                    if success:
                        st.session_state.last_ddg_df = df
                        st.session_state.last_ddg_muts = st.session_state.mut_list
                    else:
                        st.error("FoldX 计算失败")
                        st.markdown(f'<div style="height:200px;overflow-y:auto;background:#ffeeee;color:#aa0000;padding:10px;white-space:pre-wrap;">{html.escape(wd)}</div>', unsafe_allow_html=True)
                        
        st.divider()
        
        st.markdown("**📌 模式 B：单点饱和突变热图**")
        st.caption(f"依赖左侧【手动单点】面板当前选中的位点")
        if st.button("🔥 一键生成该位点热图"):
            wt, chain, rid = row['Code'], row['Chain'], row['ResID']
            scan_muts = [f"{wt}{chain}{rid}{a}" for a in "ARNDCQEGHILKMFPSTWYV" if a != wt]
            result = monitor_process(engine.run_build_model_stream(st.session_state.current_pdb, scan_muts), f"Saturation {chain}{rid}")
            
            if result and result[0]:
                df = result[1]
                try:
                    mut_aa_list = []
                    for m in scan_muts:
                        mut_aa_list.extend([m[-1]] * 3)
                    
                    if len(mut_aa_list) > len(df): mut_aa_list = mut_aa_list[:len(df)]
                    elif len(mut_aa_list) < len(df): mut_aa_list.extend(['?'] * (len(df) - len(mut_aa_list)))
                        
                    df['MutAA'] = mut_aa_list
                    plot_data = df.groupby('MutAA')['Total(ddG)'].mean().reindex(list("ARNDCQEGHILKMFPSTWYV"))
                    
                    fig, ax = plt.subplots(figsize=(10, 2))
                    sns.heatmap(plot_data.to_frame().T, cmap="bwr", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={'label': 'ddG (kcal/mol)'})
                    ax.set_title(f"Saturation Mutagenesis at {wt}{rid} (Chain {chain})")
                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"热图绘制解析失败: {e}")
                    st.dataframe(df)

    # ==========================================
    # 底部：结果持久化展示区
    # ==========================================
    if "last_ddg_df" in st.session_state and not st.session_state.last_ddg_df.empty:
        st.divider()
        st.subheader("📊 突变能量结果评估 (ddG)")
        
        df_to_show = st.session_state.last_ddg_df
        if "Total(ddG)" in df_to_show.columns:
            st.dataframe(df_to_show.style.apply(
                lambda x: ['background: #d4edda' if pd.notna(v) and float(v) < 0 else 'background: #f8d7da' if pd.notna(v) and float(v) > 0 else '' for v in x], 
                subset=['Total(ddG)']
            ), use_container_width=True)
        else:
            st.dataframe(df_to_show, use_container_width=True)
            
        with st.expander("🎨 生成 3D 映射 PDB (B-factor 替换为 ddG)"):
            st.info("对于【全序列丙氨酸扫描】，生成此 PDB 并在 PyMOL 中按 B-factor 染色 (命令: `spectrum b, blue_white_red`)，可一秒找出对蛋白质稳定性至关重要的骨架核心枢纽残基！")
            if st.button("执行 B-factor 映射"):
                try:
                    if "Total(ddG)" in df_to_show.columns:
                        vals = df_to_show['Total(ddG)'].values
                        avg_ddgs = [vals[i:i+3].mean() for i in range(0, len(vals), 3)]
                        ddg_map = {}
                        for i, m in enumerate(st.session_state.last_ddg_muts):
                            match = re.match(r"([A-Z])([A-Za-z0-9])(\d+)([A-Z])", m)
                            if match:
                                k = f"{match.group(2)}{match.group(3)}"
                                v = avg_ddgs[i] if i < len(avg_ddgs) else 0
                                if k not in ddg_map or v < ddg_map[k]: 
                                    ddg_map[k] = v
                                    
                        path = "mapped.pdb"
                        if engine.map_ddg_to_bfactor(st.session_state.current_pdb, ddg_map, path):
                            st.success("✅ 映射成功！")
                            with open(path,"rb") as f: 
                                st.download_button("📥 下载 mapped.pdb", f, "mapped.pdb")
                        else:
                            st.error("映射失败：PDB 处理异常")
                    else:
                        st.warning("结果中没有 Total(ddG) 列，无法映射。")
                except Exception as e: 
                    st.error(f"映射出错: {e}")

# --- Tab 3 & 4 (流式调用) ---
with tabs[2]:
    if st.button("分析结合能"):
        result = monitor_process(engine.run_analyse_complex_stream(st.session_state.current_pdb), "AnalyseComplex")
        if result and result[0]: st.dataframe(result[1])
        elif result: st.error("失败"); st.markdown(f'<div style="height:200px;overflow-y:auto;background:#ffeeee;color:#aa0000;padding:10px;white-space:pre-wrap;">{html.escape(result[2])}</div>', unsafe_allow_html=True)

with tabs[3]:
    if st.button("计算稳定性"):
        result = monitor_process(engine.run_stability_stream(st.session_state.current_pdb), "Stability")
        if result and result[0]: st.dataframe(result[1].T)
        elif result: st.error("失败"); st.markdown(f'<div style="height:200px;overflow-y:auto;background:#ffeeee;color:#aa0000;padding:10px;white-space:pre-wrap;">{html.escape(result[2])}</div>', unsafe_allow_html=True)