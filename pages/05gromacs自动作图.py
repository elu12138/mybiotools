# -*- coding: utf-8 -*-
"""
05 GROMACS 自动作图 (v4.1)
==========================
* 自动识别 XVG 类型并分组 (RMSD / RMSF / Rg / H-bond / SASA / 能量 / PCA ...)
* 可开关的曲线平滑 (高斯 / 滑动平均 / Savitzky-Golay, 可叠加原始曲线)
* 可开关的均值线 (均值 / 中位数, 可选 ±SD / ±SEM 误差带与数值标注, 跨重复体系均值带)
* 分析窗口 (只统计平衡后区间, 窗口外阴影)
* 自由能景观 FEL: 二维热图(带等值线/盆地标注/边缘一维 PMF) + 三维交互 + 三维静态
* 分布图 (小提琴 / 箱线 / 直方图 / KDE) + 显著性检验标注
* 多面板组合图 (A/B/C 编号), 期刊级导出 (PNG/PDF/SVG/EPS/TIFF 600 dpi)
* 命名逻辑优化: 自动清洗曲线名 / 文件名 / 图注, 全部可在界面修改

依赖: streamlit, numpy, pandas, scipy, matplotlib, plotly
"""

import os
import sys
from contextlib import nullcontext

import numpy as np
import pandas as pd

import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# --- 保证 pages/ 下的脚本也能 import 到项目根的 utils 包 ---
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import utils.gromacs_plot_lib as G
except Exception as _e:                                   # pragma: no cover
    st.set_page_config(page_title="GROMACS 绘图大师", page_icon="🎨", layout="wide")
    st.error("核心库 utils/gromacs_plot_lib.py 导入失败: %s" % _e)
    st.caption("请确认该文件与 pages/05gromacs自动作图.py 同属一个项目目录。")
    st.stop()

st.set_page_config(page_title="GROMACS 绘图大师 v4.1", page_icon="🎨", layout="wide")

SMOOTH_METHODS = {"gaussian": "高斯滤波 (Gaussian)", "moving": "滑动平均 (Moving average)",
                  "savgol": "Savitzky-Golay 滤波"}
MEAN_KINDS = {"mean": "均值 Mean", "median": "中位数 Median"}
MEAN_BANDS = {"none": "不显示误差带", "sd": "± 标准差 SD", "sem": "± 标准误 SEM"}
DIST_KINDS = {"violin": "小提琴图 (Violin)", "box": "箱线图 (Box)",
              "box+strip": "箱线图 + 散点", "hist": "直方图 (Histogram)",
              "kde": "核密度曲线 (KDE)"}


# =====================================================================
# 工具函数
# =====================================================================

@st.cache_data(show_spinner=False)
def cached_parse(name, data_bytes):
    """解析 XVG(带缓存)。"""
    return G.parse_xvg_content(data_bytes.decode("utf-8", errors="ignore"))


def build_catalog(uploaded_files, ps2ns=True):
    """把上传的文件整理成"曲线目录": 每条曲线 = 一个文件的一列数据。"""
    catalog = []
    for f in uploaded_files:
        df, meta = cached_parse(f.name, f.getvalue())
        if df is None or df.empty:
            continue
        ftype = G.detect_file_type(f.name)
        base = G.clean_label(f.name, ftype)
        conv = bool(ps2ns and G.needs_ps_conversion(meta, ftype))
        x = df["X"].values.astype(float)
        if conv:
            x = x / 1000.0
        ycols = [c for c in df.columns if c != "X"]
        for ci, col in enumerate(ycols):
            label = base if len(ycols) == 1 else "%s (%s)" % (base, col)
            catalog.append(dict(key="%s::%s" % (f.name, col), name=f.name, col=col,
                                ftype=ftype, label=label, x=x, y=df[col].values.astype(float),
                                meta=meta, converted=conv))
    return catalog


def catalog_by_type(catalog):
    """按类型分组, 保持出现顺序。"""
    groups = {}
    for e in catalog:
        groups.setdefault(e["ftype"], []).append(e)
    return groups


def coord_label(entry):
    """反应坐标的默认轴标签: 优先用该分析类型的标准物理量名, 而不是文件名。"""
    tm = G.TYPE_META.get(entry["ftype"], G.TYPE_META["user"])
    if entry["ftype"] != "user" and tm.get("y"):
        return tm["y"]
    return entry["label"]


def unique_series_labels(entries):
    """同一张图里的曲线名去重。"""
    labs = G.unique_labels([e["label"] for e in entries])
    out = []
    for e, lab in zip(entries, labs):
        d = dict(e)
        d["label"] = lab
        out.append(d)
    return out


def save_figure(fig, gcfg, base_title, suffix, key_prefix, extra_buttons=()):
    """渲染导出按钮组(按侧边栏选择的格式)。"""
    formats = gcfg["formats"]
    if not formats:
        st.caption("⚠️ 未选择导出格式，请在左侧侧边栏勾选。")
        return
    cols = st.columns(min(len(formats) + len(extra_buttons), 4))
    idx = 0
    for fmt in formats:
        label, mime = G.EXPORT_FORMATS[fmt]
        dpi = 600 if fmt == "tif" else gcfg["export_dpi"]
        try:
            data = G.fig_to_bytes(fig, fmt, dpi=dpi, transparent=gcfg["transparent"])
        except Exception as e:
            with cols[idx % len(cols)]:
                st.error("%s 导出失败: %s" % (fmt.upper(), e))
            idx += 1
            continue
        fname = G.safe_filename(base_title, suffix, fmt, stamp=gcfg["timestamp"])
        with cols[idx % len(cols)]:
            st.download_button(label="💾 " + label.split(" (")[0], data=data,
                               file_name=fname, mime=mime,
                               key="%s_%s_%s" % (key_prefix, fmt, suffix))
        idx += 1
    for btn in extra_buttons:
        with cols[idx % len(cols)]:
            st.download_button(label=btn["label"], data=btn["data"],
                               file_name=btn["file_name"], mime=btn["mime"],
                               key="%s_%s" % (key_prefix, btn["label"]))
        idx += 1


def frame_step_hint(entries, method, window):
    """把滑动平均窗口换算成物理时长, 用于提示。"""
    if method != "moving" or not entries:
        return ""
    dt = G.window_dt(entries[0]["x"])
    if dt is None:
        return ""
    return "（约 %.2f %s，按第一帧间隔估算）" % (window * dt, "ns" if entries[0].get("converted") else "")


# =====================================================================
# 侧边栏: 全局画布 / 字体 / 配色 / 导出设置
# =====================================================================

with st.sidebar:
    st.header("📐 画布与字体")
    preset = st.selectbox("期刊图幅预设", list(G.JOURNAL_SIZES.keys()), index=2,
                          help="按期刊排版习惯选择图幅：单栏约 8.5 cm，双栏约 17.5 cm")
    if G.JOURNAL_SIZES[preset] is None:
        cc1, cc2 = st.columns(2)
        w_cm = cc1.number_input("宽 (cm)", 4.0, 40.0, 12.0, 0.5)
        h_cm = cc2.number_input("高 (cm)", 4.0, 40.0, 8.0, 0.5)
    else:
        w_cm, h_cm = G.JOURNAL_SIZES[preset]
        st.caption("图幅: %.1f × %.1f cm" % (w_cm, h_cm))

    font = st.selectbox("字体", G.FONT_CHOICES, index=0,
                        help="纯英文论文推荐 Times New Roman / Arial；含中文标题请选 SimSun / 黑体 / 雅黑（matplotlib 3.5 不支持字体回退，中英混排会自动切换为宋体）")
    font_size = st.number_input("基础字号", 6.0, 30.0, 12.0, 0.5)
    disp_dpi = st.selectbox("显示清晰度 (DPI)", [100, 150, 200, 300], index=1)
    line_width = st.slider("曲线粗细", 0.5, 5.0, 2.0, 0.1)

    st.divider()
    st.header("🎨 配色")
    palette_name = st.selectbox("配色方案", list(G.PALETTES.keys()), index=0)
    use_palette = st.checkbox("用配色方案覆盖逐条颜色", value=True,
                              help="勾选后忽略标签页里手选的颜色；取消勾选即可逐条自定义颜色")
    palette = G.PALETTES[palette_name]

    st.divider()
    st.header("📤 导出")
    formats = st.multiselect("导出格式", list(G.EXPORT_FORMATS.keys()), default=["png", "pdf"],
                             format_func=lambda kk: G.EXPORT_FORMATS[kk][0])
    export_dpi = st.selectbox("位图导出 DPI", [300, 600, 150, 1200], index=0,
                              help="期刊通常要求 300 dpi 以上；TIFF 固定按 600 dpi 输出")
    transparent = st.checkbox("导出背景透明 (PNG/TIFF)", value=False)
    timestamp = st.checkbox("文件名加时间戳", value=False)

    st.divider()
    ps2ns = st.checkbox("X 轴 ps → ns", value=True,
                        help="GROMACS 时间轴一般是 ps，换算成 ns 更符合论文习惯")

    with st.expander("ℹ️ 环境信息"):
        st.caption("matplotlib %s ｜ 矢量导出(PDF/EPS) %s" % (
            plt.matplotlib.__version__,
            "可用" if G.LXML_STATUS != "broken" else "已启用兼容模式(lxml 损坏，已自动回退到标准库 XML)"))
        st.caption("字体配置: pdf.fonttype=42 / svg.fonttype=none（文字可在 AI / Inkscape 中编辑）")

gcfg = dict(
    figsize=(w_cm / 2.54, h_cm / 2.54), font=font, font_size=font_size, disp_dpi=int(disp_dpi),
    line_width=line_width, colors=palette if use_palette else None,
    use_palette=use_palette, transparent=transparent, export_dpi=int(export_dpi),
    formats=formats, timestamp=timestamp, ps2ns=ps2ns,
)


# =====================================================================
# 主界面: 上传 + 数据目录
# =====================================================================

st.title("🎨 GROMACS 数据绘图大师 v4.1")
st.markdown(
    "上传 GROMACS 的 XVG 文件即可自动分类绘图：**可开关的曲线平滑**、**可开关的均值线(±SD/±SEM)**、"
    "**二维/三维自由能景观 (FEL)**、**分布图与显著性检验**、**多面板组合图**，"
    "并支持 **PNG / PDF / SVG / EPS / TIFF(600 dpi)** 期刊级导出。")

uploaded_files = st.file_uploader("拖拽 .xvg / .dat 文件到此处（支持多选）",
                                  type=["xvg", "dat", "txt"], accept_multiple_files=True)

if not uploaded_files:
    st.info("👋 请上传 GROMACS 分析文件，例如 rmsd.xvg、gyrate.xvg、rmsf.xvg、hbond.xvg、sasa.xvg。\n\n"
            "自由能景观 (FEL) 需要两条反应坐标（例如 RMSD + Rg，或 PCA 的 PC1 + PC2）。")
    st.stop()

catalog = build_catalog(uploaded_files, ps2ns=ps2ns)
if not catalog:
    st.error("未能从上传文件中解析出有效数据，请检查文件格式（应为 GROMACS XVG 文本）。")
    st.stop()

groups = catalog_by_type(catalog)
type_order = [t for t in G.TYPE_META if t in groups]

st.success("已加载 %d 个文件、%d 条曲线，识别到 %d 类分析：%s" % (
    len(uploaded_files), len(catalog), len(groups),
    "、".join(G.TYPE_META.get(t, G.TYPE_META["user"])["cn"] for t in type_order)))

if not any(G.font_family_name(font) == G.font_family_name(f) for f in G.MIXED_FONTS):
    _cjk_hit = any(G.contains_cjk(e["label"]) or G.contains_cjk(e["meta"].get("title", ""))
                   for e in catalog)
    if _cjk_hit:
        st.warning("图表文字里检测到中文，已自动改用宋体以保证中文字形正常"
                   "（matplotlib 3.5 不支持字体回退；需要纯英文投稿可在左侧改回 Times New Roman）。")

tab_traj, tab_fel, tab_dist, tab_panel = st.tabs([
    "📊 轨迹分析", "🏔️ 自由能景观 FEL", "📈 分布与统计", "🧩 多面板组合图"])


# =====================================================================
# 共性控件: 绘图风格
# =====================================================================

def style_controls(k, gcfg, wrap=True, default_hide_top=True):
    """网格 / 边框 / 刻度 / 图例 / 对数轴 等风格控件(各标签页共用)。

    Streamlit 不允许 expander 嵌套 expander, 因此当调用方已经处于某个 expander
    内部时必须传 wrap=False, 此时只输出一个小标题而不再另开折叠面板。
    """
    with (st.expander("🎛️ 绘图风格 (网格 / 边框 / 刻度 / 图例)", expanded=False)
          if wrap else nullcontext()):
        if not wrap:
            st.markdown("**🎛️ 绘图风格（网格 / 边框 / 刻度 / 图例）**")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**网格**")
            show_grid = st.checkbox("显示网格", value=True, key=k + "grid")
            grid_style = st.selectbox("网格线型", [":", "--", "-", "-."], key=k + "gstyle")
            grid_alpha = st.slider("网格透明度", 0.05, 1.0, 0.30, 0.05, key=k + "galpha")
        with c2:
            st.markdown("**边框与刻度**")
            hide_top = st.checkbox("隐藏上/右边框 (学术风格)", value=default_hide_top, key=k + "htop")
            spine_lw = st.slider("边框粗细", 0.5, 3.0, 1.5, 0.1, key=k + "slw")
            tick_dir = st.selectbox("刻度朝向", ["in", "out"], index=0, key=k + "tdir")
            minor_tick = st.checkbox("显示次刻度", value=True, key=k + "minor")
        with c3:
            st.markdown("**图例**")
            show_legend = st.checkbox("显示图例", value=True, key=k + "leg")
            legend_loc = st.selectbox("图例位置", ["best", "upper right", "upper left",
                                                   "lower right", "lower left", "center right"],
                                      key=k + "lloc")
            legend_ncol = st.number_input("图例列数", 1, 4, 1, key=k + "lncol")
            legend_frame = st.checkbox("图例加边框", value=False, key=k + "lframe")
        c4, c5, c6 = st.columns(3)
        with c4:
            bg_color = st.color_picker("图表背景色", "#FFFFFF", key=k + "bg")
        with c5:
            logx = st.checkbox("X 轴对数", value=False, key=k + "logx")
        with c6:
            logy = st.checkbox("Y 轴对数", value=False, key=k + "logy")
    return dict(show_grid=show_grid, grid_style=grid_style, grid_alpha=grid_alpha,
                hide_top=hide_top, spine_lw=spine_lw, tick_dir=tick_dir, minor_tick=minor_tick,
                show_legend=show_legend, legend_loc=legend_loc, legend_ncol=int(legend_ncol),
                legend_frame=legend_frame, bg_color=bg_color, logx=logx, logy=logy)


def merge_style(cfg, stl, gcfg):
    """把风格控件的结果并入绘图 cfg。"""
    cfg["grid"] = dict(show=stl["show_grid"], style=stl["grid_style"], alpha=stl["grid_alpha"])
    cfg["spines"] = dict(hide_top=stl["hide_top"], hide_right=stl["hide_top"],
                         lw=stl["spine_lw"], tick_dir=stl["tick_dir"], minor=stl["minor_tick"])
    cfg["legend"] = dict(show=stl["show_legend"], loc=stl["legend_loc"],
                         ncol=stl["legend_ncol"], frame=stl["legend_frame"])
    cfg["bg"] = stl["bg_color"]
    cfg["logx"] = stl["logx"]
    cfg["logy"] = stl["logy"]
    cfg["transparent"] = gcfg["transparent"]
    return cfg


# =====================================================================
# 标签页 1: 轨迹分析 (含平滑开关 / 均值线开关)
# =====================================================================

def render_trajectory_tab(ftype, entries, gcfg):
    """单个分析类型的完整绘图面板。"""
    tk = "tr_%s_" % ftype
    tm = G.TYPE_META.get(ftype, G.TYPE_META["user"])
    entries = unique_series_labels(entries)
    meta0 = entries[0]["meta"]
    def_title = G.suggest_title(meta0, ftype, entries[0]["name"])
    def_xl, def_yl = G.suggest_axis_labels(meta0, ftype, gcfg["ps2ns"])

    # ---------- 1. 命名与颜色 ----------
    with st.expander("🏷️ 1. 曲线命名与颜色（命名逻辑）", expanded=False):
        st.caption("曲线名由文件名自动清洗得到（会自动去掉 rmsd/gyrate/prod/rep 等冗余词），可在此直接改；"
                   "原始文件名在输入框提示里可见。")
        cols = st.columns(min(3, max(1, len(entries))))
        labels, picked = [], []
        for i, e in enumerate(entries):
            with cols[i % len(cols)]:
                lab = st.text_input("曲线名 %d" % (i + 1), value=e["label"], key=tk + "lab%d" % i,
                                    help="原始文件：%s（列 %s）" % (e["name"], e["col"]))
                c = st.color_picker("颜色 %d" % (i + 1),
                                    value=gcfg["colors"][i % len(gcfg["colors"])] if gcfg["colors"] else G.DEFAULT_COLORS[i % len(G.DEFAULT_COLORS)],
                                    key=tk + "col%d" % i)
                labels.append((lab or e["label"]).strip())
                picked.append(c)
        if gcfg["use_palette"]:
            st.caption("当前使用左侧配色方案统一着色（%s …）；取消该勾选即可启用上方自选颜色。"
                       % "、".join(picked[:3]))
    colors = gcfg["colors"][:max(1, len(entries))] if gcfg["use_palette"] else picked
    if len(colors) < len(entries):
        colors = list(colors) + [G.DEFAULT_COLORS[i % len(G.DEFAULT_COLORS)]
                                 for i in range(len(entries) - len(colors))]

    # ---------- 2. 标题与坐标轴 ----------
    with st.expander("📝 2. 标题与坐标轴", expanded=True):
        c1, c2, c3 = st.columns(3)
        title = c1.text_input("图表标题", value=def_title, key=tk + "title")
        xlabel = c2.text_input("X 轴标签", value=def_xl, key=tk + "xl")
        ylabel = c3.text_input("Y 轴标签", value=def_yl, key=tk + "yl")
        c4, c5, c6 = st.columns(3)
        show_title = c4.checkbox("显示标题", value=True, key=tk + "showt")
        xdig = c5.number_input("X 轴小数位（0=自动）", 0, 6, 0, key=tk + "xd")
        ydig = c6.number_input("Y 轴小数位（0=自动）", 0, 6, 0, key=tk + "yd")
        c7, c8, c9 = st.columns(3)
        use_xlim = c7.checkbox("自定义 X 范围", value=False, key=tk + "uxlim")
        use_ylim = c8.checkbox("自定义 Y 范围", value=False, key=tk + "uylim")
        panel_label = c9.text_input("面板编号 (如 A)", value="", key=tk + "plabel")

    xa = np.concatenate([np.asarray(e["x"], dtype=float) for e in entries])
    ya = np.concatenate([np.asarray(e["y"], dtype=float) for e in entries])
    xlo, xhi = float(np.nanmin(xa)), float(np.nanmax(xa))
    ylo, yhi = float(np.nanmin(ya)), float(np.nanmax(ya))
    with st.expander("🔎 自定义坐标范围", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        xmin = c1.number_input("X 最小", value=xlo, format="%.4f", key=tk + "xmin", disabled=not use_xlim)
        xmax = c2.number_input("X 最大", value=xhi, format="%.4f", key=tk + "xmax", disabled=not use_xlim)
        ymin = c3.number_input("Y 最小", value=ylo, format="%.4f", key=tk + "ymin", disabled=not use_ylim)
        ymax = c4.number_input("Y 最大", value=yhi, format="%.4f", key=tk + "ymax", disabled=not use_ylim)

    # ---------- 3. 平滑开关 ----------
    with st.expander("📉 3. 曲线平滑（可开关）", expanded=True):
        sm_enable = st.checkbox("启用平滑", value=False, key=tk + "sm_en",
                                help="论文里若做了平滑，需在方法/图注中说明平滑方式与窗口")
        c1, c2, c3 = st.columns(3)
        method = c1.selectbox("平滑方法", list(SMOOTH_METHODS.keys()),
                              format_func=lambda m: SMOOTH_METHODS[m], key=tk + "sm_m")
        sigma = 2.0
        window = 51
        poly = 2
        if method == "gaussian":
            sigma = c2.slider("sigma（高斯宽度，单位=取样点）", 0.5, 20.0, 2.0, 0.5, key=tk + "sm_sig")
            show_raw = c3.checkbox("叠加原始曲线", value=True, key=tk + "sm_raw")
        elif method == "moving":
            window = c2.number_input("滑动窗口（点数）", 3, 5001, 51, 2, key=tk + "sm_win")
            show_raw = c3.checkbox("叠加原始曲线", value=True, key=tk + "sm_raw")
        else:
            window = c2.number_input("窗口（点数，须为奇数）", 5, 5001, 51, 2, key=tk + "sm_win")
            poly = c3.number_input("多项式阶数", 1, 5, 2, key=tk + "sm_poly")
            show_raw = st.checkbox("叠加原始曲线", value=True, key=tk + "sm_raw")
        if sm_enable:
            hint = frame_step_hint(entries, method, window)
            if hint:
                st.caption("窗口时长 %s；平滑仅用于展示，统计量始终基于原始数据。" % hint)
            else:
                st.caption("平滑仅用于展示，统计量（均值/标准差）始终基于原始数据。")

    # ---------- 4. 均值线开关 ----------
    with st.expander("➖ 4. 均值线（可开关）", expanded=True):
        mn_show = st.checkbox("显示均值线", value=False, key=tk + "mn_sh",
                              help="每条曲线单独画一条水平统计线，可叠加误差带")
        c1, c2, c3 = st.columns(3)
        kind = c1.radio("统计量", list(MEAN_KINDS.keys()),
                        format_func=lambda kk: MEAN_KINDS[kk], key=tk + "mn_k",
                        horizontal=True, disabled=not mn_show)
        band = c2.radio("误差带", list(MEAN_BANDS.keys()),
                        format_func=lambda bb: MEAN_BANDS[bb], key=tk + "mn_b",
                        horizontal=True, disabled=not mn_show)
        annotate = c3.checkbox("标注 均值±SD 数值", value=True, key=tk + "mn_a", disabled=not mn_show)
        c4, c5, c6 = st.columns(3)
        mn_ls = c4.selectbox("线型", ["--", "-.", ":", "-"], key=tk + "mn_ls", disabled=not mn_show)
        mn_lw = c5.slider("线宽", 0.5, 3.0, 1.4, 0.1, key=tk + "mn_lw", disabled=not mn_show)
        cross = c6.checkbox("跨重复体系均值 ± SD 带", value=False, key=tk + "mn_cr",
                            disabled=not mn_show or len(entries) < 2,
                            help="把多条曲线当成同一体系的不同重复，画统一的均值 ± SD 阴影带")

    # ---------- 5. 分析窗口 ----------
    with st.expander("🪟 5. 分析窗口（只统计平衡后区间）", expanded=False):
        use_win = st.checkbox("启用分析窗口", value=False, key=tk + "w_en",
                              help="均值线与统计表只使用窗口内数据；常用于剔除平衡前的构象漂移")
        c1, c2 = st.columns(2)
        w_start = c1.number_input("起始 X", value=xlo, format="%.4f", key=tk + "w_s", disabled=not use_win)
        w_end = c2.number_input("结束 X", value=xhi, format="%.4f", key=tk + "w_e", disabled=not use_win)
        shade = st.checkbox("窗口外区域加灰底", value=True, key=tk + "w_sh", disabled=not use_win)

    # ---------- 6. 风格 ----------
    stl = style_controls(tk, gcfg)
    fill_zero = st.checkbox("曲线下方填充颜色", value=False, key=tk + "fill0")

    # ---------- 绘图 ----------
    st.divider()
    series = [dict(label=lab, x=np.asarray(e["x"], dtype=float), y=np.asarray(e["y"], dtype=float),
                   color=col)
              for lab, e, col in zip(labels, entries, colors)]
    cfg = dict(title=title, title_show=show_title, xlabel=xlabel, ylabel=ylabel,
               figsize=gcfg["figsize"], dpi=gcfg["disp_dpi"], font=gcfg["font"],
               font_size=gcfg["font_size"], line_width=gcfg["line_width"], colors=colors,
               smooth=dict(enable=sm_enable, method=method, sigma=sigma, window=int(window),
                           polyorder=int(poly), show_raw=show_raw),
               mean=dict(show=mn_show, kind=kind, band=band, annotate=annotate,
                         cross_replica=cross, ls=mn_ls, lw=mn_lw, use_curve_color=True),
               window=dict(start=w_start if use_win else None, end=w_end if use_win else None,
                           shade=shade),
               xlim=(xmin, xmax) if use_xlim else None,
               ylim=(ymin, ymax) if use_ylim else None,
               xdigits=(int(xdig) or None), ydigits=(int(ydig) or None),
               panel_label=(panel_label.strip() or None), fill_zero=fill_zero,
               transparent=gcfg["transparent"])
    cfg = merge_style(cfg, stl, gcfg)

    fig = G.make_trajectory_figure(series, cfg)
    st.pyplot(fig)

    # ---------- 统计表 ----------
    win = cfg["window"] if use_win else None
    stat_entries = []
    for lab, e in zip(labels, entries):
        _, yw = G.apply_window(np.asarray(e["x"], dtype=float), np.asarray(e["y"], dtype=float), win)
        stat_entries.append((lab, yw, ftype))
    df_stats = G.build_stats_table(stat_entries)
    with st.expander("📋 统计表（可直接用于论文表格）", expanded=False):
        if use_win:
            st.caption("统计区间：%.4f – %.4f（%.4f – %.4f 为完整区间）" % (w_start, w_end, xlo, xhi))
        st.dataframe(df_stats, use_container_width=True)
        st.caption("均值 ± SD 写作 mean ± SD；如需 mean ± SEM 请取 SEM 列。")

    # ---------- 导出 ----------
    st.markdown("**📤 导出图形与数据**")
    extra = []
    extra.append(dict(label="📊 统计表 CSV", mime="text/csv",
                      data=df_stats.to_csv(index=False).encode("utf-8-sig"),
                      file_name="%s_stats.csv" % G.safe_filename(title or ftype, stamp=False).rsplit(".", 1)[0]))
    proc = {}
    for lab, e in zip(labels, entries):
        proc[cfg["xlabel"] + " (%s)" % lab] = pd.Series(np.asarray(e["x"], dtype=float))
        proc[lab] = pd.Series(np.asarray(e["y"], dtype=float))
    df_proc = pd.DataFrame(proc)
    extra.append(dict(label="🧾 处理后数据 CSV", mime="text/csv",
                      data=df_proc.to_csv(index=False).encode("utf-8-sig"),
                      file_name="%s_data.csv" % G.safe_filename(title or ftype, stamp=False).rsplit(".", 1)[0]))
    save_figure(fig, gcfg, title or def_title, ftype, tk, extra_buttons=extra)
    plt.close(fig)


with tab_traj:
    if not type_order:
        st.warning("没有可绘制的曲线。")
    else:
        sub = st.tabs(["%s（%d 条）" % (G.TYPE_META.get(t, G.TYPE_META["user"])["cn"], len(groups[t]))
                       for t in type_order])
        for one, ftype in zip(sub, type_order):
            with one:
                render_trajectory_tab(ftype, groups[ftype], gcfg)


# =====================================================================
# 标签页 2: 自由能景观 (FEL) —— 二维 + 三维
# =====================================================================

def fig_pmf_1d(coord_label, centers, gvals, cfg, panel_label=None):
    """一维自由能剖面(PMF)小图。"""
    G.configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])
    fig.patch.set_facecolor(cfg["bg"])
    ax.set_facecolor(cfg["bg"])
    ax.plot(centers, gvals, color="#0072B2", lw=2.0)
    ax.fill_between(centers, 0, gvals, color="#56B4E9", alpha=0.30, lw=0)
    ax.set_xlabel(coord_label, fontsize=cfg["label_size"], fontweight="bold")
    ax.set_ylabel("DG (kJ/mol)", fontsize=cfg["label_size"], fontweight="bold")
    if cfg.get("title"):
        ax.set_title(cfg["title"], fontsize=cfg["title_size"], fontweight="bold", pad=10)
    ax.set_ylim(0, float(np.nanmax(gvals)) * 1.08 + 1e-6)
    G._apply_axes_style(ax, cfg)
    if panel_label:
        ax.text(-0.14, 1.06, panel_label, transform=ax.transAxes,
                fontsize=cfg["title_size"] + 1, fontweight="bold", va="top", ha="left")
    fig.tight_layout()
    return fig


with tab_fel:
    st.markdown("#### 🏔️ 自由能景观 (Free Energy Landscape)")
    st.caption("G(x, y) = -kT · ln P(x, y)，最低点归一化为 0。需要两条反应坐标："
               "常见组合为 RMSD + Rg，或 PCA 投影的 PC1 + PC2（也可用 gmx sham / 二面角）。")

    src = st.radio("数据来源", ["使用已上传的文件", "再单独上传两个文件"],
                   horizontal=True, key="fel_src")
    fel_cat = list(catalog)
    if src == "再单独上传两个文件":
        u1, u2 = st.columns(2)
        fx = u1.file_uploader("X 轴数据文件", type=["xvg", "dat", "txt"], key="fel_fx")
        fy = u2.file_uploader("Y 轴数据文件", type=["xvg", "dat", "txt"], key="fel_fy")
        if fx is not None and fy is not None:
            fel_cat = build_catalog([fx, fy], ps2ns=ps2ns) + fel_cat

    if len(fel_cat) < 2:
        st.warning("自由能景观至少需要两条曲线（两个反应坐标）。请上传 rmsd.xvg 与 gyrate.xvg 等文件。")
    else:
        opts = ["%s ｜ %s" % (e["name"], e["col"]) for e in fel_cat]

        def _default_idx(ftype, fallback):
            for i, e in enumerate(fel_cat):
                if e["ftype"] == ftype:
                    return i
            return fallback

        c1, c2 = st.columns(2)
        xi = c1.selectbox("X 反应坐标", range(len(opts)), format_func=lambda i: opts[i],
                          index=_default_idx("rmsd", 0), key="fel_xi")
        yi = c2.selectbox("Y 反应坐标", range(len(opts)), format_func=lambda i: opts[i],
                          index=_default_idx("gyrate", min(1, len(opts) - 1)), key="fel_yi")

        with st.expander("🧮 FEL 计算参数", expanded=True):
            p1, p2, p3, p4 = st.columns(4)
            temp = p1.number_input("模拟温度 (K)", 1.0, 1000.0, 300.0, 5.0, key="fel_T")
            bins = p2.number_input("网格数 (bins)", 10, 500, 80, 5, key="fel_bins")
            sigma = p3.slider("高斯平滑 sigma（0=不平滑）", 0.0, 5.0, 1.0, 0.1, key="fel_sig")
            starget = p4.selectbox("平滑对象", ["P", "G"], index=0, key="fel_st",
                                   help="P：先平滑概率密度再取对数（推荐）；G：直接平滑自由能面")
            p5, p6, p7 = st.columns(3)
            cutoff = p5.number_input("能量上限 ΔGmax (kJ/mol，0=自动)", 0.0, 500.0, 0.0, 5.0,
                                     key="fel_cut", help="超过该值的区域统一显示为色标最高色（经典 FEL 背景）")
            auto_range_on = p6.checkbox("坐标范围自动", value=True, key="fel_ar")
            n_points = len(fel_cat[xi]["y"])
            p7.metric("参与计算的帧数", "%d" % min(n_points, len(fel_cat[yi]["y"])))

        xa = np.asarray(fel_cat[xi]["y"], dtype=float)
        ya = np.asarray(fel_cat[yi]["y"], dtype=float)
        n = int(min(xa.size, ya.size))
        if xa.size != ya.size:
            st.warning("两条曲线长度不同（%d / %d），按前 %d 帧一一配对。" % (xa.size, ya.size, n))

        xr = yr = None
        if not auto_range_on:
            r1, r2, r3, r4 = st.columns(4)
            xr = (r1.number_input("X 最小", value=float(np.nanmin(xa)), format="%.4f", key="fel_x0"),
                  r2.number_input("X 最大", value=float(np.nanmax(xa)), format="%.4f", key="fel_x1"))
            yr = (r3.number_input("Y 最小", value=float(np.nanmin(ya)), format="%.4f", key="fel_y0"),
                  r4.number_input("Y 最大", value=float(np.nanmax(ya)), format="%.4f", key="fel_y1"))

        try:
            fel = G.compute_fel(xa[:n], ya[:n], temp=temp, bins=int(bins), sigma=sigma,
                                smooth_target=starget, x_range=xr, y_range=yr,
                                cutoff=(cutoff if cutoff > 0 else None))
        except Exception as ex:
            st.error("自由能计算失败：%s" % ex)
            st.stop()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("全局最小值位置", "%.3f, %.3f" % (fel["gmin"]["x"], fel["gmin"]["y"]))
        k2.metric("显示能量上限", "%.2f kJ/mol" % fel["cutoff"])
        k3.metric("kT", "%.3f kJ/mol" % fel["kT"])
        k4.metric("无数据格点占比", "%.1f %%" % (100.0 * float(fel["mask"].mean())))

        feat2d, feat3i, feat3s, feat1d = st.tabs([
            "🖼️ 二维 FEL（论文级）", "🧊 三维交互视图", "📐 三维静态图", "📈 一维自由能剖面 PMF"])

        # ---------- 二维 ----------
        with feat2d:
            with st.expander("🎨 二维 FEL 设置", expanded=True):
                st.markdown("**文字**")
                f1, f2, f3, f4, f5 = st.columns(5)
                fel_title = f1.text_input("FEL 标题", value="Free energy landscape", key="fel_t2d",
                                          help="留空则不显示标题")
                fel_xl = f2.text_input("X 轴标签", value=coord_label(fel_cat[xi]), key="fel_xl")
                fel_yl = f3.text_input("Y 轴标签", value=coord_label(fel_cat[yi]), key="fel_yl")
                cbar_label = f4.text_input("色标标签", value="DG (kJ/mol)", key="fel_cb")
                panel_label = f5.text_input("面板编号", value="", key="fel_pl")

                st.markdown("**色标与背景**")
                f6, f7, f8, f9, f10 = st.columns(5)
                cmap = f6.selectbox("色标", G.CMAPS, index=0, key="fel_cmap")
                mask_style = f7.selectbox("无数据区填充", ["fill", "white"], key="fel_masks",
                                          format_func=lambda s: "最高色（经典红底）" if s == "fill" else "白色")
                interp = f8.selectbox("插值方式", ["bicubic", "bilinear", "nearest"], key="fel_interp")
                aspect = f9.selectbox("坐标比例", ["auto", "equal"], key="fel_aspect",
                                      format_func=lambda s: "自动铺满" if s == "auto" else "等比例（横纵 1:1）")
                cbar_h = f10.checkbox("色标放底部", value=False, key="fel_cbarh",
                                      help="勾选后色标横向放在图下方，适合宽扁的双栏图")

                st.markdown("**等值线与盆地**")
                g1, g2, g3, g4 = st.columns(4)
                show_levels = g1.checkbox("显示等值线", value=True, key="fel_lv")
                level_step = g2.number_input("等值线间隔 (0=按条数)", 0.0, 50.0, 0.0, 0.5,
                                             key="fel_lstep", disabled=not show_levels,
                                             help="例如填 2 表示每 2 kJ/mol 画一条线；0 表示按下面的条数等分")
                n_levels = g3.number_input("等值线条数", 2, 20, 8, key="fel_nlv",
                                           disabled=not show_levels or level_step > 0)
                contour_label_bg = g4.checkbox("等值线数值加白底", value=True, key="fel_clbg",
                                               disabled=not show_levels)
                g5, g6, g7, g8 = st.columns(4)
                mark_basins = g5.checkbox("标注能量盆地", value=True, key="fel_bas")
                n_basins = g6.number_input("盆地数量", 1, 10, 3, key="fel_nb", disabled=not mark_basins)
                b_thr = g7.number_input("盆地能量阈值 (kJ/mol)", 0.1, 200.0,
                                        float(min(10.0, max(1.0, fel["cutoff"]))), 0.5, key="fel_bt",
                                        disabled=not mark_basins)
                min_annotate = g8.checkbox("标注全局最小值坐标", value=True, key="fel_minan",
                                           help="标注会自动并进 B1 盆地标签，不会和盆地标注压字")

                st.markdown("**画面**")
                h1, h2, h3 = st.columns(3)
                marginals = h1.checkbox("边缘一维 PMF 子图", value=True, key="fel_marg")
                cbar_ext = h2.checkbox("色标右端加箭头（表示超出上限）", value=True, key="fel_cext")
                zoom = h3.checkbox("放大到局部区域", value=False, key="fel_zoom",
                                   help="用于放大某个能量盆地，例如只画 RMSD 0.2–0.5 nm")
                xl2 = yl2 = None
                if zoom:
                    z1, z2, z3, z4 = st.columns(4)
                    xl2 = (z1.number_input("X 最小", value=float(fel["x_range"][0]), format="%.4f", key="fel_zx0"),
                           z2.number_input("X 最大", value=float(fel["x_range"][1]), format="%.4f", key="fel_zx1"))
                    yl2 = (z3.number_input("Y 最小", value=float(fel["y_range"][0]), format="%.4f", key="fel_zy0"),
                           z4.number_input("Y 最大", value=float(fel["y_range"][1]), format="%.4f", key="fel_zy1"))
                stl2d = style_controls("fel2_", gcfg, wrap=False, default_hide_top=False)

            cfg2d = dict(title=fel_title, xlabel=fel_xl, ylabel=fel_yl, cmap=cmap,
                         figsize=gcfg["figsize"], dpi=gcfg["disp_dpi"], font=gcfg["font"],
                         font_size=gcfg["font_size"], marginals=marginals,
                         mask_style=mask_style, interpolation=interp, aspect=aspect,
                         levels_show=show_levels, n_levels=int(n_levels),
                         level_step=float(level_step), contour_label_bg=contour_label_bg,
                         mark_basins=mark_basins, n_basins=int(n_basins),
                         basin_threshold=float(b_thr), cbar_label=cbar_label,
                         cbar_horizontal=cbar_h, cbar_extend=("max" if cbar_ext else "neither"),
                         min_annotate=min_annotate,
                         xlim=xl2, ylim=yl2,
                         panel_label=(panel_label.strip() or None),
                         transparent=gcfg["transparent"])
            cfg2d = merge_style(cfg2d, stl2d, gcfg)
            fig2d = G.make_fel_figure(fel, cfg2d)
            st.pyplot(fig2d)

            basins = G.find_basins(fel["G"], fel["xc"], fel["yc"], int(n_basins),
                                   max(3, int(bins // 12)), float(b_thr))
            if basins:
                df_b = pd.DataFrame([dict(盆地="B%d" % (i + 1), x=round(b["x"], 4),
                                          y=round(b["y"], 4), dG=round(b["g"], 3))
                                     for i, b in enumerate(basins)])
                st.markdown("**能量盆地（亚稳态）列表**")
                st.dataframe(df_b, use_container_width=True)

            mat = pd.DataFrame(fel["G_plot"], index=np.round(fel["xc"], 5),
                               columns=np.round(fel["yc"], 5))
            extra = [dict(label="🧮 FEL 矩阵 CSV", mime="text/csv",
                          data=mat.to_csv().encode("utf-8-sig"), file_name="fel_matrix.csv")]
            if basins:
                extra.append(dict(label="🏔️ 盆地 CSV", mime="text/csv", file_name="fel_basins.csv",
                                  data=df_b.to_csv(index=False).encode("utf-8-sig")))
            save_figure(fig2d, gcfg, fel_title or "FEL", "fel2d", "fel2d", extra_buttons=extra)
            plt.close(fig2d)

        # ---------- 三维交互 ----------
        with feat3i:
            st.caption("鼠标左键旋转、滚轮缩放、右键平移。可导出交互式 HTML 直接放进补充材料。")
            h1, h2, h3 = st.columns(3)
            cmap3 = h1.selectbox("三维色标", G.CMAPS, index=0, key="fel_cmap3")
            t3 = h2.text_input("三维图标题", value="", key="fel_t3")
            mode3 = h3.selectbox("曲面画法", ["full", "plateau", "clip", "data"], key="fel_mode3",
                                 format_func=lambda s: {"full": "① 完整能貌面（推荐）",
                                                        "plateau": "② 完整面 + 高能区压平",
                                                        "clip": "③ 漏斗（只画盆地）",
                                                        "data": "④ 只画采样格点"}[s],
                                 help="① 完整能貌面：整个坐标网格全部铺满，没有镂空；"
                                      "未采样的格点用高能值补齐，盆地四周自然抬起成围墙，"
                                      "这是文献里最常见的立体自由能地形图。\n"
                                      "② 同样是完整网格，但把高于能量上限的部分统一压平。\n"
                                      "③/④ 会挖空一部分区域，只适合查看盆地。")

            h4, h5, h6, h7 = st.columns(4)
            fill3 = h4.selectbox("无数据区补齐方式", ["max", "nearest", "ceiling"], key="fel_fill3",
                                 format_func=lambda s: {"max": "补齐到最高值（围墙）",
                                                        "nearest": "最近邻外推（最自然）",
                                                        "ceiling": "补齐到色标上限"}[s],
                                 disabled=(mode3 != "full"),
                                 help="只对①完整能貌面有效：决定没有采样的区域怎么补")
            ceil3 = h5.number_input("色标上限 (kJ/mol, 0=自动)", 0.0, 500.0, 0.0, 5.0, key="fel_ceil3",
                                    help="只影响配色：高于该值的区域都显示为色标最高色，"
                                         "从而把颜色对比留给盆地内部（纵轴高度不受影响）")
            zmax3 = h6.number_input("z 轴高度上限 (0=自动)", 0.0, 1000.0, 0.0, 10.0, key="fel_zmax3",
                                    help="想压缩纵向高度时填写；程序会自动把数据夹紧到该高度，"
                                         "所以曲面不会跑出坐标盒（旧版飞出去就是这个原因）")
            fsmooth3 = h7.number_input("补面平滑 sigma", 0.0, 5.0, 0.0, 0.25, key="fel_fs3",
                                       disabled=(mode3 != "full"), format="%.2f",
                                       help="对补完的曲面做一次轻平滑，让围墙与盆地过渡更自然，0.5–1.5 比较合适")

            fig3i = G.make_fel_3d_plotly(fel, dict(cmap=cmap3, title=t3, surface_mode=mode3,
                                                   fill=fill3, ceiling=(ceil3 or None),
                                                   zmax=(zmax3 or None), fill_smooth=fsmooth3,
                                                   xlabel=fel_xl, ylabel=fel_yl,
                                                   font=gcfg["font"], font_size=gcfg["font_size"]))
            st.plotly_chart(fig3i, use_container_width=True)
            html = fig3i.to_html(include_plotlyjs="cdn")
            st.download_button("🌐 导出交互式 HTML", data=html.encode("utf-8"),
                               file_name=G.safe_filename(t3 or "FEL_3D", "interactive", "html",
                                                         stamp=gcfg["timestamp"]),
                               mime="text/html", key="fel_html")

        # ---------- 三维静态 ----------
        with feat3s:
            st.caption("曲面画法、补齐方式、色标上限、z 轴高度上限与「三维交互视图」中的设置一致"
                       "（当前：%s / 补齐=%s / 色标上限=%s / z 上限=%s）"
                       % (mode3, fill3, ("自动" if not ceil3 else "%.1f" % ceil3),
                          ("自动" if not zmax3 else "%.1f" % zmax3)))
            s1, s2, s3, s4 = st.columns(4)
            elev = s1.slider("俯仰角 elev", 0, 90, 28, key="fel_elev")
            azim = s2.slider("方位角 azim", -180, 180, -58, key="fel_azim")
            proj = s3.checkbox("底面投影等值线", value=True, key="fel_proj")
            stride = s4.number_input("网格抽稀 stride", 1, 10, 1, key="fel_stride")
            v1, v2 = st.columns(2)
            shade3 = v1.checkbox("曲面光照阴影", value=False, key="fel_shade3",
                                 help="不推荐：阴影会改变颜色，而颜色应当严格对应能量值")
            fig3s = G.make_fel_3d_matplotlib(fel, dict(cmap=cmap3, title=t3, xlabel=fel_xl,
                                                       ylabel=fel_yl, elev=elev, azim=azim,
                                                       surface_mode=mode3, shade=shade3,
                                                       fill=fill3, ceiling=(ceil3 or None),
                                                       zmax=(zmax3 or None), fill_smooth=fsmooth3,
                                                       project_contour=proj, stride=int(stride),
                                                       figsize=(gcfg["figsize"][0] * 1.15,
                                                                gcfg["figsize"][1] * 1.25),
                                                       font=gcfg["font"], font_size=gcfg["font_size"]))
            st.pyplot(fig3s)
            save_figure(fig3s, gcfg, (t3 or "FEL"), "fel3d", "fel3d")
            plt.close(fig3s)

        # ---------- 一维 PMF ----------
        with feat1d:
            st.caption("边缘自由能剖面（对另一坐标积分得到），常用于定量比较两个反应坐标上的能量起伏。")
            m1, m2, m3 = st.columns(3)
            which = m1.radio("显示", ["X 坐标", "Y 坐标", "两者"], horizontal=True, key="fel_pmf_w")
            pmf_title = m2.text_input("PMF 标题", value="", key="fel_pmf_t")
            pmf_panel = m3.text_input("面板编号", value="", key="fel_pmf_pl")
            pmf_cfg = dict(figsize=gcfg["figsize"], dpi=gcfg["disp_dpi"], font=gcfg["font"],
                           font_size=gcfg["font_size"], title=pmf_title, bg="#FFFFFF",
                           title_size=gcfg["font_size"] + 3, label_size=gcfg["font_size"] + 1,
                           tick_size=gcfg["font_size"] - 1, legend=dict(show=False),
                           grid=dict(show=True, style=":", alpha=0.3, lw=0.8),
                           spines=dict(hide_top=True, hide_right=True, lw=1.5,
                                       tick_dir="in", minor=True, tick_len=5.0),
                           xlim=None, ylim=None, logx=False, logy=False)
            cols = st.columns(2 if which == "两者" else 1)
            made = []
            if which in ("X 坐标", "两者"):
                with cols[0]:
                    f = fig_pmf_1d(fel_xl, fel["pmf_x"][0], fel["pmf_x"][1], pmf_cfg,
                                   pmf_panel or None)
                    st.pyplot(f)
                    made.append((f, "pmf_x", fel_xl, fel["pmf_x"]))
            if which in ("Y 坐标", "两者"):
                with cols[-1]:
                    f = fig_pmf_1d(fel_yl, fel["pmf_y"][0], fel["pmf_y"][1], pmf_cfg,
                                   pmf_panel or None)
                    st.pyplot(f)
                    made.append((f, "pmf_y", fel_yl, fel["pmf_y"]))
            for f, suffix, coord, (cc, gg) in made:
                save_figure(f, gcfg, pmf_title or ("PMF_" + coord), suffix, "pmf_" + suffix,
                            extra_buttons=[dict(label="📈 PMF CSV", mime="text/csv",
                                                file_name="%s.csv" % suffix,
                                                data=pd.DataFrame({coord: cc,
                                                                   "dG_kJ_per_mol": gg})
                                                .to_csv(index=False).encode("utf-8-sig"))])
                plt.close(f)


# =====================================================================
# 标签页 3: 分布与统计 (小提琴 / 箱线 / 直方图 / KDE + 显著性)
# =====================================================================

with tab_dist:
    st.markdown("#### 📈 分布与统计分析")
    st.caption("把轨迹的取值分布画出来，并可自动做两组差异检验（样本近似正态用 Welch t 检验，"
               "否则用 Mann-Whitney U 非参数检验）并在图上标注显著性星号。")

    dist_opts = dict((e["key"], e) for e in catalog)
    dist_keys = list(dist_opts.keys())
    default_sel = dist_keys[:min(3, len(dist_keys))]
    sel = st.multiselect("选择要比较的曲线（建议不同体系各选一条）", dist_keys, default=default_sel,
                         format_func=lambda kk: "%s ｜ %s ｜ %s" % (dist_opts[kk]["name"],
                                                                    dist_opts[kk]["col"],
                                                                    dist_opts[kk]["label"]),
                         key="dist_sel")

    if not sel:
        st.info("请选择至少一条曲线。")
    else:
        d_entries = unique_series_labels([dist_opts[kk] for kk in sel])
        with st.expander("🎨 分布图设置", expanded=True):
            e1, e2, e3 = st.columns(3)
            kind = e1.selectbox("图形类型", list(DIST_KINDS.keys()),
                                format_func=lambda kk: DIST_KINDS[kk], key="dist_kind")
            d_title = e2.text_input("标题", value="", key="dist_title")
            d_ylabel = e3.text_input("Y 轴标签", value=G.TYPE_META.get(d_entries[0]["ftype"], G.TYPE_META["user"])["y"],
                                     key="dist_yl")
            e4, e5, e6, e7 = st.columns(4)
            show_mean = e4.checkbox("显示均值 ± 误差", value=True, key="dist_mean")
            err_kind = e5.radio("误差类型", ["sd", "sem"], format_func=lambda s: "SD" if s == "sd" else "SEM",
                                horizontal=True, key="dist_err")
            show_median = e6.checkbox("显示中位数线", value=True, key="dist_med")
            show_points = e7.checkbox("叠加散点", value=(kind == "box+strip"), key="dist_pts")
            e8, e9, e10 = st.columns(3)
            sig_enable = e8.checkbox("显著性检验标注", value=False, key="dist_sig")
            sig_mode = e9.radio("比较方式", ["first_vs_all", "all_pairs"],
                                format_func=lambda s: "其余各组 vs 第一组" if s == "first_vs_all" else "两两全比较",
                                key="dist_sigm", disabled=not sig_enable)
            sig_method = e10.selectbox("检验方法", ["auto", "welch", "student", "mannwhitney"],
                                       format_func=lambda s: {"auto": "自动选择", "welch": "Welch t 检验",
                                                              "student": "Student t 检验",
                                                              "mannwhitney": "Mann-Whitney U"}[s],
                                       key="dist_sigt", disabled=not sig_enable)
            stl_d = style_controls("dist_", gcfg, wrap=False)

        d_cfg = dict(kind=kind, title=d_title, ylabel=d_ylabel,
                     figsize=(max(gcfg["figsize"][0], 0.9 * len(d_entries) + 2.0), gcfg["figsize"][1]),
                     dpi=gcfg["disp_dpi"], font=gcfg["font"], font_size=gcfg["font_size"],
                     colors=gcfg["colors"], show_mean=show_mean, show_median=show_median,
                     show_points=show_points, error_kind=err_kind, rotate_xtick=(20 if len(d_entries) > 3 else 0),
                     sig=dict(enable=sig_enable, method=sig_method, mode=sig_mode),
                     transparent=gcfg["transparent"])
        d_cfg = merge_style(d_cfg, stl_d, gcfg)
        d_series = [dict(label=e["label"], y=np.asarray(e["y"], dtype=float), color=col)
                    for e, col in zip(d_entries, (gcfg["colors"] or G.DEFAULT_COLORS) * 5)]
        fig_d = G.make_distribution_figure(d_series, d_cfg)
        st.pyplot(fig_d)

        if sig_enable and len(d_series) >= 2:
            pairs = ([(0, j) for j in range(1, len(d_series))] if sig_mode == "first_vs_all"
                     else [(i, j) for i in range(len(d_series)) for j in range(i + 1, len(d_series))])
            rows = []
            for i, j in pairs:
                p, stars, mname = G.significance_test(d_series[i]["y"], d_series[j]["y"], sig_method)
                rows.append(dict(比较="%s vs %s" % (d_series[i]["label"], d_series[j]["label"]),
                                 检验方法=mname, p值=("%.3g" % p) if np.isfinite(p) else "n.s.",
                                 显著性=stars, p值写法=G.format_pvalue(p)))
            st.markdown("**显著性检验结果**")
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            st.caption("显著性标记：*** p<0.001，** p<0.01，* p<0.05，n.s. 不显著。"
                       "提示：轨迹帧之间不独立，p 值仅作参考，严谨做法是先用块平均/自相关估计有效样本量。")

        df_d = G.build_stats_table([(e["label"], e["y"], e["ftype"]) for e in d_entries])
        with st.expander("📋 描述统计表", expanded=False):
            st.dataframe(df_d, use_container_width=True)

        save_figure(fig_d, gcfg, d_title or "distribution", "dist", "dist",
                    extra_buttons=[dict(label="📊 统计表 CSV", mime="text/csv",
                                        file_name="distribution_stats.csv",
                                        data=df_d.to_csv(index=False).encode("utf-8-sig"))])
        plt.close(fig_d)


# =====================================================================
# 标签页 4: 多面板组合图 (A/B/C)
# =====================================================================

with tab_panel:
    st.markdown("#### 🧩 多面板组合图（Figure 1 风格）")
    st.caption("把不同分析拼到一张图里并自动加 A/B/C 面板编号，是论文里最常用的排版方式。")

    p_types = st.multiselect("参与组合的分析类型", type_order,
                             default=type_order[:min(4, len(type_order))],
                             format_func=lambda t: G.TYPE_META.get(t, G.TYPE_META["user"])["cn"],
                             key="pn_types")

    if not p_types:
        st.info("请选择至少一类分析。")
    else:
        q1, q2, q3, q4 = st.columns(4)
        p_ncols = q1.number_input("每行面板数", 1, 4, 2, key="pn_ncols")
        p_labels = q2.checkbox("显示 A/B/C 编号", value=True, key="pn_lab")
        p_start = q3.text_input("编号起始字母", value="A", key="pn_start")
        p_legend = q4.checkbox("每个面板显示图例", value=True, key="pn_leg")
        q5, q6, q7, q8 = st.columns(4)
        p_smooth = q5.checkbox("启用平滑", value=False, key="pn_sm")
        p_sigma = q6.slider("平滑 sigma", 0.5, 10.0, 2.0, 0.5, key="pn_sig", disabled=not p_smooth)
        p_mean = q7.checkbox("显示均值线", value=False, key="pn_mean")
        p_band = q8.selectbox("误差带", list(MEAN_BANDS.keys()),
                              format_func=lambda bb: MEAN_BANDS[bb], key="pn_band", disabled=not p_mean)

        panel_list = []
        for i, t in enumerate(p_types):
            t_entries = unique_series_labels(groups[t])
            pick = st.selectbox("%s 使用哪条曲线" % G.TYPE_META.get(t, G.TYPE_META["user"])["cn"],
                                range(len(t_entries)),
                                format_func=lambda j, te=t_entries: "%s ｜ %s" % (te[j]["name"], te[j]["col"]),
                                key="pn_pick_%s" % t)
            chosen = t_entries[pick]
            d_xl, d_yl = G.suggest_axis_labels(chosen["meta"], t, gcfg["ps2ns"])
            letter = ""
            if p_labels:
                letter = chr((ord((p_start or "A").strip()[0].upper()) - 65 + i) % 26 + 65)
            panel_list.append(dict(
                label=letter, title=G.TYPE_META.get(t, G.TYPE_META["user"])["cn"],
                xlabel=d_xl, ylabel=d_yl,
                series=[dict(label=chosen["label"], x=np.asarray(chosen["x"], dtype=float),
                             y=np.asarray(chosen["y"], dtype=float),
                             color=(gcfg["colors"] or G.DEFAULT_COLORS)[i % len(gcfg["colors"] or G.DEFAULT_COLORS)])],
                cfg=dict(smooth=dict(enable=p_smooth, sigma=p_sigma),
                         mean=dict(show=p_mean, band=p_band),
                         legend=dict(show=p_legend, loc="best", ncol=1, frame=False))))

        rows = int(np.ceil(len(panel_list) / float(p_ncols)))
        p_cfg = dict(ncols=int(p_ncols), nrows=rows, panel_labels=p_labels,
                     figsize=(gcfg["figsize"][0] * (p_ncols / 2.0) * 1.05,
                              max(2.6, (gcfg["figsize"][1] + 0.6) * rows)),
                     dpi=gcfg["disp_dpi"], font=gcfg["font"], font_size=gcfg["font_size"] - 1.0,
                     colors=gcfg["colors"], line_width=gcfg["line_width"],
                     hspace=0.55, wspace=0.38, transparent=gcfg["transparent"])
        fig_p = G.make_panel_figure(panel_list, p_cfg)
        st.pyplot(fig_p)

        meta_rows = []
        for pl in panel_list:
            mm = pl["series"][0]
            stt = G.series_stats(mm["y"])
            meta_rows.append(dict(面板=pl["label"] or "-", 分析=pl["title"], 曲线=mm["label"],
                                  帧数=stt["n"], 均值=round(stt["mean"], 4),
                                  标准差=round(stt["std"], 4)))
        with st.expander("📋 各面板数据概览", expanded=False):
            st.dataframe(pd.DataFrame(meta_rows), use_container_width=True)
        save_figure(fig_p, gcfg, "Multi-panel figure", "panels", "pn",
                    extra_buttons=[dict(label="📊 面板数据 CSV", mime="text/csv",
                                        file_name="panel_summary.csv",
                                        data=pd.DataFrame(meta_rows).to_csv(index=False).encode("utf-8-sig"))])
        plt.close(fig_p)


st.divider()
st.caption("GROMACS 绘图大师 v4.1 ｜ 平滑、分析窗口、均值线等处理方式请在论文方法部分注明；"
           "建议投稿时使用 PDF/SVG 矢量图或 600 dpi TIFF。")




