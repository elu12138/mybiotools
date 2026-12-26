# -*- coding: utf-8 -*-
"""
13 MM-PBSA 作图工具
====================
把 gmx_MMPBSA / Amber MMPBSA.py 的计算结果直接变成论文级插图。

功能
----
1) 结合自由能组分图   : ΔVDWAALS / ΔEEL / ΔEPB(GB) / ΔESURF / ΔTOTAL 条形图, 含 SD/SEM 误差棒
                       多体系(WT / 突变体)并排对比
2) 残基能量分解        : 逐残基贡献条形图(可堆叠各能量项)、hot-spot 标注、残基 x 能量项热图
3) 能量收敛与分布      : 原始曲线 + 累积平均 + 均值±SD 带 + 分块平均误差棒; 分布直方图/KDE
4) 相关性与对比        : 能量项相关矩阵热图、双项散点(含 Pearson r)、多体系显著性比较
5) 数据表与导出        : 汇总表 CSV/Excel, 所有图形支持 PNG/PDF/SVG/EPS/TIFF(600 dpi)

支持的输入
----------
FINAL_RESULTS_MMPBSA.dat / .csv 与 FINAL_DECOMP_MMPBSA.dat / .csv (gmx_MMPBSA、MMPBSA.py 通用),
也接受任何含 Frame 与能量列的 CSV/TSV。文件名随意, 程序按内容识别类型。
"""

import os
import re
import sys
from collections import OrderedDict
from contextlib import nullcontext

import numpy as np
import pandas as pd

import streamlit as st
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import utils.mmpbsa_lib as M
    import utils.gromacs_plot_lib as G
except Exception as _e:                                   # pragma: no cover
    st.set_page_config(page_title="MM-PBSA 作图", page_icon="🧮", layout="wide")
    st.error("核心库导入失败: %s" % _e)
    st.caption("请确认 utils/mmpbsa_lib.py 与 utils/gromacs_plot_lib.py 都在项目目录下。")
    st.stop()

st.set_page_config(page_title="MM-PBSA 作图工具", page_icon="🧮", layout="wide")

UNITS = ["kcal/mol", "kJ/mol"]


# =====================================================================
# 工具函数
# =====================================================================

@st.cache_data(show_spinner=False)
def cached_parse(name, data, kind):
    """解析(带缓存)。data 为 bytes。"""
    text = data.decode("utf-8", errors="ignore")
    if kind == "results":
        return M.parse_results_dat(text)
    if kind == "decomp":
        return M.parse_decomp_dat(text)
    if kind == "decomp_csv":
        return M.parse_decomp_csv(data)
    return M.parse_results_csv(data)


def clean_system_name(filename):
    """FILE_FINAL_RESULTS_MMPBSA.dat -> FILE；用于体系命名。"""
    s = os.path.basename(str(filename))
    s = re.sub(r"\.(dat|csv|tsv|txt|out|log|xlsx?|xvg)$", "", s, flags=re.I)
    s = re.sub(r"(final_)?(results|decomp)[_\-]?", "", s, flags=re.I)
    s = re.sub(r"(mm[-\s]?pbsa|mm[-\s]?gbsa|mmpbsa|final)", "", s, flags=re.I)
    s = re.sub(r"[_\-.]+", " ", s).strip(" _-")
    s = re.sub(r"\s+", " ", s)
    return s


def style_controls(k, wrap=True, default_hide_top=True):
    """网格 / 边框 / 刻度 / 图例 等共用风格控件。"""
    with (st.expander("🎛️ 绘图风格 (网格 / 边框 / 刻度 / 图例)", expanded=False)
          if wrap else nullcontext()):
        if not wrap:
            st.markdown("**🎛️ 绘图风格**")
        c1, c2, c3 = st.columns(3)
        with c1:
            show_grid = st.checkbox("显示网格", value=True, key=k + "grid")
            grid_style = st.selectbox("网格线型", [":", "--", "-", "-."], key=k + "gstyle")
            grid_alpha = st.slider("网格透明度", 0.05, 1.0, 0.30, 0.05, key=k + "galpha")
        with c2:
            hide_top = st.checkbox("隐藏上/右边框", value=default_hide_top, key=k + "htop")
            spine_lw = st.slider("边框粗细", 0.5, 3.0, 1.5, 0.1, key=k + "slw")
            tick_dir = st.selectbox("刻度朝向", ["in", "out"], index=0, key=k + "tdir")
        with c3:
            show_legend = st.checkbox("显示图例", value=True, key=k + "leg")
            legend_loc = st.selectbox("图例位置", ["best", "upper right", "upper left",
                                                   "lower right", "lower left"],
                                      key=k + "lloc")
            legend_ncol = st.number_input("图例列数", 1, 4, 1, key=k + "lncol")
    return dict(show_grid=show_grid, grid_style=grid_style, grid_alpha=grid_alpha,
                hide_top=hide_top, spine_lw=spine_lw, tick_dir=tick_dir,
                show_legend=show_legend, legend_loc=legend_loc,
                legend_ncol=int(legend_ncol))


def merge_style(cfg, stl, gcfg):
    """把风格控件结果并入绘图 cfg。"""
    cfg["grid"] = dict(show=stl["show_grid"], style=stl["grid_style"], alpha=stl["grid_alpha"])
    cfg["spines"] = dict(hide_top=stl["hide_top"], hide_right=stl["hide_top"],
                         lw=stl["spine_lw"], tick_dir=stl["tick_dir"], minor=False,
                         tick_len=5.0)
    cfg["legend"] = _legend_cfg(cfg, stl)
    cfg["transparent"] = gcfg["transparent"]
    return cfg


def _legend_cfg(cfg, stl):
    base = dict(cfg.get("legend") or {})
    base.update(dict(show=stl["show_legend"], loc=stl["legend_loc"], ncol=stl["legend_ncol"]))
    return base


def save_figure(fig, gcfg, base_title, suffix, key_prefix, extra_buttons=()):
    """按侧边栏选择的格式渲染导出按钮。"""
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
        except Exception as e:                            # noqa: BLE001
            with cols[idx % len(cols)]:
                st.error("%s 导出失败: %s" % (fmt.upper(), e))
            idx += 1
            continue
        fname = G.safe_filename(base_title, suffix, fmt, stamp=gcfg["timestamp"])
        with cols[idx % len(cols)]:
            st.download_button(label="💾 " + label.split(" (")[0], data=data, file_name=fname,
                               mime=mime, key="%s_%s_%s" % (key_prefix, fmt, suffix))
        idx += 1
    for btn in extra_buttons:
        with cols[idx % len(cols)]:
            st.download_button(label=btn["label"], data=btn["data"],
                               file_name=btn["file_name"], mime=btn["mime"],
                               key="%s_%s" % (key_prefix, btn["label"]))
        idx += 1


def csv_button(df, label, file_name, key):
    """统一风格的 CSV 下载按钮。"""
    if df is None or (hasattr(df, "empty") and df.empty):
        return
    st.download_button(label, data=df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                       file_name=file_name, mime="text/csv", key=key)


# =====================================================================
# 侧边栏
# =====================================================================

with st.sidebar:
    st.header("🧮 能量单位")
    src_unit = st.selectbox("文件里的单位", UNITS, index=0,
                            help="gmx_MMPBSA 默认输出 kJ/mol；Amber MMPBSA.py 默认 kcal/mol")
    dst_unit = st.selectbox("作图显示单位", UNITS, index=0)
    factor = M.UNIT_FACTORS[dst_unit] / M.UNIT_FACTORS[src_unit]

    st.divider()
    st.header("📐 画布与字体")
    preset = st.selectbox("图幅预设", list(G.JOURNAL_SIZES.keys()), index=2)
    if G.JOURNAL_SIZES[preset] is None:
        c1, c2 = st.columns(2)
        w_cm = c1.number_input("宽 (cm)", 4.0, 40.0, 12.0, 0.5)
        h_cm = c2.number_input("高 (cm)", 4.0, 40.0, 8.0, 0.5)
    else:
        w_cm, h_cm = G.JOURNAL_SIZES[preset]
        st.caption("图幅: %.1f × %.1f cm" % (w_cm, h_cm))
    font = st.selectbox("字体", G.FONT_CHOICES, index=0)
    font_size = st.number_input("基础字号", 6.0, 30.0, 12.0, 0.5)
    disp_dpi = st.selectbox("显示清晰度 (DPI)", [100, 150, 200, 300], index=1)

    st.divider()
    st.header("🎨 配色")
    palette_name = st.selectbox("配色方案", list(G.PALETTES.keys()), index=0)
    palette = G.PALETTES[palette_name]

    st.divider()
    st.header("📤 导出")
    formats = st.multiselect("导出格式", list(G.EXPORT_FORMATS.keys()), default=["png", "pdf"],
                             format_func=lambda kk: G.EXPORT_FORMATS[kk][0])
    export_dpi = st.selectbox("位图导出 DPI", [300, 600, 150, 1200], index=0)
    transparent = st.checkbox("导出背景透明", value=False)
    timestamp = st.checkbox("文件名加时间戳", value=False)

    with st.expander("ℹ️ 支持的输入文件"):
        st.caption("• FINAL_RESULTS_MMPBSA.dat（能量汇总，必需其一）\n"
                   "• FINAL_RESULTS_MMPBSA.csv（逐帧能量，用于收敛/分布/相关）\n"
                   "• FINAL_DECOMP_MMPBSA.dat / .csv（逐残基分解）\n"
                   "• 任何含 Frame 与能量列的 CSV/TSV\n"
                   "文件名随意，程序按内容自动识别类型。")

gcfg = dict(figsize=(w_cm / 2.54, h_cm / 2.54), font=font, font_size=font_size,
            disp_dpi=int(disp_dpi), colors=palette, transparent=transparent,
            export_dpi=int(export_dpi), formats=formats, timestamp=timestamp,
            unit=dst_unit)


# =====================================================================
# 主界面: 上传 + 解析
# =====================================================================

st.title("🧮 MM-PBSA 作图工具")
st.markdown("把 **gmx_MMPBSA / MMPBSA.py** 的结果文件直接变成论文插图：结合自由能组分、残基能量分解、"
            "收敛曲线、相关性分析，全部支持 **PNG / PDF / SVG / EPS / TIFF(600 dpi)** 导出。")

uploaded = st.file_uploader("拖拽 MM-PBSA 结果文件到此处（可多选，支持多体系对比）",
                            type=["dat", "csv", "tsv", "txt", "out"],
                            accept_multiple_files=True)
if not uploaded:
    st.info("👋 请上传 FINAL_RESULTS_MMPBSA.dat（或 .csv）开始。\n\n"
            "要做残基分解请再上传 FINAL_DECOMP_MMPBSA.dat；\n"
            "要做收敛曲线/分布/相关性请再上传 FINAL_RESULTS_MMPBSA.csv。")
    st.stop()

entries = OrderedDict()
warnings = []
for idx, f in enumerate(uploaded):
    try:
        data = f.getvalue()
        kind = M.sniff_file_type(f.name, data.decode("utf-8", errors="ignore")[:6000])
        name = clean_system_name(f.name) or ("System %d" % (idx + 1))
        ent = entries.setdefault(name, dict(name=name, results=None, decomp=None,
                                            frame=None, files=[]))
        ent["files"].append(f.name)
        parsed = cached_parse(f.name, data, kind)
        if parsed is None:
            warnings.append("无法解析：%s" % f.name)
            continue
        if kind == "results":
            ent["results"] = M.scale_results(parsed, factor)
        elif kind == "decomp":
            ent["decomp"] = M.scale_decomp(parsed, factor)
        elif kind == "decomp_csv":
            ent["frame_res"] = parsed
        else:
            ent["frame"] = M.scale_frame(parsed, factor)
    except Exception as e:                                # noqa: BLE001
        warnings.append("%s 解析出错：%s" % (f.name, e))

have_results = [e for e in entries.values() if e.get("results")]
have_decomp = [e for e in entries.values() if e.get("decomp")]
have_frame = [e for e in entries.values() if e.get("frame") is not None]

if warnings:
    for w in warnings:
        st.warning(w)
if not entries:
    st.error("没有解析到任何可用数据。")
    st.stop()

st.success("已载入 %d 个文件 → %d 个体系：%s | 能量汇总 %d 份、残基分解 %d 份、逐帧数据 %d 份" % (
    len(uploaded), len(entries), "、".join(entries.keys()),
    len(have_results), len(have_decomp), len(have_frame)))

with st.expander("🔍 解析预览（确认程序读到的内容是否正确）", expanded=False):
    for nm, ent in entries.items():
        st.markdown("**%s** ｜ 文件: %s" % (nm, "、".join(ent["files"])))
        res = ent.get("results")
        if res:
            st.caption("方法: %s ｜ 实体: %s" % (res.get("method") or "-",
                                                "、".join(res["entities"].keys())))
            if not res["tidy"].empty:
                st.dataframe(res["tidy"].round(2), use_container_width=True)
        dec = ent.get("decomp")
        if dec is not None and not dec["tidy"].empty:
            st.caption("逐残基分解: %d 个残基" % len(dec["tidy"]))
            st.dataframe(dec["tidy"].head(5).round(2), use_container_width=True)
        fr = ent.get("frame")
        if fr is not None:
            st.caption("逐帧数据: %d 帧, 列: %s" % (len(fr), ", ".join(map(str, fr.columns[:8]))))

tab_bar, tab_res, tab_conv, tab_corr, tab_table = st.tabs([
    "🧮 结合自由能组分", "🧬 残基能量分解", "📉 收敛与分布", "🔗 相关性与对比", "📋 数据表与导出"])


# =====================================================================
# 标签页 1: 结合自由能组分
# =====================================================================

def values_errors(res, entity="Differences"):
    """从解析结果里取 (数值, SD, SEM) 三个字典。"""
    tbl = M.entity_table(res, entity)
    if tbl is None or tbl.empty:
        return {}, {}, {}
    vals = tbl["Average"].to_dict() if "Average" in tbl.columns else {}
    sd = tbl["Std. Dev."].to_dict() if "Std. Dev." in tbl.columns else {}
    sem = tbl["Std. Err. of Mean"].to_dict() if "Std. Err. of Mean" in tbl.columns else {}
    return vals, sd, sem


def default_terms(tidy, preferred=None):
    """默认勾选的能量项。"""
    if tidy is None or tidy.empty:
        return []
    have = [t for t in (preferred or M.DELTA_PREFERRED) if t in tidy.index]
    return have or list(tidy.index)


with tab_bar:
    st.markdown("#### 🧮 结合自由能组分图")
    st.caption("这是 MM-PBSA 论文里最核心的一张图：把结合自由能拆成范德华、静电、极性/非极性溶剂化"
               "各组分，总和即 ΔG_bind。误差棒来自逐帧统计（SD 或 SEM）。")

    if not have_results:
        st.info("需要上传 FINAL_RESULTS_MMPBSA.dat（或含能量汇总的 CSV）。")
    else:
        names_r = [e["name"] for e in have_results]
        b1, b2 = st.columns([1, 2])
        pick = b1.selectbox("体系", names_r, key="bar_sys")
        ent = next(e for e in have_results if e["name"] == pick)
        res = ent["results"]
        tidy = res["tidy"]
        avail = default_terms(tidy)
        sel_terms = b2.multiselect("参与绘图的能量项", avail, default=avail, key="bar_terms",
                                   format_func=lambda t: "%s (%s)" % (
                                       M.TERM_META.get(t, ("", ""))[0] or t, t),
                                   help="通常保留 ΔVDWAALS、ΔEEL、ΔEPB/ΔEGB、ΔESURF 与 ΔTOTAL")

        with st.expander("🎨 图形设置", expanded=True):
            o1, o2, o3 = st.columns(3)
            error_kind = o1.radio("误差棒", ["sd", "sem", "none"],
                                  format_func=lambda s: {"sd": "标准差 SD", "sem": "标准误 SEM",
                                                         "none": "不显示"}[s],
                                  horizontal=True, key="bar_err")
            color_mode = o2.radio("配色方式", ["sign", "term", "fixed"],
                                  format_func=lambda s: {"sign": "按正负着色", "term": "按能量项",
                                                         "fixed": "单色"}[s],
                                  horizontal=True, key="bar_cm")
            label_lang = o3.radio("轴标签形式", ["sym", "cn", "both", "en"],
                                  format_func=lambda s: {"sym": "论文符号（推荐）",
                                                         "cn": "中文名", "both": "中文+英文",
                                                         "en": "英文原名"}[s],
                                  horizontal=True, key="bar_lang",
                                  help="符号形式（ΔE_vdw、ΔE_ele、ΔG_GB…）最紧凑，是文献通用写法；"
                                       "中文名较长，程序会自动旋转/折行/抽稀避免挤在一起")
            o4, o5, o6 = st.columns(3)
            show_values = o4.checkbox("柱顶标注数值", value=True, key="bar_val")
            auto_layout = o5.checkbox("自动排版轴标签", value=True, key="bar_auto",
                                      help="按实际渲染宽度自动决定旋转角度、是否折行、是否抽稀")
            rotate_xtick = o6.slider("手动旋转角度", 0, 90, 0, 15, key="bar_rot",
                                     disabled=auto_layout)
            o7, o8, o9 = st.columns(3)
            bar_title = o7.text_input("标题", value="MM-PBSA binding free energy", key="bar_title")
            bar_ylabel = o8.text_input("Y 轴标签", value=M.format_energy_label(dst_unit), key="bar_yl")
            show_caption = o9.checkbox("图注列出符号含义", value=False, key="bar_cap",
                                       help="在图的底部自动生成 ΔE_vdw = 范德华作用 之类的说明")
            o10, o11 = st.columns(2)
            pos_c = o10.color_picker("正值颜色（不利）", "#E64B35", key="bar_pos")
            neg_c = o11.color_picker("负值颜色（有利）", "#4DBBD5", key="bar_neg")
            stl = style_controls("bar_", wrap=False)

        vals_all, sd_all, sem_all = values_errors(res)
        if not sel_terms:
            st.info("请至少选择一个能量项。")
        else:
            vals = dict((t, vals_all.get(t, 0.0)) for t in sel_terms)
            errs = dict((t, (sd_all if error_kind == "sd" else sem_all).get(t, 0.0))
                        for t in sel_terms)
            cfg = dict(title=bar_title, ylabel=bar_ylabel, figsize=gcfg["figsize"],
                       dpi=gcfg["disp_dpi"], font=gcfg["font"], font_size=gcfg["font_size"],
                       error=error_kind, show_values=show_values,
                       rotate_xtick=(None if auto_layout else rotate_xtick),
                       auto_layout=auto_layout, caption=show_caption,
                       color_mode=color_mode, pos_color=pos_c, neg_color=neg_c,
                       label_lang=label_lang, hatch_totals=True,
                       legend=dict(show=False, loc="best", ncol=1, frame=False, alpha=1.0))
            cfg = merge_style(cfg, stl, gcfg)
            fig = M.make_energy_bar_figure(vals, errs, cfg)
            st.pyplot(fig)
            save_figure(fig, gcfg, bar_title or "MMPBSA_dG", "components", "bar_comp",
                        extra_buttons=[dict(label="📊 数值 CSV", mime="text/csv",
                                            file_name="dG_components.csv",
                                            data=pd.DataFrame({"能量项": sel_terms,
                                                               "中文名": [M.TERM_META.get(t, ("", ""))[0] for t in sel_terms],
                                                               "数值": [vals[t] for t in sel_terms],
                                                               "SD": [sd_all.get(t, np.nan) for t in sel_terms],
                                                               "SEM": [sem_all.get(t, np.nan) for t in sel_terms],
                                                               "单位": dst_unit})
                                            .to_csv(index=False).encode("utf-8-sig"))])
            plt.close(fig)

        st.divider()
        st.markdown("##### 📋 完整能量汇总表")
        df_sum = M.results_summary_frame(res, "kcal/mol", "kcal/mol")
        if df_sum.empty:
            st.info("没有得到汇总表。")
        else:
            show = df_sum.copy()
            num_cols = [c for c in show.columns
                        if show[c].dtype.kind in "fi" and not str(c).endswith("± SD")]
            show[num_cols] = (show[num_cols] * factor).round(2)
            st.dataframe(show, use_container_width=True)
            st.caption("表格单位：%s（由侧边栏单位设置换算）" % dst_unit)
            csv_button(show, "📊 汇总表 CSV", "MMPBSA_summary.csv", "bar_sum_csv")

        st.divider()
        st.markdown("##### ⚖️ 多体系对比（如 WT vs 突变体）")
        if len(have_results) < 2:
            st.caption("上传多个体系的 .dat 文件（文件名不同即可）后，这里可以并排比较。")
        else:
            cmp_sel = st.multiselect("参与对比的体系", names_r, default=names_r[:4],
                                     key="bar_cmp_sys")
            cmp_terms = st.multiselect("对比的能量项", avail,
                                       default=[t for t in ["VDWAALS", "EEL", "EPB", "EGB",
                                                            "ESURF", "DELTA TOTAL"] if t in avail] or avail[:5],
                                       key="bar_cmp_terms",
                                       format_func=lambda t: "%s (%s)" % (
                                           M.TERM_META.get(t, ("", ""))[0] or t, t))
            if len(cmp_sel) >= 2 and cmp_terms:
                c1, c2 = st.columns(2)
                cmp_title = c1.text_input("对比图标题", value="Comparison of binding free energy",
                                          key="bar_cmp_title")
                cmp_rot = c2.slider("X 标签旋转", 0, 90, 20, 15, key="bar_cmp_rot")
                datasets = []
                for i, nm in enumerate(cmp_sel):
                    e = next(x for x in have_results if x["name"] == nm)
                    v, sd, sm = values_errors(e["results"])
                    datasets.append(dict(name=nm, values=v,
                                         errors=(sd if error_kind == "sd" else sm),
                                         color=palette[i % len(palette)]))
                cfg2 = dict(title=cmp_title, ylabel=bar_ylabel, figsize=(gcfg["figsize"][0] * 1.15,
                                                                         gcfg["figsize"][1]),
                            dpi=gcfg["disp_dpi"], font=gcfg["font"], font_size=gcfg["font_size"],
                            error=error_kind,
                            rotate_xtick=(None if auto_layout else cmp_rot),
                            auto_layout=auto_layout, caption=show_caption,
                            label_lang=label_lang)
                cfg2 = merge_style(cfg2, stl, gcfg)
                cfg2["legend"] = dict(show=True, loc="best", ncol=1, frame=False, alpha=1.0)
                fig2 = M.make_energy_compare_figure(datasets, cmp_terms, cfg2)
                st.pyplot(fig2)
                save_figure(fig2, gcfg, cmp_title or "MMPBSA_compare", "compare", "bar_cmp")
                plt.close(fig2)
                cmp_rows = []
                for t in cmp_terms:
                    row = {"能量项": t, "中文名": M.TERM_META.get(t, ("", ""))[0] or t}
                    for d in datasets:
                        row[d["name"]] = round(d["values"].get(t, np.nan), 2)
                    cmp_rows.append(row)
                df_cmp = pd.DataFrame(cmp_rows)
                st.dataframe(df_cmp, use_container_width=True)
                csv_button(df_cmp, "📊 对比表 CSV", "MMPBSA_compare.csv", "bar_cmp_csv")


# =====================================================================
# 标签页 2: 残基能量分解
# =====================================================================

with tab_res:
    st.markdown("#### 🧬 逐残基能量分解（hot-spot 分析）")
    st.caption("找出对结合贡献最大的关键残基。负值越大表示该残基越有利于结合；"
               "常用阈值 ±1~2 kcal/mol 来定义 hot-spot。")

    if not have_decomp:
        st.info("需要上传 FINAL_DECOMP_MMPBSA.dat（或 FINAL_DECOMP_MMPBSA.csv）。")
    else:
        names_d = [e["name"] for e in have_decomp]
        d1, d2 = st.columns([1, 3])
        pick_d = d1.selectbox("体系", names_d, key="res_sys")
        ent_d = next(e for e in have_decomp if e["name"] == pick_d)
        dec = ent_d["decomp"]
        tbl = dec["tidy"] if dec.get("tidy") is not None else pd.DataFrame()
        if tbl.empty:
            st.warning("这份分解文件里没有解析到逐残基数据。")
        else:
            cols = [c for c in tbl.columns if not str(c).startswith("__")]
            term_d = d2.selectbox("主能量项", cols,
                                  index=cols.index("DELTA TOTAL") if "DELTA TOTAL" in cols else 0,
                                  key="res_term",
                                  format_func=lambda c: "%s (%s)" % (
                                      M.TERM_META.get(c, ("", ""))[0] or c, c))

            with st.expander("🎨 分解图设置", expanded=True):
                r1, r2, r3, r4 = st.columns(4)
                mode_d = r1.radio("图形类型", ["total", "stacked"],
                                  format_func=lambda s: "单色柱(总量)" if s == "total" else "堆叠(分能量项)",
                                  key="res_mode")
                top_n = r2.number_input("只画贡献最大的 N 个残基（0=全部）", 0, 200, 0, 1, key="res_topn")
                sort_by = r3.selectbox("排序方式", ["resnum", "value", "abs"],
                                       format_func=lambda s: {"resnum": "按残基编号", "value": "按数值",
                                                              "abs": "按绝对值"}[s], key="res_sort")
                threshold = r4.number_input("hot-spot 阈值 (kcal/mol)", 0.0, 20.0, 1.0, 0.5,
                                            key="res_thr",
                                            help="|ΔG| 超过该值的残基用高亮色标出；0 表示不高亮")
                r5, r6, r7, r8 = st.columns(4)
                annotate_k = r5.number_input("标注热点残基个数", 0, 20, 0, 1, key="res_anno")
                cumulative = r6.checkbox("叠加累积贡献曲线", value=False, key="res_cum")
                auto_layout_d = r7.checkbox("自动排版轴标签", value=True, key="res_auto",
                                            help="残基多时自动竖排并抽稀标签, 避免糊成一团")
                rotate_d = r8.slider("手动旋转角度", 0, 90, 90, 15, key="res_rot",
                                     disabled=auto_layout_d)
                r9, r10, r11, r12 = st.columns(4)
                tick_step_d = r9.number_input("标签显示间隔（0=自动）", 0, 50, 0, 1,
                                              key="res_step",
                                              help="例如填 5 表示每 5 个残基标一个编号")
                res_title = r10.text_input("标题", value="Per-residue energy decomposition",
                                           key="res_title")
                res_xlabel = r11.text_input("X 轴标签", value="Residue", key="res_xl")
                res_ylabel = r12.text_input("Y 轴标签", value=M.format_energy_label(dst_unit),
                                            key="res_yl")
                stl_d = style_controls("res_", wrap=False)

            cfg_d = dict(title=res_title, xlabel=res_xlabel, ylabel=res_ylabel,
                         figsize=(max(gcfg["figsize"][0], 8.0), gcfg["figsize"][1] * 0.85 + 1.0),
                         dpi=gcfg["disp_dpi"], font=gcfg["font"], font_size=gcfg["font_size"],
                         mode=mode_d, term=term_d, top_n=int(top_n), sort_by=sort_by,
                         threshold=(threshold if threshold > 0 else None),
                         cumulative=cumulative, annotate_hotspots=int(annotate_k),
                         rotate_xtick=(None if auto_layout_d else rotate_d),
                         auto_layout=auto_layout_d, tick_step=int(tick_step_d),
                         label_lang="sym",
                         legend=dict(show=True, loc="best", ncol=1, frame=False, alpha=1.0))
            cfg_d = merge_style(cfg_d, stl_d, gcfg)
            try:
                fig_d = M.make_residue_bar_figure(tbl, cfg_d)
                st.pyplot(fig_d)
                hot = M.residue_ranking(tbl, term_d, top=20)
                save_figure(fig_d, gcfg, res_title, "residue", "res_bar",
                            extra_buttons=[dict(label="🏆 Hot-spot 表 CSV", mime="text/csv",
                                                file_name="hotspots.csv",
                                                data=hot.to_csv(index=False).encode("utf-8-sig"))])
                plt.close(fig_d)
            except Exception as e:                        # noqa: BLE001
                st.error("绘图失败：%s" % e)

            st.markdown("##### 🔥 关键残基（按 |ΔG| 排序）")
            hot_all = M.residue_ranking(tbl, term_d, top=15)
            if not hot_all.empty:
                show_hot = hot_all.copy()
                show_hot["value"] = (show_hot["value"] * factor).round(2)
                st.dataframe(show_hot[["Residue", "resname", "value"]].rename(
                    columns={"resname": "残基", "value": "ΔG (%s)" % dst_unit}),
                    use_container_width=True)
                stat = M.summarize_decomp(tbl, term_d)
                if stat:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("残基数", stat["n"])
                    m2.metric("ΔG 合计", "%.2f %s" % (stat["total"] * factor, dst_unit))
                    m3.metric("有利残基 (< -0.5)", stat["n_fav"])
                    m4.metric("最强贡献", "%.2f %s" % (stat["strongest"] * factor, dst_unit))

            st.divider()
            st.markdown("##### 🌡️ 残基 × 能量项 热图")
            with st.expander("热图设置", expanded=False):
                h1, h2, h3, h4 = st.columns(4)
                hm_terms = h1.multiselect("能量项", cols,
                                          default=[c for c in cols if c in
                                                   ("VDWAALS", "EEL", "EPB", "EGB", "ESURF",
                                                    "DELTA TOTAL")][:6] or cols[:4],
                                          key="res_hm_terms")
                hm_top = h2.number_input("只画前 N 个残基（0=全部）", 0, 300, 0, 5, key="res_hm_top")
                hm_vals = h3.checkbox("显示数值", value=False, key="res_hm_vals")
                hm_cmap = h4.selectbox("色标", ["RdBu_r", "coolwarm", "bwr", "PRGn_r", "Spectral_r"],
                                       key="res_hm_cmap")
                h5, h6, h7, h8 = st.columns(4)
                hm_sort = h5.selectbox("排序", ["resnum", "abs"], key="res_hm_sort",
                                       format_func=lambda s: "按残基编号" if s == "resnum" else "按贡献绝对值")
                hm_auto = h7.checkbox("自动排版轴标签", value=True, key="res_hm_auto")
                hm_step = h8.number_input("标签显示间隔（0=自动）", 0, 50, 0, 1, key="res_hm_step")
                hm_title = h6.text_input("热图标题", value="Residue energy decomposition heatmap",
                                         key="res_hm_title")
            if hm_terms:
                cfg_h = dict(title=hm_title, xlabel="Residue", cmap=hm_cmap,
                             terms=hm_terms, top_n=int(hm_top), sort_by=hm_sort,
                             show_values=hm_vals, clim=None,
                             auto_layout=hm_auto, tick_step=int(hm_step),
                             label_lang="sym",
                             cbar_label=M.format_energy_label(dst_unit),
                             figsize=(max(gcfg["figsize"][0], 9.5), 3.6),
                             dpi=gcfg["disp_dpi"], font=gcfg["font"],
                             font_size=gcfg["font_size"], transparent=gcfg["transparent"])
                try:
                    fig_h = M.make_residue_heatmap(tbl, cfg_h)
                    st.pyplot(fig_h)
                    save_figure(fig_h, gcfg, hm_title, "heatmap", "res_hm",
                                extra_buttons=[dict(label="🌡️ 分解表 CSV", mime="text/csv",
                                                    file_name="decomposition.csv",
                                                    data=tbl.to_csv().encode("utf-8-sig"))])
                    plt.close(fig_h)
                except Exception as e:                    # noqa: BLE001
                    st.error("热图绘制失败：%s" % e)


# =====================================================================
# 标签页 3: 收敛与分布
# =====================================================================

with tab_conv:
    st.markdown("#### 📉 能量收敛与分布")
    st.caption("用逐帧数据检查 ΔG 是否收敛：曲线平稳、累积平均走平、分块平均在均值附近波动，"
               "说明采样充分。分布图可用来判断 ΔG 的离散程度与是否近似正态。")

    if not have_frame:
        st.info("需要上传含有逐帧能量的 CSV（FINAL_RESULTS_MMPBSA.csv，或任何含 Frame 与能量列的表格）。")
    else:
        names_f = [e["name"] for e in have_frame]
        c1, c2 = st.columns([1, 2])
        pick_f = c1.selectbox("数据来源体系", names_f, key="conv_sys")
        ent_f = next(e for e in have_frame if e["name"] == pick_f)
        fdf = ent_f["frame"]
        cand_terms = [c for c in fdf.columns if str(c) not in ("Frame", "Resid")]
        # 默认选总能量项: DELTA TOTAL > TOTAL > 最后一列
        default_term = (M.find_term_column(fdf, "DELTA TOTAL")
                        or M.find_term_column(fdf, "TOTAL")
                        or (cand_terms[-1] if cand_terms else None))
        term_f = c2.selectbox("能量项", cand_terms,
                              index=cand_terms.index(default_term) if default_term in cand_terms else 0,
                              key="conv_term")

        with st.expander("📈 收敛图设置", expanded=True):
            v1, v2, v3, v4 = st.columns(4)
            show_raw = v1.checkbox("显示原始曲线", value=True, key="conv_raw")
            running = v2.checkbox("显示累积平均", value=True, key="conv_run")
            band = v3.radio("均值带", ["sd", "sem", "none"],
                            format_func=lambda s: {"sd": "±SD", "sem": "±SEM", "none": "不显示"}[s],
                            horizontal=True, key="conv_band")
            block_avg = v4.checkbox("分块平均误差棒", value=False, key="conv_blk")
            v5, v6, v7 = st.columns(3)
            n_blocks = v5.number_input("分块数", 3, 50, 10, key="conv_nb", disabled=not block_avg)
            use_win = v6.checkbox("限定统计区间", value=False, key="conv_win")
            shade = v7.checkbox("区间外灰底", value=True, key="conv_shade")
            xvals = pd.to_numeric(fdf["Frame"], errors="coerce") if "Frame" in fdf.columns else \
                pd.Series(np.arange(1, len(fdf) + 1))
            w1, w2 = st.columns(2)
            w_start = w1.number_input("起始帧", value=float(np.nanmin(xvals)), format="%.0f",
                                      key="conv_ws", disabled=not use_win)
            w_end = w2.number_input("结束帧", value=float(np.nanmax(xvals)), format="%.0f",
                                    key="conv_we", disabled=not use_win)
            v8, v9, v10 = st.columns(3)
            conv_title = v8.text_input("标题", value="Energy convergence", key="conv_title")
            conv_xl = v9.text_input("X 轴标签", value="Frame", key="conv_xl")
            conv_yl = v10.text_input("Y 轴标签", value=M.format_energy_label(dst_unit), key="conv_yl")
            stl_c = style_controls("conv_", wrap=False)

        cfg_c = dict(title=conv_title, xlabel=conv_xl, ylabel=conv_yl, term=term_f,
                     figsize=gcfg["figsize"], dpi=gcfg["disp_dpi"], font=gcfg["font"],
                     font_size=gcfg["font_size"], show_raw=show_raw, running=running,
                     band=band, block_average=block_avg, n_blocks=int(n_blocks),
                     window=dict(start=(w_start if use_win else None),
                                 end=(w_end if use_win else None), shade=shade),
                     legend=dict(show=True, loc="upper right", ncol=1, frame=False, alpha=1.0))
        cfg_c = merge_style(cfg_c, stl_c, gcfg)
        try:
            fig_c = M.make_convergence_figure(fdf, cfg_c)
            st.pyplot(fig_c)
            save_figure(fig_c, gcfg, conv_title, "convergence", "conv",
                        extra_buttons=[dict(label="📈 逐帧数据 CSV", mime="text/csv",
                                            file_name="per_frame.csv",
                                            data=fdf.to_csv(index=False).encode("utf-8-sig"))])
            plt.close(fig_c)
        except Exception as e:                            # noqa: BLE001
            st.error("收敛图绘制失败：%s" % e)

        st.divider()
        st.markdown("##### 📊 分布与统计")
        d1, d2, d3, d4 = st.columns(4)
        dist_terms = d1.multiselect("统计的能量项", cand_terms,
                                    default=([default_term] if default_term else cand_terms[:1]),
                                    key="conv_dist_terms")
        dist_kind = d2.selectbox("分布图类型", ["hist", "kde", "violin", "box"],
                                 format_func=lambda s: {"hist": "直方图", "kde": "核密度曲线",
                                                        "violin": "小提琴图", "box": "箱线图"}[s],
                                 key="conv_dist_kind")
        dist_title = d3.text_input("分布图标题", value="", key="conv_dist_title")
        show_norm = d4.checkbox("正态性检验", value=True, key="conv_norm")

        if dist_terms:
            try:
                series = [dict(label=str(t), y=pd.to_numeric(fdf[t], errors="coerce").dropna().values,
                               color=palette[i % len(palette)])
                          for i, t in enumerate(dist_terms)]
                cfg_dist = dict(kind=dist_kind, title=dist_title,
                                ylabel=M.format_energy_label(dst_unit),
                                figsize=(max(5.4, 1.6 * len(series) + 2.4), gcfg["figsize"][1]),
                                dpi=gcfg["disp_dpi"], font=gcfg["font"],
                                font_size=gcfg["font_size"], colors=palette,
                                show_mean=True, show_median=(dist_kind in ("violin", "box")),
                                show_points=False, error_kind="sd",
                                transparent=gcfg["transparent"])
                fig_dist = G.make_distribution_figure(series, cfg_dist)
                st.pyplot(fig_dist)
                save_figure(fig_dist, gcfg, dist_title or "distribution", "distribution", "conv_dist")
                plt.close(fig_dist)
            except Exception as e:                        # noqa: BLE001
                st.error("分布图绘制失败：%s" % e)

            rows = []
            for t in dist_terms:
                stt = M.per_frame_stats(fdf, t)
                rows.append({"能量项": t, "帧数": stt["n"],
                             "均值": round(stt["mean"] * factor, 3),
                             "SD": round(stt["std"] * factor, 3),
                             "SEM": round(stt["sem"] * factor, 3),
                             "95% CI": round(stt["ci95"] * factor, 3),
                             "块平均 SEM": (round(stt["block_sem"] * factor, 3)
                                            if np.isfinite(stt["block_sem"]) else None),
                             "最小": round(stt["min"] * factor, 3),
                             "最大": round(stt["max"] * factor, 3)})
            df_stat = pd.DataFrame(rows)
            st.dataframe(df_stat, use_container_width=True)
            csv_button(df_stat, "📊 统计表 CSV", "per_frame_stats.csv", "conv_stat_csv")
            st.caption("提示：轨迹相邻帧高度相关，SEM 常被低估；「块平均 SEM」把轨迹分成 %d 块后估计，"
                       "更保守，投稿时更稳妥。" % 10)

            if show_norm:
                from scipy import stats as sstats
                nrows = []
                for t in dist_terms:
                    v = pd.to_numeric(fdf[t], errors="coerce").dropna().values
                    if v.size >= 8:
                        try:
                            p = float(sstats.normaltest(v).pvalue)
                            nrows.append({"能量项": t, "正态性检验(normaltest) p": "%.3g" % p,
                                          "结论": "近似正态" if p > 0.05 else "偏离正态"})
                        except Exception:
                            pass
                if nrows:
                    st.dataframe(pd.DataFrame(nrows), use_container_width=True)


# =====================================================================
# 标签页 4: 相关性与对比
# =====================================================================

with tab_corr:
    st.markdown("#### 🔗 能量项相关性与多体系对比")
    st.caption("能量项之间往往强相关（例如 ΔEEL 与 ΔEPB 相互补偿），相关矩阵能说明这一点；"
               "多体系逐帧 ΔG 的差异检验可用于判断突变是否显著改变了结合能力。")

    if not have_frame:
        st.info("需要逐帧 CSV 数据。")
    else:
        names_f = [e["name"] for e in have_frame]
        c1, c2 = st.columns([1, 3])
        pick_c = c1.selectbox("体系", names_f, key="corr_sys")
        ent_c = next(e for e in have_frame if e["name"] == pick_c)
        fdf = ent_c["frame"]
        cand_terms = [c for c in fdf.columns if str(c) not in ("Frame", "Resid")]
        sel_c = c2.multiselect("参与相关分析的能量项", cand_terms, default=cand_terms[:6],
                               key="corr_terms")

        with st.expander("🎨 设置", expanded=True):
            k1, k2, k3 = st.columns(3)
            corr_method = k1.selectbox("相关系数", ["pearson", "spearman"], key="corr_m",
                                       format_func=lambda s: "Pearson r" if s == "pearson" else "Spearman ρ")
            corr_title = k2.text_input("标题", value="Correlation between energy components",
                                       key="corr_title")
            corr_vals = k3.checkbox("显示数值", value=True, key="corr_vals")
            k4, k5 = st.columns(2)
            corr_cmap = k4.selectbox("色标", ["RdBu_r", "coolwarm", "bwr", "PiYG"], key="corr_cmap")
            corr_mask = k5.checkbox("只显示下三角", value=False, key="corr_mask")

        if len(sel_c) >= 2:
            corr = M.correlation_matrix(fdf, sel_c, method=corr_method)
            if not corr.empty:
                cfg_k = dict(title=corr_title, cmap=corr_cmap, show_values=corr_vals,
                             mask_upper=corr_mask,
                             cbar_label="Pearson r" if corr_method == "pearson" else "Spearman ρ",
                             figsize=(max(6.0, 0.62 * len(corr) + 2.0),
                                      max(5.2, 0.55 * len(corr) + 1.6)),
                             dpi=gcfg["disp_dpi"], font=gcfg["font"],
                             font_size=gcfg["font_size"], transparent=gcfg["transparent"],
                             label_lang="sym")
                try:
                    fig_k = M.make_correlation_heatmap(corr, cfg_k)
                    st.pyplot(fig_k)
                    save_figure(fig_k, gcfg, corr_title, "correlation", "corr_hm",
                                extra_buttons=[dict(label="🔗 相关矩阵 CSV", mime="text/csv",
                                                    file_name="correlation.csv",
                                                    data=corr.round(4).to_csv().encode("utf-8-sig"))])
                    plt.close(fig_k)
                except Exception as e:                    # noqa: BLE001
                    st.error("相关矩阵绘制失败：%s" % e)
        else:
            st.info("请至少选择两个能量项。")

        st.divider()
        st.markdown("##### ⚡ 双项散点")
        s1, s2, s3, s4 = st.columns(4)
        xterm = s1.selectbox("X 轴能量项", cand_terms, index=0, key="corr_x")
        yterm = s2.selectbox("Y 轴能量项", cand_terms,
                             index=min(1, len(cand_terms) - 1), key="corr_y")
        sc_title = s3.text_input("散点图标题", value="", key="corr_sct")
        sc_fit = s4.checkbox("线性拟合", value=True, key="corr_fit")
        try:
            cfg_s = dict(title=sc_title, xlabel=xterm, ylabel=yterm, fit=sc_fit,
                         figsize=(gcfg["figsize"][0] * 0.75 + 1.0, gcfg["figsize"][1]),
                         dpi=gcfg["disp_dpi"], font=gcfg["font"], font_size=gcfg["font_size"],
                         transparent=gcfg["transparent"])
            fig_s = M.make_scatter_figure(fdf[xterm], fdf[yterm], cfg_s)
            st.pyplot(fig_s)
            save_figure(fig_s, gcfg, sc_title or ("%s_vs_%s" % (xterm, yterm)), "scatter", "corr_sc")
            plt.close(fig_s)
        except Exception as e:                            # noqa: BLE001
            st.error("散点图绘制失败：%s" % e)

        st.divider()
        st.markdown("##### ⚖️ 多体系 ΔG 显著性检验")
        if len(have_frame) < 2:
            st.caption("上传多个体系的逐帧 CSV（文件名区分体系名）后，可在这里做组间比较。")
        else:
            g1, g2, g3 = st.columns(3)
            a_sys = g1.selectbox("体系 A", names_f, index=0, key="cmp_a")
            b_sys = g2.selectbox("体系 B", names_f, index=min(1, len(names_f) - 1), key="cmp_b")
            cmp_term = g3.selectbox("比较的能量项", cand_terms,
                                    index=cand_terms.index(default_term) if default_term in cand_terms else 0,
                                    key="cmp_term")
            fa = next(e for e in have_frame if e["name"] == a_sys)["frame"]
            fb = next(e for e in have_frame if e["name"] == b_sys)["frame"]
            va = pd.to_numeric(fa[cmp_term], errors="coerce").dropna().values if cmp_term in fa.columns else np.array([])
            vb = pd.to_numeric(fb[cmp_term], errors="coerce").dropna().values if cmp_term in fb.columns else np.array([])
            if va.size and vb.size:
                p, stars, method = M.significance_test(va, vb, "auto")
                q1, q2, q3 = st.columns(3)
                q1.metric("%s 均值" % a_sys, "%.2f %s" % (va.mean() * factor, dst_unit))
                q2.metric("%s 均值" % b_sys, "%.2f %s" % (vb.mean() * factor, dst_unit))
                q3.metric("差异", "%.2f %s" % ((vb.mean() - va.mean()) * factor, dst_unit))
                st.caption("检验方法：%s ｜ p = %s ｜ 显著性：%s"
                           % (method, M.format_pvalue(p), stars))
                try:
                    serie = [dict(label=a_sys, y=va, color=palette[0]),
                             dict(label=b_sys, y=vb, color=palette[1 % len(palette)])]
                    cfg_v = dict(kind="violin", ylabel=M.format_energy_label(dst_unit),
                                 figsize=(4.6, gcfg["figsize"][1]), dpi=gcfg["disp_dpi"],
                                 font=gcfg["font"], font_size=gcfg["font_size"],
                                 colors=palette, show_mean=True, show_median=True,
                                 sig=dict(enable=True, method="auto", mode="first_vs_all"),
                                 transparent=gcfg["transparent"])
                    fig_v = G.make_distribution_figure(serie, cfg_v)
                    st.pyplot(fig_v)
                    save_figure(fig_v, gcfg, "%s_vs_%s" % (a_sys, b_sys), "compare_dist", "cmp_dist")
                    plt.close(fig_v)
                except Exception as e:                    # noqa: BLE001
                    st.error("对比图绘制失败：%s" % e)
                st.caption("注意：轨迹帧之间不独立，p 值仅作参考；"
                           "严谨做法是先用块平均得到独立样本再检验。")


# =====================================================================
# 标签页 5: 数据表与导出
# =====================================================================

with tab_table:
    st.markdown("#### 📋 数据表与批量导出")
    st.caption("所有体系的能量汇总、逐帧数据、分解结果都可以在这里一次性导出。")

    if have_results:
        merged = []
        for e in have_results:
            df_sum = M.results_summary_frame(e["results"], "kcal/mol", "kcal/mol")
            if df_sum.empty:
                continue
            keep = ["能量项", "中文名"] + [c for c in df_sum.columns
                                          if not c.endswith("± SD") and c not in ("能量项", "中文名")]
            sub = df_sum[keep].copy()
            numc = [c for c in sub.columns if sub[c].dtype.kind in "fi"]
            sub[numc] = (sub[numc] * factor).round(3)
            sub.insert(0, "体系", e["name"])
            merged.append(sub)
        if merged:
            df_all = pd.concat(merged, ignore_index=True)
            st.markdown("##### 全部体系能量汇总")
            st.dataframe(df_all, use_container_width=True)
            c1, c2 = st.columns(2)
            with c1:
                csv_button(df_all, "📊 全部汇总 CSV", "MMPBSA_all_summary.csv", "tab_all_csv")
            with c2:
                try:
                    import io as _io
                    buf = _io.BytesIO()
                    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
                        df_all.to_excel(xw, index=False, sheet_name="summary")
                    st.download_button("📗 全部汇总 Excel", data=buf.getvalue(),
                                       file_name="MMPBSA_all_summary.xlsx",
                                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                       key="tab_all_xlsx")
                except Exception:
                    st.caption("（安装 openpyxl 后可导出 Excel）")

    if have_decomp:
        st.markdown("##### 逐残基分解汇总")
        dsel = st.selectbox("体系", [e["name"] for e in have_decomp], key="tab_dec_sys")
        e_d = next(e for e in have_decomp if e["name"] == dsel)
        tbl = e_d["decomp"]["tidy"]
        if tbl is not None and not tbl.empty:
            out = (tbl * factor).round(3)
            st.dataframe(out.head(30), use_container_width=True)
            csv_button(out.reset_index(), "🧬 逐残基分解 CSV", "decomposition.csv", "tab_dec_csv")

    if have_frame:
        st.markdown("##### 逐帧数据")
        fsel = st.selectbox("体系", [e["name"] for e in have_frame], key="tab_fr_sys")
        e_f = next(e for e in have_frame if e["name"] == fsel)
        st.dataframe(e_f["frame"].head(20), use_container_width=True)
        csv_button(e_f["frame"], "📉 逐帧数据 CSV", "per_frame.csv", "tab_fr_csv")

    st.divider()
    with st.expander("📖 使用说明与常见问题", expanded=False):
        st.markdown(
            "- **能量单位**：gmx_MMPBSA 默认输出 kJ/mol，MMPBSA.py 默认 kcal/mol，"
            "在左侧侧边栏选对即可，程序会自动换算（1 kcal/mol = 4.184 kJ/mol）。\n"
            "- **误差棒含义**：SD 是逐帧能量分布的标准差，SEM 是均值标准误；"
            "论文里通常写 mean ± SEM，但要注意帧之间不独立。\n"
            "- **热力学循环**：ΔG_bind = ΔG_complex − ΔG_receptor − ΔG_ligand，"
            "即文件里的 Differences 段，本工具组分图默认使用该段。\n"
            "- **熵贡献**：若做了 -nomp / 正态模式熵分析，请把熵值单独说明，"
            "本工具只画焓与溶剂化部分。\n"
            "- **残基编号**：分解文件里的编号是拓扑中的残基序号，"
            "如需与晶体结构编号对应，请自行在图上标注。\n"
            "- **坐标轴排版**：默认开启「自动排版轴标签」——程序会用渲染器量出每个标签的"
            "实际占位，自动选择旋转角度、折行或抽稀，保证标签不重叠；"
            "残基很多时也可以手动指定「标签显示间隔」。\n"
            "- **轴标签形式**：默认使用论文通用符号（ΔE_vdw、ΔE_ele、ΔG_GB、ΔG_surf、ΔG_bind），"
            "最紧凑；需要中文可在设置里切换，并勾选「图注列出符号含义」自动加脚注。")

st.divider()
st.caption("MM-PBSA 作图工具 ｜ 输出建议：投稿用 PDF/SVG 矢量图或 600 dpi TIFF；"
           "误差棒与统计方法请在方法部分注明。")


