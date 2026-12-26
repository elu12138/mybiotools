# -*- coding: utf-8 -*-
"""
03 序列 Logo 生成器 (v2)
=========================
把 FASTA / Excel / CSV / 纯文本序列直接变成论文级 Sequence Logo。

相比旧版的改进
--------------
1) **对齐不再一律截断**: 可选 保持原样 / 最短截断 / 最长补 gap / 剔除过短序列 /
   去两端 gap 列 / 指定区间, 并如实报告每一步丢了多少数据。
2) **gap 处理正确**: 逐位点可选"忽略 gap 只统计真实残基"(默认)或把 gap 当独立字符,
   可按 gap 比例过滤整列, 信息量支持 Schneider 小样本校正。
3) **统计与导出**: 逐位点一致残基/频率/信息量/熵/gap 比例表, 一致序列, 全部可导出 CSV。
4) **期刊级出图**: 统一字体/配色/图幅, 坐标轴自动排版(位置多也不会糊),
   PNG / PDF / SVG / EPS / TIFF(600 dpi) 全格式导出, 可选在下方显示一致序列行。
"""

import io
import os
import sys
from collections import OrderedDict

import numpy as np
import pandas as pd

import streamlit as st
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import utils.logo_lib as L
    import utils.gromacs_plot_lib as G
except Exception as _e:                                    # pragma: no cover
    st.set_page_config(page_title="序列 Logo 生成器", page_icon="🧬", layout="wide")
    st.error("核心库导入失败: %s" % _e)
    st.caption("请确认 utils/logo_lib.py 与 utils/gromacs_plot_lib.py 都在项目目录下。")
    st.stop()

st.set_page_config(page_title="序列 Logo 生成器 v2", page_icon="🧬", layout="wide")


# =====================================================================
# 缓存与工具
# =====================================================================

@st.cache_data(show_spinner=False)
def cached_read(name, data, sheet=None, column=None):
    """读取上传文件(带缓存) -> (records, 格式说明)。"""
    recs, fmt = L.read_uploaded(name, data, sheet=sheet, column=column)
    return recs, fmt


@st.cache_data(show_spinner=False)
def cached_paste(text):
    recs, fmt = L.parse_sequences_text(text)
    return recs, fmt


@st.cache_data(show_spinner=False)
def cached_clean(records, alphabet, drop_ambiguous):
    return L.clean_sequences(records, alphabet, drop_ambiguous)


@st.cache_data(show_spinner=False)
def cached_align(records, mode, window, min_frac, trim_frac, max_len):
    return L.align_records(records, mode, window=window, min_frac=min_frac,
                           trim_gap_frac=trim_frac, max_len=max_len)


@st.cache_data(show_spinner=False)
def cached_matrix(records, alphabet, y_type, gap_policy, correction, drop_gap_cols,
                  min_obs=2):
    return L.build_matrix(records, alphabet, y_type=y_type, gap_policy=gap_policy,
                          correction=correction, drop_gap_cols=drop_gap_cols,
                          min_obs=min_obs)


def style_controls(k, wrap=True, default_hide_top=True):
    """网格 / 边框 / 刻度 等共用风格控件。"""
    from contextlib import nullcontext
    with (st.expander("🎛️ 绘图风格", expanded=False) if wrap else nullcontext()):
        if not wrap:
            st.markdown("**🎛️ 绘图风格**")
        c1, c2, c3 = st.columns(3)
        with c1:
            show_grid = st.checkbox("显示水平网格", value=False, key=k + "grid")
            grid_alpha = st.slider("网格透明度", 0.05, 1.0, 0.25, 0.05, key=k + "ga")
        with c2:
            hide_top = st.checkbox("隐藏上/右边框", value=True, key=k + "htop")
            spine_lw = st.slider("边框粗细", 0.5, 3.0, 1.4, 0.1, key=k + "slw")
        with c3:
            tick_dir = st.selectbox("刻度朝向", ["out", "in"], index=0, key=k + "tdir")
            rotate = st.selectbox("X 标签旋转", ["自动", 0, 30, 45, 60, 90], index=0,
                                  key=k + "rot")
    return dict(show_grid=show_grid, grid_alpha=grid_alpha, hide_top=hide_top,
                spine_lw=spine_lw, tick_dir=tick_dir,
                rotate=None if rotate == "自动" else int(rotate))


def save_figure(fig, gcfg, base_title, suffix, key_prefix, extra_buttons=()):
    """按侧边栏选择的格式导出。"""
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
        except Exception as e:                             # noqa: BLE001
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


# =====================================================================
# 侧边栏
# =====================================================================

with st.sidebar:
    st.header("📐 画布与字体")
    preset = st.selectbox("图幅预设", list(G.JOURNAL_SIZES.keys()), index=3)
    if G.JOURNAL_SIZES[preset] is None:
        c1, c2 = st.columns(2)
        w_cm = c1.number_input("宽 (cm)", 4.0, 50.0, 17.5, 0.5)
        h_cm = c2.number_input("高 (cm)", 2.0, 30.0, 6.0, 0.5)
    else:
        w_cm, h_cm = G.JOURNAL_SIZES[preset]
        st.caption("图幅: %.1f × %.1f cm" % (w_cm, h_cm))
    font = st.selectbox("字体", G.FONT_CHOICES, index=0)
    font_size = st.number_input("基础字号", 6.0, 30.0, 12.0, 0.5)
    disp_dpi = st.selectbox("显示清晰度 (DPI)", [100, 150, 200, 300], index=1)

    st.divider()
    st.header("📤 导出")
    formats = st.multiselect("导出格式", list(G.EXPORT_FORMATS.keys()), default=["png", "pdf"],
                             format_func=lambda kk: G.EXPORT_FORMATS[kk][0])
    export_dpi = st.selectbox("位图导出 DPI", [300, 600, 150, 1200], index=0)
    transparent = st.checkbox("导出背景透明", value=False)
    timestamp = st.checkbox("文件名加时间戳", value=False)

    with st.expander("ℹ️ 支持的输入"):
        st.caption("• FASTA (.fasta/.fa/.fas/.txt)\n"
                   "• Excel (.xlsx, 可选工作表与列)\n"
                   "• CSV / TSV(自动找序列列)\n"
                   "• 纯文本(每行一条序列)\n"
                   "• 或直接粘贴序列\n"
                   "程序会自动清洗数字、空格、星号等杂质。")

gcfg = dict(figsize=(w_cm / 2.54, h_cm / 2.54), font=font, font_size=font_size,
            disp_dpi=int(disp_dpi), transparent=transparent, export_dpi=int(export_dpi),
            formats=formats, timestamp=timestamp)


# =====================================================================
# 主界面: 数据输入
# =====================================================================

st.title("🧬 序列 Logo 生成器 v2")
st.markdown("上传或粘贴序列，自动清洗对齐后生成 **论文级 Sequence Logo**："
            "逐位点碱基/残基频率、信息量、gap 处理策略全部可控，"
            "并支持 **PNG / PDF / SVG / EPS / TIFF(600 dpi)** 导出。")

src_mode = st.radio("数据来源", ["上传文件", "直接粘贴序列"], horizontal=True, key="src")

records, fmt_hint, clean_records_in = [], "", None

if src_mode == "上传文件":
    up = st.file_uploader("拖拽序列文件到此处", type=["fasta", "fa", "fas", "fna", "txt",
                                                      "csv", "tsv", "xlsx", "xlsm"])
    if up is not None:
        try:
            if up.name.lower().endswith((".xlsx", ".xlsm")):
                xls = pd.ExcelFile(io.BytesIO(up.getvalue()))
                c1, c2 = st.columns(2)
                sheet = c1.selectbox("工作表", xls.sheet_names, key="xl_sheet")
                df_peek = pd.read_excel(xls, sheet_name=sheet)
                guess = L._guess_seq_column(df_peek)
                cols = list(df_peek.columns)
                col = c2.selectbox("序列列", cols,
                                   index=cols.index(guess) if guess in cols else 0,
                                   format_func=lambda c: "%s（示例: %s）" % (
                                       c, str(df_peek[c].dropna().iloc[0])[:28]
                                       if len(df_peek[c].dropna()) else ""),
                                   key="xl_col")
                records, fmt_hint = cached_read(up.name, up.getvalue(), sheet, str(col))
                st.caption("Excel 预览（前 5 行）")
                st.dataframe(df_peek[[col]].head(), height=150)
            else:
                records, fmt_hint = cached_read(up.name, up.getvalue())
        except Exception as e:                             # noqa: BLE001
            st.error("文件解析失败: %s" % e)
else:
    txt = st.text_area("粘贴序列（FASTA 或每行一条）", height=180, key="paste",
                       placeholder=">seq1\nACDEFGHIKL\n>seq2\nACDEFGHIKL")
    if txt.strip():
        records, fmt_hint = cached_paste(txt)

if not records:
    st.info("👋 请上传序列文件或粘贴序列。支持 FASTA、Excel、CSV/TSV、纯文本。")
    st.stop()

st.success("已载入 %d 条序列 ｜ 识别格式: %s" % (len(records), fmt_hint))

with st.expander("👀 查看前 5 条序列", expanded=False):
    for nm, s in records[:5]:
        st.text("%-14s %s" % (nm[:14], s[:80] + ("..." if len(s) > 80 else "")))


# =====================================================================
# 清洗与对齐
# =====================================================================

st.divider()
st.subheader("① 序列清洗与对齐")

c1, c2, c3, c4 = st.columns(4)
with c1:
    auto_alpha = L.alphabet_of(records)
    alpha_keys = list(L.ALPHABETS.keys())
    alphabet = st.selectbox("分子类型", alpha_keys, index=alpha_keys.index(auto_alpha),
                            format_func=lambda k: L.ALPHABET_LABELS[k], key="alpha")
    st.caption("自动判断: %s" % L.ALPHABET_LABELS[auto_alpha])
with c2:
    revcomp = st.checkbox("反向互补", value=False, key="rc",
                          disabled=(alphabet == "protein"),
                          help="仅 DNA/RNA 有效；正反链混合的序列集可以先统一方向")
    drop_amb = st.checkbox("剔除含模糊字符的序列", value=False, key="amb",
                           help="如 B/J/O/U/X/Z/N 等非标准字符")
with c3:
    align_mode = st.selectbox("对齐策略", list(L.ALIGN_MODES.keys()),
                              format_func=lambda k: L.ALIGN_MODES[k], key="amode",
                              index=2)
    if align_mode == "drop_short":
        min_frac = st.slider("保留长度 ≥ 中位数的比例", 0.3, 1.0, 0.6, 0.05, key="mf")
    else:
        min_frac = 0.6
    if align_mode == "trim_flanks":
        trim_frac = st.slider("gap 列阈值（高于则视为两端空列）", 0.3, 1.0, 0.5, 0.05, key="tf")
    else:
        trim_frac = 0.5
with c4:
    gap_policy = st.selectbox("gap 处理", list(L.GAP_POLICIES.keys()),
                              format_func=lambda k: L.GAP_POLICIES[k], key="gp")
    drop_gap_cols = st.slider("丢弃 gap 比例高于该值的位点（1.0=不丢）", 0.2, 1.0, 1.0, 0.05,
                              key="dgc")
    min_obs = st.number_input("最少覆盖序列数 N_min（低于则丢弃该位点，1=不丢）",
                              1, 10000, 2, 1, key="nmin",
                              help="序列长度不一时，会有只被 1 条序列覆盖的位点；"
                                   "这类位点的信息量必然等于 log2(20)=4.32 bits，"
                                   "在图上表现为整条满高色带（幽灵列），默认丢弃。")

window = None
if align_mode == "window":
    lo = 1
    hi = max(len(s) for _, s in records)
    w1, w2 = st.columns(2)
    window = (w1.number_input("起始位点", 1, hi, 1, key="w1"),
              w2.number_input("结束位点", 1, hi, min(hi, 60), key="w2"))

clean_recs, clean_rep = cached_clean(tuple((n, str(s)) for n, s in records), alphabet, drop_amb)
if revcomp and alphabet in ("dna", "rna"):
    clean_recs = tuple(L.reverse_complement(list(clean_recs), alphabet))
aligned, align_rep = cached_align(tuple(clean_recs), align_mode,
                                  tuple(window) if window else None,
                                  float(min_frac), float(trim_frac), None)

m1, m2, m3, m4 = st.columns(4)
m1.metric("有效序列", "%d 条" % len(aligned))
lens = [len(s) for _, s in aligned] or [0]
m2.metric("序列长度", "%d - %d" % (min(lens), max(lens)))
m3.metric("清洗丢弃", "%d 条空/无效" % clean_rep["dropped_empty"])
m4.metric("对齐丢弃", "%d 条" % (align_rep["n_in"] - align_rep["n_out"]))

notes = list(align_rep.get("note") or [])
if align_rep["length_before"] and align_rep["length_before"][0] != align_rep["length_before"][1]:
    notes.insert(0, "原始长度不一致: %d - %d" % align_rep["length_before"])
if drop_amb and clean_rep["dropped_ambiguous"]:
    notes.append("剔除含模糊字符序列 %d 条" % clean_rep["dropped_ambiguous"])
for nt in notes:
    st.warning(nt)
if not aligned:
    st.error("对齐后没有可用序列，请检查上面的设置。")
    st.stop()
if len(aligned) < 2:
    st.error("只有 %d 条序列，画不出序列 Logo：每个位点都会算成 100%% 保守，"
             "信息量恒等于 %.2f bits，结果只是一条条满高色带。"
             "请上传 ≥2 条同源序列（或多序列比对结果）。" %
             (len(aligned), L.K_BITS.get(alphabet, 4.32)))
    st.stop()
if len(aligned) < 5:
    st.warning("只有 %d 条序列：信息量会被系统性高估，建议勾选「小样本校正 (Schneider)」"
               "并把 N_min 提高到 2 以上再解读。" % len(aligned))
if min(lens) != max(lens):
    st.error("对齐后长度仍不一致（%d - %d），请把对齐策略改成“统一截断”或“统一补齐”。"
             % (min(lens), max(lens)))
    st.stop()


# =====================================================================
# 绘图设置
# =====================================================================

st.divider()
st.subheader("② 绘图设置")

with st.expander("🎨 图形与配色", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        y_type = st.selectbox("纵轴度量", ["information", "probability"],
                              format_func=lambda s: "信息量 Information (bits)" if s == "information"
                              else "频率 Probability", key="ytype")
        correction = st.checkbox("小样本校正 (Schneider)", value=False, key="corr",
                                 help="序列条数少时信息量会被高估，勾选后按 (K-1)/(2N·ln2) 扣减")
    with c2:
        scheme_keys = list(L.BUILTIN_SCHEMES.keys()) + list(L.LOGOMAKER_SCHEMES) + ["custom"]
        scheme = st.selectbox("配色方案", scheme_keys, index=0, key="scheme",
                              format_func=lambda k: (L.BUILTIN_SCHEMES[k]["label"]
                                                     if k in L.BUILTIN_SCHEMES else
                                                     ("自定义逐字符配色" if k == "custom"
                                                      else "logomaker 内置: " + k)))
        stack_order = st.selectbox("堆叠顺序", ["big_on_top", "small_on_top"], key="stack",
                                   format_func=lambda s: "大字母在上（推荐）" if s == "big_on_top"
                                   else "小字母在上")
    with c3:
        title = st.text_input("标题", value="", key="title")
        xlabel = st.text_input("X 轴标签", value="Position", key="xlabel")
        ylabel = st.text_input("Y 轴标签（留空=自动）", value="", key="ylabel")
    with c4:
        show_consensus = st.checkbox("下方显示一致序列行", value=False, key="cons")
        xstart = st.number_input("起始编号", 0, 10000, 1, key="xstart")
        tick_step = st.number_input("刻度间隔（0=自动）", 0, 200, 0, 1, key="tstep")

    c5, c6, c7, c8 = st.columns(4)
    vpad = c5.slider("字母间距 vpad", 0.0, 0.20, 0.02, 0.01, key="vpad")
    alpha = c6.slider("不透明度", 0.3, 1.0, 1.0, 0.05, key="alpha_op")
    shade_below = c7.slider("低值阴影 shade_below（0=关）", 0.0, 1.0, 0.0, 0.05, key="shade")
    fade_below = c8.slider("低值淡化 fade_below（0=关）", 0.0, 1.0, 0.0, 0.05, key="fade")

custom_colors = None
if scheme == "custom":
    st.markdown("**自定义逐字符配色**（未设置的字符会自动补灰色）")
    present = [c for c in L._letters_of(alphabet) if c in set("".join(s for _, s in aligned))]
    if not present:
        present = list(L._letters_of(alphabet))[:8]
    base_scheme = L.BUILTIN_SCHEMES.get("nucleotide_classic" if alphabet in ("dna", "rna")
                                        else "protein_chemistry")["colors"]
    custom_colors = {}
    ncol = 6
    for i in range(0, len(present), ncol):
        cols = st.columns(ncol)
        for j, ch in enumerate(present[i:i + ncol]):
            with cols[j]:
                custom_colors[ch] = st.color_picker(ch, base_scheme.get(ch, "#B0B0B0"),
                                                    key="cc_%s" % ch)

stl = style_controls("logo_")
caption_txt = st.text_input("图注（可留空；会自动放到图下方）", value="", key="cap")


# =====================================================================
# 生成
# =====================================================================

st.divider()
st.subheader("③ 结果")

try:
    matrix, stats, info = cached_matrix(tuple(aligned), alphabet, y_type, gap_policy,
                                        bool(correction), float(drop_gap_cols),
                                        int(min_obs))
except Exception as e:                                     # noqa: BLE001
    st.error("矩阵构建失败: %s" % e)
    st.stop()

summary = L.summarize(aligned, stats, info, alphabet)
consensus = summary["consensus"]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("序列数", summary["n_seq"])
k2.metric("位点数", summary["length"])
k3.metric("平均信息量", "%.2f bits" % summary["mean_info"])
k4.metric("高保守位点", "%d 个" % summary["conserved"], help="信息量 > 1 bit 的位点")
k5.metric("平均 gap 比例", "%.1f %%" % (100 * summary["mean_gap"]))
if info.get("n_cols_dropped"):
    st.warning("已丢弃 %d 个位点（gap 比例过高，或覆盖序列数低于 N_min=%s）。"
               % (info["n_cols_dropped"], info.get("min_obs")))
if info.get("filter_note"):
    st.warning(info["filter_note"])
if info.get("n_cols_low_cov"):
    st.info("另有 %d 个位点只有 1-2 条序列覆盖（未丢弃时信息量会偏高），"
            "需要更保守可把 N_min 调到 3。" % info["n_cols_low_cov"])

st.markdown("**一致序列**")
st.code(consensus if len(consensus) <= 200 else consensus[:200] + " ...", language=None)

ylabel = (ylabel or "").strip() or info.get("ylabel", "Information content (bits)")
cfg = dict(title=title, xlabel=xlabel, ylabel=ylabel, figsize=gcfg["figsize"],
           dpi=gcfg["disp_dpi"], font=gcfg["font"], font_size=gcfg["font_size"],
           scheme=scheme, custom_colors=custom_colors, stack_order=stack_order,
           vpad=vpad, alpha=alpha,
           shade_below=(shade_below if shade_below > 0 else None),
           fade_below=(fade_below if fade_below > 0 else None),
           xstart=int(xstart), tick_step=int(tick_step),
           rotate_xtick=stl["rotate"], show_consensus=show_consensus,
           auto_layout=True, auto_font=True, caption=caption_txt,
           transparent=gcfg["transparent"],
           spines=dict(hide_top=stl["hide_top"], hide_right=stl["hide_top"], lw=stl["spine_lw"],
                       tick_dir=stl["tick_dir"], minor=False, tick_len=4.5),
           grid_cfg=dict(show=stl["show_grid"], style=":", alpha=stl["grid_alpha"], lw=0.8))

try:
    fig = L.make_logo_figure(matrix, stats, cfg, consensus=consensus, alphabet=alphabet)
    st.pyplot(fig)
    base_title = title or ("Sequence logo (%s)" % L.ALPHABET_LABELS[alphabet].split(" ")[0])
    extra = [dict(label="📋 逐位点统计 CSV", mime="text/csv", file_name="logo_positions.csv",
                  data=stats.to_csv().encode("utf-8-sig")),
             dict(label="🧬 一致序列 FASTA", mime="text/plain", file_name="consensus.fasta",
                  data=(">consensus\n%s\n" % consensus).encode("utf-8")),
             dict(label="🔢 Logo 矩阵 CSV", mime="text/csv", file_name="logo_matrix.csv",
                  data=matrix.to_csv().encode("utf-8-sig"))]
    save_figure(fig, gcfg, base_title, "logo", "logo", extra_buttons=extra)
    plt.close(fig)
except Exception as e:                                     # noqa: BLE001
    import traceback
    st.error("绘图失败: %s" % e)
    with st.expander("错误详情"):
        st.code(traceback.format_exc())


st.divider()
st.markdown("##### 📋 逐位点统计表")
show_stats = stats.copy()
show_stats.insert(0, "位置", show_stats.index)
st.dataframe(show_stats.head(100), use_container_width=True)
if len(show_stats) > 100:
    st.caption("表格仅显示前 100 行，完整数据请用上方「逐位点统计 CSV」导出。")

with st.expander("📖 使用说明与建议", expanded=False):
    st.markdown(
        "- **信息量 (bits)**：R = log₂K − H。蛋白质 K=20（最大 4.32 bits），"
        "核酸 K=4（最大 2 bits）。位点越高说明越保守。\n"
        "- **gap 处理**：默认「忽略 gap」，即每个位点只在真实出现残基的序列上统计频率，"
        "这是 MSA 做 Logo 的常规做法；若想反映测序覆盖度，可改成把 gap 当独立字符。\n"
        "- **小样本校正**：序列条数少于几十条时，信息量会被系统性高估，"
        "可勾选 Schneider 校正得到更保守的数值。\n"
        "- **对齐**：Length 一致才能做 Logo。若序列长度不一，推荐「统一补齐到最长」或"
        "「先剔除过短序列」；已有比对结果(MSA)建议用「去掉两端 gap 列」。\n"
        "- **一致性阈值**：一致序列里出现 x 表示该位点没有明显优势字符。\n"
        "- **投稿建议**：用 PDF/SVG 矢量图，或 600 dpi TIFF；"
        "坐标轴位置刻度会自动抽稀，位置很多时也不会重叠。")

st.divider()
st.caption("序列 Logo 生成器 v2 ｜ 清洗、对齐与 gap 处理方式请在方法部分注明。")

