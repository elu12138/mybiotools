# -*- coding: utf-8 -*-
"""
logo_lib.py  —  序列 Logo (WebLogo) 核心库：解析 / 清洗 / 对齐 / 统计 / 绘图
=========================================================================
被 pages/03weblogo生成.py 调用, 也可独立使用(不依赖 streamlit)。

相比"直接丢给 logomaker"的做法, 这里把真正容易出错的三件事做对了:

1) **对齐**: 不再一律"截断到最短序列"。可选 保持原样 / 最短截断 / 最长补 gap /
   指定区间截取 / 去两端 gap 列 / 先剔除过短序列, 并在界面上报告每一步丢了多少数据。
2) **gap 处理**: 逐位点可选"忽略 gap 只统计真实残基"(默认)或"把 gap 当第 21 个字符",
   还可按 gap 比例过滤整列; 信息量按 Schneider 小样本校正可选。
3) **统计**: 逐位点的一致残基/频率/信息量/熵/gap 比例表, 全序列一致序列, 可直接导出。

绘图用 logomaker 渲染字母堆叠, 但矩阵由本库构建, 因此配色、坐标轴、
期刊级导出(矢量 PDF/SVG/EPS + 600 dpi TIFF)与项目里其他工具保持一致。
"""

from __future__ import annotations

import io
import os
import re
import sys
from collections import OrderedDict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    from utils.gromacs_plot_lib import (
        PALETTES, DEFAULT_COLORS, JOURNAL_SIZES, EXPORT_FORMATS, FONT_CHOICES,
        configure_matplotlib_font, resolve_font, fig_to_bytes, safe_filename,
        cm_to_inch, _deep_update, autofit_tick_labels, auto_font_size,
        add_figure_caption, _apply_axes_style, _style_figure)
except ImportError:                                   # 允许单文件运行
    from gromacs_plot_lib import (
        PALETTES, DEFAULT_COLORS, JOURNAL_SIZES, EXPORT_FORMATS, FONT_CHOICES,
        configure_matplotlib_font, resolve_font, fig_to_bytes, safe_filename,
        cm_to_inch, _deep_update, autofit_tick_labels, auto_font_size,
        add_figure_caption, _apply_axes_style, _style_figure)


# =====================================================================
# 1. 常量
# =====================================================================

ALPHABETS = {
    "protein": "ACDEFGHIKLMNPQRSTVWY",
    "dna": "ACGT",
    "rna": "ACGU",
}
#: 各字母表信息量上限 log2(K)
K_BITS = dict((k, float(np.log2(max(len(v), 2)))) for k, v in ALPHABETS.items())

ALPHABET_LABELS = {
    "protein": "蛋白质 / 多肽 (20 种氨基酸)",
    "dna": "DNA (A C G T)",
    "rna": "RNA (A C G U)",
}
#: 视为空位的字符
GAP_CHARS = set("-._~ ")
#: 模糊/非标准字符
AMBIGUOUS = {"protein": "BJOUXZ", "dna": "NRYMKSWHBVD", "rna": "NRYMKSWHBVD"}

COMPLEMENT = {"A": "T", "T": "A", "G": "C", "C": "G", "U": "A",
              "N": "N", "a": "t", "t": "a", "g": "c", "c": "g", "u": "a"}

def _gray_hex(i):
    """第 i 级灰度色值(用于黑白打印的 Logo)。"""
    v = (40 + 12 * i) % 220
    return "#%02X%02X%02X" % (v, v, v)


#: 内置配色(logomaker 具名方案 + 自建核酸方案)
LOGOMAKER_SCHEMES = ["chemistry", "hydrophobicity", "charge", "classic", "grays",
                     "skittles", "taylor", "base_pairing"]
BUILTIN_SCHEMES = OrderedDict([
    ("protein_chemistry", dict(
        label="蛋白质-化学性质 (推荐)",
        colors={"D": "#E60A0A", "E": "#E60A0A", "C": "#E6E600", "M": "#E6E600",
                "K": "#145AFF", "R": "#145AFF", "H": "#8282D2", "S": "#FA9600",
                "T": "#FA9600", "N": "#00DCDC", "Q": "#00DCDC", "G": "#EBEBEB",
                "A": "#C8C8C8", "V": "#C8C8C8", "L": "#C8C8C8", "I": "#C8C8C8",
                "P": "#DC9682", "F": "#323232", "Y": "#323232", "W": "#323232"})),
    ("protein_hydrophobicity", dict(
        label="蛋白质-疏水性",
        colors={"A": "#FF8000", "V": "#FF8000", "L": "#FF8000", "I": "#FF8000",
                "M": "#FF8000", "F": "#FF8000", "W": "#FF8000", "Y": "#FF8000",
                "G": "#00B0B0", "S": "#00B0B0", "T": "#00B0B0", "C": "#00B0B0",
                "P": "#00B0B0", "N": "#00B0B0", "Q": "#00B0B0",
                "D": "#0060FF", "E": "#0060FF", "K": "#FF0000", "R": "#FF0000",
                "H": "#FF0000"})),
    ("protein_charge", dict(
        label="蛋白质-电荷",
        colors={"D": "#FF0000", "E": "#FF0000", "K": "#0000FF", "R": "#0000FF",
                "H": "#8080FF", "C": "#00FF00", "Y": "#00FF00", "S": "#00FF00",
                "T": "#00FF00", "N": "#00FF00", "Q": "#00FF00", "G": "#808080",
                "A": "#808080", "V": "#808080", "L": "#808080", "I": "#808080",
                "P": "#808080", "F": "#808080", "M": "#808080", "W": "#808080"})),
    ("nucleotide_classic", dict(
        label="核酸-经典 (A绿 C蓝 G橙 T/U红)",
        colors={"A": "#2CA02C", "C": "#1F77B4", "G": "#FF7F0E", "T": "#D62728",
                "U": "#D62728", "N": "#7F7F7F"})),
    ("nucleotide_colorblind", dict(
        label="核酸-色盲友好 (Okabe-Ito)",
        colors={"A": "#0072B2", "C": "#009E73", "G": "#E69F00", "T": "#D55E00",
                "U": "#D55E00", "N": "#999999"})),
    ("grays", dict(
        label="灰度 (黑白打印)",
        colors=dict((c, _gray_hex(i)) for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")))),
])

#: 对齐策略
ALIGN_MODES = OrderedDict([
    ("as_is", "保持原样(要求等长)"),
    ("truncate", "统一截断到最短序列"),
    ("pad", "统一补齐到最长序列(空缺补 -)"),
    ("drop_short", "先剔除过短序列, 再截断到最短"),
    ("trim_flanks", "去掉两端 gap 列(适合已比对 MSA)"),
    ("window", "只保留指定区间 [start, end]"),
])

GAP_POLICIES = OrderedDict([
    ("exclude", "忽略 gap: 只统计该位点真实出现的残基(推荐)"),
    ("include", "把 gap 当作独立字符一起统计"),
])


# =====================================================================
# 2. 解析与清洗
# =====================================================================

def parse_fasta(text):
    """解析 FASTA 文本 -> [(名称, 序列), ...](支持多行序列)。"""
    records, name, buf = [], None, []
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None or buf:
                records.append((name or ("seq%d" % (len(records) + 1)), "".join(buf)))
            name, buf = line[1:].strip() or None, []
        else:
            buf.append(line)
    if name is not None or buf:
        records.append((name or ("seq%d" % (len(records) + 1)), "".join(buf)))
    return [(n, s) for n, s in records if s]


def parse_plain_text(text):
    """每行一条序列(容忍编号/描述, 只取其中的字母块)。"""
    out = []
    for i, raw in enumerate(str(text).splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"[\s,;\t]+", line)
        cand = None
        for p in parts:
            letters = re.sub(r"[^A-Za-z\-\.]", "", p)
            if len(letters) >= 3:
                cand = letters
                break
        if cand:
            out.append(("seq%d" % i, cand))
    return out


def parse_sequences_text(text, filename="", column=None):
    """自动识别 FASTA / 纯文本 -> [(名称, 序列), ...]。"""
    t = str(text)
    if t.lstrip().startswith(">") or re.search(r"^>", t, re.M):
        return parse_fasta(t), "FASTA"
    if "," in t.splitlines()[0] or "\t" in t.splitlines()[0]:
        try:
            sep = "\t" if t.count("\t") > t.count(",") else ","
            df = pd.read_csv(io.StringIO(t), sep=sep, engine="python")
            for col in df.columns:
                if column and str(col) == str(column):
                    best = col
                    break
            else:
                best = None
                for col in df.columns:
                    vals = df[col].dropna().astype(str)
                    if len(vals) and vals.str.len().mean() > 5:
                        best = col
                        break
                if best is None and len(df.columns):
                    best = df.columns[0]
            if best is not None:
                seqs = [str(v).strip() for v in df[best].dropna().tolist() if str(v).strip()]
                return [("seq%d" % (i + 1), s) for i, s in enumerate(seqs)], "CSV/TSV"
        except Exception:
            pass
    return parse_plain_text(t), "TXT"


def read_uploaded(filename, data, sheet=None, column=None):
    """读取上传文件 -> ([(名称, 序列)], 格式说明)。支持 xlsx / csv / tsv / fasta / txt。"""
    name = str(filename or "")
    low = name.lower()
    if low.endswith((".xlsx", ".xlsm")):
        try:
            xls = pd.ExcelFile(io.BytesIO(data))
        except Exception as e:                        # noqa: BLE001
            raise ValueError("Excel 读取失败(需要 openpyxl): %s" % e)
        sheet = sheet or xls.sheet_names[0]
        df = pd.read_excel(xls, sheet_name=sheet)
        col = column
        if col is None:
            col = _guess_seq_column(df)
        if col is None:
            raise ValueError("Excel 里找不到序列列, 请在界面上指定")
        vals = [str(v).strip() for v in df[col].dropna().tolist() if str(v).strip()]
        return [("seq%d" % (i + 1), s) for i, s in enumerate(vals)], "Excel / %s 列 %s" % (sheet, col)
    text = data.decode("utf-8", errors="ignore")
    recs, fmt = parse_sequences_text(text, name, column)
    return recs, fmt


def _guess_seq_column(df):
    """猜哪一列是序列: 优先列名含 seq/序列/peptide, 否则取平均长度最长的一列。"""
    best, best_score = None, -1.0
    for col in df.columns:
        s = str(col).lower()
        vals = df[col].dropna().astype(str)
        if not len(vals):
            continue
        letters = vals.str.replace(r"[^A-Za-z]", "", regex=True).str.len().mean()
        score = float(letters)
        if any(k in s for k in ("seq", "sequence", "peptide", "序列", "protein")):
            score += 100
        if score > best_score:
            best, best_score = col, score
    return best


def clean_sequences(records, alphabet="protein", drop_ambiguous=False, max_len=None):
    """清洗: 去空白/数字/星号, 转大写, 可选剔除含非标准字符的序列。

    返回 (records, report)
    """
    alpha = set(ALPHABETS.get(alphabet, ALPHABETS["protein"]))
    amb = set(AMBIGUOUS.get(alphabet, ""))
    out, dropped_amb, dropped_empty, n_trim = [], 0, 0, 0
    for nm, seq in records:
        s = re.sub(r"[\s\d\*\?]", "", str(seq)).upper()
        s = s.replace(".", "-").replace("_", "-").replace("~", "-")
        if not s:
            dropped_empty += 1
            continue
        unknown = set(s) - alpha - amb - {"-"}
        if unknown:
            if drop_ambiguous:
                dropped_amb += 1
                continue
            for ch in unknown:
                s = s.replace(ch, "-")            # 未知字符按空位处理
        if max_len and len(s) > int(max_len):
            s = s[:int(max_len)]
            n_trim += 1
        if s:
            out.append((nm, s))
        else:
            dropped_empty += 1
    report = dict(n_in=len(records), n_out=len(out), dropped_ambiguous=dropped_amb,
                  dropped_empty=dropped_empty, trimmed=n_trim)
    return out, report


def reverse_complement(records, alphabet="dna"):
    """反向互补(DNA/RNA)。"""
    out = []
    for nm, s in records:
        rc = "".join(COMPLEMENT.get(ch, ch) for ch in reversed(str(s)))
        out.append((nm, rc))
    return out


def alphabet_of(records, hint="protein"):
    """根据序列内容猜字母表(仅当用户没指定时用)。"""
    blob = "".join(s for _, s in records[:200]).upper()
    letters = set(re.sub(r"[^A-Z]", "", blob))
    if letters and letters <= set("ACGTU"):
        return "rna" if "U" in letters and "T" not in letters else "dna"
    return hint


# =====================================================================
# 3. 对齐
# =====================================================================

def align_records(records, mode="as_is", window=None, min_frac=0.6,
                  trim_gap_frac=0.5, max_len=None):
    """按指定策略对齐序列。

    返回 (records, report): report 里说明每一步丢掉了多少数据, 便于在界面上如实告知用户。
    """
    report = dict(mode=mode, n_in=len(records), n_out=len(records),
                  length_before=None, length_after=None, note=[])
    if not records:
        return [], report
    lengths = [len(s) for _, s in records]
    report["length_before"] = (int(np.min(lengths)), int(np.max(lengths)))
    recs = list(records)

    if mode == "drop_short":
        med = float(np.median(lengths))
        cut = max(1, int(round(min_frac * med)))
        keep = [(n, s) for n, s in recs if len(s) >= cut]
        report["note"].append("剔除短于 %d 的序列 %d 条" % (cut, len(recs) - len(keep)))
        recs = keep or recs
        mode = "truncate"

    if mode == "pad":
        L = max(len(s) for _, s in recs)
        recs = [(n, s.ljust(L, "-")) for n, s in recs]
    elif mode == "trim_flanks":
        L = max(len(s) for _, s in recs)
        mat = [s.ljust(L, "-") for _, s in recs]
        arr = np.array([list(s) for s in mat])
        is_gap = (arr == "-")
        col_gap = is_gap.mean(axis=0)
        idx = np.where(col_gap < float(trim_gap_frac))[0]
        if idx.size == 0:
            idx = np.arange(L)
        a, b = int(idx[0]), int(idx[-1]) + 1
        report["note"].append("去掉两端 gap 列: 保留第 %d-%d 位(共 %d 列)" % (a + 1, b, b - a))
        recs = [(n, s[a:b]) for n, s in recs]
    elif mode == "window" and window:
        a = max(1, int(window[0]))
        b = int(window[1])
        report["note"].append("只保留第 %d-%d 位" % (a, b))
        recs = [(n, s[a - 1:b]) for n, s in recs]
        recs = [(n, s) for n, s in recs if s]
    if mode in ("as_is", "truncate", "window", "trim_flanks", "drop_short"):
        if mode in ("truncate", "drop_short"):
            L = min(len(s) for _, s in recs)
            if max(len(s) for _, s in recs) != L:
                report["note"].append("统一截断到最短长度 %d" % L)
            recs = [(n, s[:L]) for n, s in recs]

    if max_len:
        L = int(max_len)
        recs = [(n, s[:L].ljust(L, "-")) for n, s in recs]

    if recs:
        ln = [len(s) for _, s in recs]
        report["length_after"] = (int(np.min(ln)), int(np.max(ln)))
    report["n_out"] = len(recs)
    return recs, report


# =====================================================================
# 4. 矩阵与统计
# =====================================================================

def _letters_of(alphabet):
    return list(ALPHABETS.get(alphabet, ALPHABETS["protein"]))


def position_counts(records, alphabet="protein", gap_policy="exclude"):
    """逐位点字母计数 -> (counts DataFrame, gap_frac array, n_used array)。"""
    letters = _letters_of(alphabet)
    amb = set(AMBIGUOUS.get(alphabet, ""))
    L = len(records[0][1]) if records else 0
    mat = np.zeros((L, len(letters)), dtype=float)
    gap = np.zeros(L, dtype=float)
    n_used = np.zeros(L, dtype=float)
    idx = dict((c, i) for i, c in enumerate(letters))
    for _, seq in records:
        for p, ch in enumerate(seq[:L]):
            if ch in GAP_CHARS or ch == "-":
                gap[p] += 1
                continue
            if ch in idx:
                mat[p, idx[ch]] += 1
            elif ch in amb:
                # 模糊字符按比例摊到可能的字母上(简化为: 不计数但记为有效观测)
                n_used[p] += 1
                continue
    n_used += mat.sum(axis=1)
    tot = float(len(records)) or 1.0
    cols = list(letters) + (["gap"] if gap_policy == "include" else [])
    out = pd.DataFrame(mat, columns=list(letters))
    if gap_policy == "include":
        out["gap"] = gap
    return out, (gap / tot), n_used


def build_matrix(records, alphabet="protein", y_type="information", gap_policy="exclude",
                 correction=False, drop_gap_cols=None, min_obs=None):
    """构建可以直接交给 logomaker 绘制的矩阵。

    y_type     : 'information'(默认, 信息量 bits) 或 'probability'(频率)
    gap_policy : 'exclude' 逐位点只在非 gap 序列上统计; 'include' 把 gap 当独立字符
    correction : 是否做 Schneider 小样本校正(序列少时更诚实)
    drop_gap_cols : gap 比例高于该值的位点整列丢弃(None = 不丢)
    min_obs       : 覆盖序列数(N)低于该值的位点整列丢弃(None = 不丢)。
                    补齐到最长或未比对的序列集里, 会有只被 1 条序列覆盖的位点, 它们的信息量
                    必然等于 log2(K): 单序列覆盖的列会画成整条满高色带(幽灵列), 必须滤掉。

    返回 (matrix, stats, info)
    """
    if not records:
        raise ValueError("没有可用的序列")
    if len(records) < 2:
        raise ValueError(
            "序列 Logo 至少需要 2 条序列: 只有 1 条时每个位点都算 100%% 保守, "
            "信息量恒等于 log2(K)=%.2f bits, 画出来是一条条满高色带, 没有意义。"
            % np.log2(max(len(_letters_of(alphabet)), 2)))
    counts, gap_frac, n_used = position_counts(records, alphabet, gap_policy)
    L = len(counts)
    letters = list(counts.columns)
    keep = np.ones(L, dtype=bool)
    if drop_gap_cols is not None and float(drop_gap_cols) < 1.0:
        keep &= (gap_frac <= float(drop_gap_cols))
    n_cols_low_cov = int(((n_used > 0) & (n_used < 3)).sum())
    n_cols_empty = int((n_used <= 0).sum())
    if min_obs is not None and int(min_obs) > 1:
        keep &= (n_used >= float(min_obs))
    if keep.sum() == 0:                                # 全滤掉则退回不做列过滤
        log_note = "min_obs/drop_gap_cols 过滤后没有位点剩余, 已忽略列过滤"
        keep = np.ones(L, dtype=bool)
    else:
        log_note = ""
    counts = counts.loc[keep].reset_index(drop=True)
    gap_frac = gap_frac[keep]
    n_used = n_used[keep]

    vals = counts.values.astype(float)
    N = vals.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(N[:, None] > 0, vals / np.where(N[:, None] == 0, 1, N[:, None]), 0.0)
    K = len(letters)
    if y_type == "probability":
        heights = P
        ylabel = "Probability"
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            H = -np.sum(np.where(P > 0, P * np.log2(np.where(P > 0, P, 1)), 0.0), axis=1)
        R = np.log2(max(K, 2)) - H
        if correction:
            R = R - (K - 1) / (2.0 * np.maximum(N, 1) * np.log(2))
        R = np.clip(R, 0.0, None)
        R = np.where(N > 0, R, 0.0)
        heights = P * R[:, None]
        ylabel = "Information content (bits)"
    matrix = pd.DataFrame(heights, columns=letters)
    matrix = matrix.loc[:, matrix.sum(axis=0) > 0]        # 去掉全零列
    matrix.attrs = {}
    stats = per_position_stats_from(counts, P, gap_frac, n_used, letters, y_type, correction)
    info = dict(n_seq=len(records), length=int(counts.shape[0]),
                length_original=L, alphabet=alphabet, y_type=y_type,
                gap_policy=gap_policy, correction=bool(correction),
                ylabel=ylabel, n_cols_dropped=int(L - keep.sum()),
                min_obs=(None if min_obs is None else int(min_obs)),
                n_cols_low_cov=n_cols_low_cov, n_cols_empty=n_cols_empty,
                filter_note=log_note)
    return matrix, stats, info


def per_position_stats_from(counts, P, gap_frac, n_used, letters, y_type, correction):
    """逐位点统计表。"""
    rows = []
    letters_arr = np.array(letters)
    for i in range(len(counts)):
        p = P[i]
        if p.sum() > 0:
            k = int(np.argmax(p))
            cons, freq = letters_arr[k], float(p[k])
        else:
            cons, freq = "-", 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            H = float(-np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0.0)))
        K = len(letters)
        if float(n_used[i]) <= 0:                      # 该位点没有任何观测
            H, R = 0.0, 0.0
        else:
            R = float(np.log2(max(K, 2)) - H)
            if correction:
                R = max(0.0, R - (K - 1) / (2.0 * max(n_used[i], 1) * np.log(2)))
        rows.append({"Pos": i + 1, "Consensus": cons, "Freq": round(freq, 4),
                     "N": int(round(n_used[i])), "GapFrac": round(float(gap_frac[i]), 4),
                     "Information": round(R, 4), "Entropy": round(H, 4),
                     "N_letters": int((counts.values[i] > 0).sum())})
    return pd.DataFrame(rows).set_index("Pos")


def consensus_sequence(records_or_stats, alphabet="protein", threshold=0.0):
    """一致序列。threshold>0 时, 该位点频率低于阈值则输出 x。"""
    if isinstance(records_or_stats, pd.DataFrame):
        st = records_or_stats
        out = []
        for _, r in st.iterrows():
            c = str(r["Consensus"])
            out.append(c if (c != "-" and float(r["Freq"]) >= float(threshold)) else "x")
        return "".join(out)
    counts, gap_frac, n_used = position_counts(records_or_stats, alphabet)
    seq = []
    for i in range(len(counts)):
        row = counts.values[i]
        if row.sum() <= 0:
            seq.append("-")
            continue
        k = int(np.argmax(row))
        freq = row[k] / row.sum()
        seq.append(list(counts.columns)[k] if freq >= threshold else "x")
    return "".join(seq)


def summarize(records, stats, info, alphabet="protein"):
    """给界面用的一组总体指标。"""
    gaps = float(stats["GapFrac"].mean()) if len(stats) else 0.0
    cons = consensus_sequence(stats) if len(stats) else ""
    blob = "".join(s for _, s in records).upper()
    gc = (blob.count("G") + blob.count("C")) / max(1, len(blob)) if alphabet in ("dna", "rna") else np.nan
    return dict(n_seq=len(records), length=info.get("length", len(stats)),
                mean_info=float(stats["Information"].mean()) if len(stats) else 0.0,
                conserved=int((stats["Information"] > 1.0).sum()) if len(stats) else 0,
                full_consensus=int((stats["Freq"] >= 0.999).sum()) if len(stats) else 0,
                mean_gap=gaps, consensus=cons, gc=gc,
                dropped_cols=info.get("n_cols_dropped", 0))


# =====================================================================
# 5. 绘图
# =====================================================================

DEFAULT_LOGO_CFG = dict(
    title="", xlabel="Position", ylabel="", title_show=True,
    figsize=(9.0, 3.2), dpi=150,
    font="Times New Roman", font_size=12.0,
    title_size=15.0, label_size=13.0, tick_size=11.0, legend_size=10.5,
    scheme="protein_chemistry", custom_colors=None,
    stack_order="big_on_top", vpad=0.02, vsep=0.0, alpha=1.0,
    shade_below=None, fade_below=None,
    xstart=1, tick_step=0, rotate_xtick=None, ylim=None, xlim=None,
    hide_top=True, grid=False, bg="#FFFFFF", transparent=False, panel_label=None,
    show_consensus=False, consensus_ratio=0.16, consensus_font_scale=0.85,
    auto_layout=True, auto_font=True, max_tick_step=20, caption="",
    spines=dict(hide_top=True, hide_right=True, lw=1.4, tick_dir="out",
                minor=False, tick_len=4.5),
    grid_cfg=dict(show=False, style=":", alpha=0.30, lw=0.8),
    legend=dict(show=False, loc="best", ncol=1, frame=False, alpha=1.0),
    xdigits=None, ydigits=None, logx=False, logy=False,
)


def _scheme_for_logomaker(cfg, letters):
    """返回 {字符: 颜色} 字典。

    必须把所有出现过的字符都补齐 —— logomaker 遇到方案里没有的字符会发警告
    (在本机环境下该警告路径会直接抛异常), 所以统一补成灰色。
    """
    base = None
    if cfg.get("custom_colors"):
        base = dict(cfg["custom_colors"])
    else:
        key = cfg.get("scheme") or "protein_chemistry"
        if key in BUILTIN_SCHEMES:
            base = dict(BUILTIN_SCHEMES[key]["colors"])
        elif key in LOGOMAKER_SCHEMES:
            try:
                import logomaker
                base = dict(logomaker.colors.COLOR_SCHEME_DICT.get(key) or {})
            except Exception:
                base = None
            if not base:                             # 拿不到内置表就退回自建方案
                base = dict(BUILTIN_SCHEMES["protein_chemistry"]["colors"])
        else:
            base = dict(BUILTIN_SCHEMES["protein_chemistry"]["colors"])
    for ch in letters:
        base.setdefault(ch, "#B0B0B0")
    return base


def make_logo_figure(matrix, stats=None, cfg=None, consensus=None, alphabet="protein"):
    """绘制序列 Logo(logomaker 渲染字母堆叠 + 项目统一的期刊级排版)。"""
    cfg = _deep_update(DEFAULT_LOGO_CFG, cfg or {})
    if cfg.get("auto_font", True):
        base = auto_font_size(cfg["figsize"], cfg["font_size"], min_size=7.0, ref_width=6.0)
        k = float(base) / max(1e-6, float(cfg["font_size"]))
        if k < 0.995:
            cfg["font_size"] = round(float(base), 1)
            for key in ("title_size", "label_size", "tick_size", "legend_size"):
                cfg[key] = round(float(cfg[key]) * max(k, 0.72), 1)
    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("xlabel"),
                                             cfg.get("ylabel"), cfg.get("caption")],
                               cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    cfg["grid"] = cfg.get("grid_cfg") or dict(show=False)

    try:
        import logomaker
    except Exception as e:                            # noqa: BLE001
        raise RuntimeError("需要 logomaker 才能绘制序列 Logo: %s" % e)

    L = int(matrix.shape[0])
    letters = list(matrix.columns)
    scheme = _scheme_for_logomaker(cfg, letters)
    if consensus is None and cfg.get("show_consensus") and stats is not None and len(stats):
        consensus = consensus_sequence(stats)          # 没传就自己按统计表算一个
    show_cons = bool(cfg.get("show_consensus")) and bool(consensus)
    if show_cons:
        r = float(cfg.get("consensus_ratio", 0.16))
        fig = plt.figure(figsize=cfg["figsize"], dpi=cfg["dpi"])
        gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0 - r, r], hspace=0.06)
        ax = fig.add_subplot(gs[0])
        axc = fig.add_subplot(gs[1], sharex=ax)
    else:
        fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])
        axc = None
    fig.patch.set_facecolor(cfg["bg"])
    ax.set_facecolor(cfg["bg"])

    lg_kw = dict(color_scheme=scheme,
                 stack_order=cfg.get("stack_order", "big_on_top"),
                 vpad=float(cfg.get("vpad", 0.02)),
                 vsep=float(cfg.get("vsep", 0.0)),
                 alpha=float(cfg.get("alpha", 1.0)),
                 show_spines=False)
    # logomaker 只接受 0-1 的数值: 0 表示不淡化, 所以 None 时索性不传该参数
    if cfg.get("shade_below"):
        lg_kw["shade_below"] = float(cfg["shade_below"])
    if cfg.get("fade_below"):
        lg_kw["fade_below"] = float(cfg["fade_below"])
    logo = logomaker.Logo(matrix, ax=ax, **lg_kw)
    try:
        logo.style_spines(visible=False)
        logo.style_spines(spines=["left", "bottom"],
                          visible=not bool(cfg["spines"]["hide_top"]))
    except Exception:
        pass

    ax.set_xlim(-0.5, L - 0.5)
    step = int(cfg.get("tick_step") or 0)
    if step <= 0:
        step = max(1, int(np.ceil(L / max(6.0, cfg["figsize"][0] * 7.0))))
    positions = list(range(0, L, step))
    labels = [str(p + int(cfg.get("xstart", 1))) for p in positions]
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)

    stl = dict(hide_top=cfg["spines"]["hide_top"], hide_right=cfg["spines"]["hide_right"],
               lw=cfg["spines"]["lw"], tick_dir=cfg["spines"]["tick_dir"],
               minor=False, tick_len=cfg["spines"]["tick_len"])
    cfg["spines"] = stl
    _apply_axes_style(ax, cfg)
    _style_figure(fig, ax, cfg)
    fig.tight_layout()

    if cfg.get("auto_layout", True):
        try:
            autofit_tick_labels(fig, ax, axis="x", labels=labels,
                                rotations=((int(cfg["rotate_xtick"]),) if cfg.get("rotate_xtick")
                                           else (0, 30, 45, 60, 90)),
                                allow_wrap=False, max_step=int(cfg.get("max_tick_step", 20)))
        except Exception:
            pass

    if axc is not None:
        axc.set_facecolor(cfg["bg"])
        axc.set_ylim(0, 1)
        axc.set_yticks([])
        shown = consensus if len(consensus) == L else consensus[:L]
        cstep = step if L > 60 else 1
        for i, ch in enumerate(shown):
            if i % cstep:
                continue
            axc.text(i, 0.5, ch, ha="center", va="center",
                     fontsize=cfg["tick_size"] * float(cfg.get("consensus_font_scale", 0.85)),
                     family="monospace", color="#333333")
        for sp in ("top", "right", "left"):
            axc.spines[sp].set_visible(False)
        axc.spines["bottom"].set_linewidth(cfg["spines"]["lw"])
        axc.tick_params(axis="x", length=0, labelsize=cfg["tick_size"] - 1)
        axc.set_xlabel(cfg["xlabel"], fontsize=cfg["label_size"], fontweight="bold")
        ax.set_xlabel("")

    if cfg.get("caption"):
        add_figure_caption(fig, cfg["caption"], font_size=max(6.5, cfg["tick_size"] - 2.0))
    return fig

