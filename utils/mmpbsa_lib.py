# -*- coding: utf-8 -*-
"""
mmpbsa_lib.py  —  MM-PB(GB)SA 结果解析 / 统计 / 出版级绘图核心库
=================================================================
被 pages/13MMPBSA作图.py 调用, 也可独立使用(不依赖 streamlit)。

支持的输入文件
--------------
1) FINAL_RESULTS_MMPBSA.dat   —— gmx_MMPBSA / Amber MMPBSA.py 的能量汇总
   (Complex / Receptor / Ligand / Differences 四段, 每段含 Average、Std. Dev.、Std. Err.)
2) FINAL_DECOMP_MMPBSA.dat    —— 逐残基能量分解(Resid N -- RES 分块)
3) FINAL_RESULTS_MMPBSA.csv   —— 逐帧能量(用于收敛曲线 / 分布 / 相关性)
4) FINAL_DECOMP_MMPBSA.csv    —— 逐帧逐残基能量
5) 任意自制的 CSV/TSV 表格(含 Frame 与能量列即可)

模块划分
--------
1) 解析   parse_results_dat / parse_decomp_dat / parse_results_csv / parse_decomp_csv
          sniff_file_type / tidy_component
2) 统计   entity_table / decomp_summary / per_frame_stats / correlation_matrix
3) 绘图   make_energy_bar_figure / make_energy_compare_figure
          make_residue_bar_figure / make_residue_heatmap / make_residue_waterfall
          make_convergence_figure / make_correlation_heatmap
4) 导出   复用 gromacs_plot_lib 的 fig_to_bytes / safe_filename / 期刊配色 / 字体

所有绘图函数统一用 cfg(dict) 传参, 缺省值见各自的 DEFAULT_*_CFG。
"""

from __future__ import annotations

import io
import os
import re
import copy
from collections import OrderedDict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    from utils.gromacs_plot_lib import (        # 复用: 字体 / 配色 / 导出 / 风格
        PALETTES, DEFAULT_COLORS, CMAPS, JOURNAL_SIZES, EXPORT_FORMATS,
        configure_matplotlib_font, resolve_font, fig_to_bytes, safe_filename,
        cm_to_inch, get_cmap_copy, _deep_update, series_stats, significance_test,
        format_pvalue, smooth_series, _apply_axes_style, _style_figure,
        autofit_tick_labels, auto_font_size, auto_tick_step, add_figure_caption,
        wrap_two_lines)
except ImportError:                              # 允许单文件直接运行
    from gromacs_plot_lib import (
        PALETTES, DEFAULT_COLORS, CMAPS, JOURNAL_SIZES, EXPORT_FORMATS,
        configure_matplotlib_font, resolve_font, fig_to_bytes, safe_filename,
        cm_to_inch, get_cmap_copy, _deep_update, series_stats, significance_test,
        format_pvalue, smooth_series, _apply_axes_style, _style_figure,
        autofit_tick_labels, auto_font_size, auto_tick_step, add_figure_caption,
        wrap_two_lines)


# =====================================================================
# 1. 常量
# =====================================================================

#: 已知的能量项(顺序即绘图顺序)；MM-PBSA 用 EPB/ECAVITY/EDISPER, MM-GBSA 用 EGB/ESURF
TERM_ORDER = ["VDWAALS", "EEL", "EPB", "EGB", "ECAVITY", "ENPOLAR", "EDISPER", "ESURF",
              "G gas", "G solv", "DELTA G gas", "DELTA G solv", "TOTAL", "DELTA TOTAL"]

#: 能量项的中文名 + 默认颜色
TERM_META = {
    "VDWAALS":      ("范德华", "#4DBBD5"),
    "EEL":          ("静电", "#E64B35"),
    "EPB":          ("极性溶剂化 PB", "#00A087"),
    "EGB":          ("极性溶剂化 GB", "#00A087"),
    "ECAVITY":      ("空腔", "#91D1C2"),
    "ENPOLAR":      ("非极性溶剂化", "#91D1C2"),
    "EDISPER":      ("色散", "#8491B4"),
    "ESURF":        ("非极性溶剂化", "#3C5488"),
    "G gas":        ("气相总能量", "#F39B7F"),
    "G solv":       ("溶剂化总能量", "#7E6148"),
    "DELTA G gas":  ("ΔG 气相", "#F39B7F"),
    "DELTA G solv": ("ΔG 溶剂化", "#7E6148"),
    "TOTAL":        ("总能量", "#B09C85"),
    "DELTA TOTAL":  ("ΔG 结合", "#DC0000"),
}

#: 论文里通用的能量项符号(mathtext) —— 作为默认轴标签, 比长中文名短得多, 不会挤在一起
TERM_SYMBOLS = {
    "VDWAALS":      r"$\Delta E_{vdw}$",
    "EEL":          r"$\Delta E_{ele}$",
    "EPB":          r"$\Delta G_{PB}$",
    "EGB":          r"$\Delta G_{GB}$",
    "ECAVITY":      r"$\Delta G_{cav}$",
    "ENPOLAR":      r"$\Delta G_{np}$",
    "EDISPER":      r"$\Delta G_{disp}$",
    "ESURF":        r"$\Delta G_{surf}$",
    "G gas":        r"$G_{gas}$",
    "G solv":       r"$G_{solv}$",
    "DELTA G gas":  r"$\Delta G_{gas}$",
    "DELTA G solv": r"$\Delta G_{solv}$",
    "TOTAL":        r"$G_{total}$",
    "DELTA TOTAL":  r"$\Delta G_{bind}$",
}

#: 图注里用的中文全名
TERM_CAPTION = {
    "VDWAALS": "范德华作用", "EEL": "静电作用", "EPB": "极性溶剂化(PB)",
    "EGB": "极性溶剂化(GB)", "ECAVITY": "空腔项", "ENPOLAR": "非极性溶剂化",
    "EDISPER": "色散项", "ESURF": "非极性溶剂化(表面积)", "G gas": "气相总能量",
    "G solv": "溶剂化总能量", "DELTA G gas": "气相贡献", "DELTA G solv": "溶剂化贡献",
    "TOTAL": "体系总能量", "DELTA TOTAL": "结合自由能",
}

#: 参与"结合自由能组分图"的默认项(按出现顺序自动筛选)
DELTA_PREFERRED = ["VDWAALS", "EEL", "EPB", "EGB", "ECAVITY", "ENPOLAR", "EDISPER", "ESURF",
                   "DELTA G gas", "DELTA G solv", "DELTA TOTAL"]

KNOWN_ENTITIES = ["Complex", "Receptor", "Ligand", "Differences",
                  "Differences (Complex - Receptor - Ligand)",
                  "SOLVATED COMPLEX", "Differences (Complex - Receptor - Ligand)"]

_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
_ROW_RE = re.compile(r"^(?P<name>[A-Za-z][A-Za-z0-9 _\-\(\)\./]*?)\s+"
                     r"(?P<avg>" + _NUM + r")\s+(?P<std>" + _NUM + r")\s+(?P<sem>" + _NUM + r")\s*$")
_RESID_RE = re.compile(r"^\s*Resid(?:ue)?\s*[:\s]\s*(?P<num>-?\d+)\s*[-–]{1,2}\s*(?P<res>[A-Za-z0-9]{1,5})")
_DASH_RE = re.compile(r"^\s*[-=]{3,}\s*$")
_ENTITY_RE = re.compile(r"^(?P<name>[A-Za-z][A-Za-z0-9 _\-\(\)\.]*?)\s*:\s*$")


def tidy_component(name):
    """把能量项名字规范化: DELTA TOTAL / Delta-Total -> 'DELTA TOTAL'。"""
    s = re.sub(r"\s+", " ", str(name)).strip()
    s = s.replace("Δ", "DELTA ").replace("delta", "DELTA").replace("Delta", "DELTA")
    s = re.sub(r"\bTOTAL\b", "TOTAL", s, flags=re.I)
    s = re.sub(r"\b(G GAS|GGAS)\b", "G gas", s, flags=re.I)
    s = re.sub(r"\b(G SOLV|GSOLV)\b", "G solv", s, flags=re.I)
    s = re.sub(r"^DELTA\s+", "DELTA ", s)
    s = re.sub(r"[\-_]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    up = s.upper()
    for key in TERM_ORDER:
        if up == key.upper():
            return key
    return s


def sniff_file_type(name, text):
    """根据文件名 + 内容判断文件类型 -> 'results' / 'decomp' / 'csv' / 'unknown'。"""
    low = str(name or "").lower()
    head = (text or "")[:4000]
    if low.endswith(".csv") or low.endswith(".tsv") or low.endswith(".txt") and head.count(",") > head.count("\n"):
        if "decomp" in low or re.search(r"\bResid\b", head):
            return "decomp_csv" if low.endswith(".csv") else "csv"
        return "csv"
    if "decomp" in low or re.search(r"^\s*Resid(?:ue)?\s*[:\s]\s*-?\d+\s*[-–]{1,2}\s*[A-Za-z0-9]{1,5}",
                                    head, re.M):
        return "decomp"
    if re.search(r"Energy Component", head) or "Differences" in head or "GENERALIZED BORN" in head.upper():
        return "results"
    if "," in head:
        return "csv"
    return "unknown"


# =====================================================================
# 2. 解析
# =====================================================================

def _entity_name(line):
    """识别 "Complex:" / "Differences (Complex - Receptor - Ligand)" 这类段落标题。

    MMPBSA.py 的输出里 Differences 段有时带冒号有时不带, 两种都要认。
    """
    s = str(line).strip()
    if not s or s.startswith("|"):
        return None
    m = _ENTITY_RE.match(s)
    if m:
        name = m.group(1).strip()
        if name in KNOWN_ENTITIES or "Difference" in name or name in ("Complex", "Receptor", "Ligand"):
            return name
        return None
    bare = s.rstrip(":").strip()
    if bare in ("Complex", "Receptor", "Ligand", "Differences") or \
            re.match(r"^Differencess*(.*)$", bare):
        return bare
    return None


def _iter_table(lines, start):
    """从 start 行开始读取 (名称 + 三个数值) 的数据行, 返回 (rows, next_index)。"""
    rows = []
    i = start
    while i < len(lines):
        s = lines[i].strip()
        if not s or _DASH_RE.match(s):
            i += 1
            continue
        m = _ROW_RE.match(s)
        if not m:
            break
        rows.append((tidy_component(m.group("name")), float(m.group("avg")),
                     float(m.group("std")), float(m.group("sem"))))
        i += 1
    return rows, i


def parse_results_dat(text):
    """解析 FINAL_RESULTS_MMPBSA.dat。

    返回 dict:
        method  : 'GENERALIZED BORN' / 'POISSON BOLTZMANN' / '' ...
        header  : 文件头的说明行列表
        entities: OrderedDict(name -> DataFrame(index=能量项, columns=['Average','Std. Dev.','Std. Err. of Mean']))
        tidy    : 宽表 DataFrame(index=能量项, columns=[实体...], values=Average)
        tidy_sd : 同上, 值为 Std. Dev.
    """
    lines = text.splitlines()
    method = ""
    header = []
    entities = OrderedDict()
    current = None
    i = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        s = raw.strip()
        if not s:
            i += 1
            continue
        if s.upper().startswith(("GENERALIZED BORN", "POISSON BOLTZMANN", "3D-RISM", "MM/PBSA",
                                 "MM/GBSA", "ENTROPY")):
            method = s.rstrip(":").strip()
            i += 1
            continue
        if "Energy Component" in s and "Average" in s:
            rows, i = _iter_table(lines, i + 1)
            if rows:
                # 段落标题缺失/重复时的兜底: 含 DELTA 项的表格一定是 Differences 段
                is_delta = any(str(r[0]).upper().startswith("DELTA") for r in rows)
                key = current if current is not None else ("Differences" if is_delta else "Complex")
                if key in entities:
                    key = "Differences" if is_delta else (key + " (2)")
                df = pd.DataFrame([(n, a, b, c) for n, a, b, c in rows],
                                  columns=["Energy Component", "Average", "Std. Dev.",
                                           "Std. Err. of Mean"]).set_index("Energy Component")
                entities[key] = df
                current = key
            continue
        name = _entity_name(s)
        if name is not None:
            current = "Differences" if "Difference" in name else name
            i += 1
            continue
        if not entities and len(header) < 40:
            header.append(s)
        i += 1
        continue
        if not entities and len(header) < 40:
            header.append(s)
        i += 1

    tidy = _entities_to_wide(entities, value_col="Average")
    tidy_sd = _entities_to_wide(entities, value_col="Std. Dev.")
    tidy_sem = _entities_to_wide(entities, value_col="Std. Err. of Mean")
    return dict(method=method, header=header, entities=entities, tidy=tidy,
                tidy_sd=tidy_sd, tidy_sem=tidy_sem, kind="results")


def _entities_to_wide(entities, value_col="Average"):
    """把 {实体: 长表} 拼成宽表(index=能量项)。"""
    cols = OrderedDict()
    for name, df in entities.items():
        if value_col in df.columns:
            cols[name] = df[value_col]
    if not cols:
        return pd.DataFrame()
    wide = pd.DataFrame(cols)
    order = [t for t in TERM_ORDER if t in wide.index]
    rest = [t for t in wide.index if t not in order]
    return wide.loc[order + rest]


def parse_decomp_dat(text):
    """解析 FINAL_DECOMP_MMPBSA.dat (逐残基能量分解)。

    返回 dict:
        entities : OrderedDict(name -> DataFrame(index='1 TYR', columns=能量项, values=Average))
        long     : 长表 DataFrame(实体, 残基号, 残基名, 能量项, Average, Std. Dev., Std. Err.)
        tidy     : 'Differences' 段的宽表(index='1 TYR'), 若无 Differences 则取第一个实体
    """
    lines = text.splitlines()
    entities = OrderedDict()
    long_rows = []
    current = None          # 当前实体
    resid = None            # 当前残基标签
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        mr = _RESID_RE.match(s)
        if mr:
            resid = "%s %s" % (mr.group("num"), mr.group("res"))
            i += 1
            continue
        m = _ENTITY_RE.match(s)
        if m and not s.startswith("|"):
            name = m.group(1).strip()
            if name in KNOWN_ENTITIES or "Difference" in name or name in ("Complex", "Receptor", "Ligand"):
                current = "Differences" if "Difference" in name else name
                entities.setdefault(current, OrderedDict())
                resid = None
                i += 1
                continue
        if "Energy Component" in s and "Average" in s:
            rows, i = _iter_table(lines, i + 1)
            if rows and current is not None:
                label = resid if resid else "TOTAL"
                slot = entities.setdefault(current, OrderedDict())
                d = slot.setdefault(label, OrderedDict())
                for n, a, b, c in rows:
                    d[n] = (a, b, c)
                    long_rows.append(dict(entity=current, resid=label, term=n,
                                          average=a, std=b, sem=c))
            continue
        i += 1

    ent_frames = OrderedDict()
    for name, slot in entities.items():
        if not slot:
            continue
        recs = []
        for label, terms in slot.items():
            rec = OrderedDict()
            rec["Residue"] = label
            for term, (a, b, c) in terms.items():
                rec[term] = a
            recs.append(rec)
        df = pd.DataFrame(recs).set_index("Residue")
        order = [t for t in TERM_ORDER if t in df.columns]
        rest = [t for t in df.columns if t not in order]
        ent_frames[name] = df[order + rest]

    long_df = pd.DataFrame(long_rows)
    tidy = ent_frames.get("Differences")
    if tidy is None and ent_frames:
        tidy = list(ent_frames.values())[0]
    return dict(entities=ent_frames, long=long_df, tidy=tidy if tidy is not None else pd.DataFrame(),
                kind="decomp")


def parse_decomp_residue_labels(index_labels):
    """把 '12 TYR' 拆成 (残基号, 残基名)。"""
    nums, names = [], []
    for lab in index_labels:
        m = re.match(r"^\s*(-?\d+)\s*([A-Za-z0-9]{1,5})?\s*$", str(lab))
        if m:
            nums.append(int(m.group(1)))
            names.append(m.group(2) or "?")
        else:
            nums.append(len(nums) + 1)
            names.append(str(lab))
    return nums, names


def _read_csv_any(data):
    """尽量宽松地读取 CSV/TSV, 自动跳过前导说明行。"""
    if isinstance(data, bytes):
        text = data.decode("utf-8", errors="ignore")
    else:
        text = data
    sep = "\t" if (text.count("\t") > text.count(",")) else ","
    last_err = None
    # 只有"分组表头"格式才需要两行表头: 第一行必须是实体名(Complex/Receptor/Ligand/Differences)。
    # 普通单行表头的 CSV 若也按两行读, 会把第一帧的数据当成列名(曾经的真实 bug)。
    try:
        df2 = pd.read_csv(io.StringIO(text), sep=sep, header=[0, 1], engine="python",
                          skip_blank_lines=True)
        first_level = [str(c[0]).strip() for c in df2.columns]
        ent_hits = sum(1 for v in first_level
                       if re.search(r"complex|receptor|ligand|differen", v, re.I))
        if ent_hits >= 1:
            flat = []
            for col in df2.columns:
                parts = [str(p).strip() for p in col
                         if not str(p).startswith("Unnamed") and str(p).strip() not in ("", "nan")]
                flat.append(".".join(parts))
            df2.columns = flat
            df2 = df2.dropna(axis=1, how="all")
            if df2.shape[1] >= 2:
                return _normalize_csv(df2, text)
    except Exception:
        pass
    for header in (0, 1, 2, 3):
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, header=header,
                             engine="python", skip_blank_lines=True)
            df = df.dropna(axis=1, how="all")
            if df.shape[1] >= 2 and df.shape[0] >= 1:
                names = [str(c) for c in df.columns]
                if any(re.search(r"vdw|eel|total|gas|solv|frame|resid|epb|egb|esurf", n, re.I)
                       for n in names):
                    return _normalize_csv(df, text)
        except Exception as e:                    # noqa: BLE001
            last_err = e
            continue
    return None


def _normalize_csv(df, text):
    """列名标准化: 去空格、统一大小写关键字、拆出 Frame/Resid。"""
    cols = []
    for c in df.columns:
        s = str(c).strip().replace("\n", " ")
        if s.lower().startswith("unnamed"):
            s = text.splitlines()[0].split(",")[0].strip() if text else "col"
        cols.append(s)
    df = df.copy()
    df.columns = cols
    ren = {}
    for c in df.columns:
        low = c.lower()
        if low in ("frame", "frames", "#frame") or low.startswith("frame"):
            ren[c] = "Frame"
        elif low.startswith("resid") or low in ("res", "residue"):
            ren[c] = "Resid"
        else:
            ren[c] = tidy_component(c)
    df = df.rename(columns=ren)
    if "Frame" in df.columns:
        try:
            df["Frame"] = pd.to_numeric(df["Frame"], errors="coerce")
        except Exception:
            pass
    for c in df.columns:
        if c in ("Frame", "Resid"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def parse_results_csv(data):
    """解析逐帧能量 CSV -> DataFrame(含 Frame 列与各能量项列)。"""
    df = _read_csv_any(data)
    if df is None or df.empty:
        return None
    return df.dropna(axis=1, how="all")


def parse_decomp_csv(data):
    """解析逐帧逐残基 CSV -> 长表 DataFrame(Frame, Resid, 各能量项)。"""
    df = _read_csv_any(data)
    if df is None or df.empty or "Resid" not in df.columns:
        return None
    return df


# =====================================================================
# 3. 统计
# =====================================================================

def find_term_column(df, term, entity="Differences"):
    """在 DataFrame 中定位能量项列。

    兼容三种列名: 'DELTA TOTAL' / 'Differences.DELTA TOTAL' / 'Differences DELTA TOTAL'。
    """
    if df is None or df.empty:
        return None
    cols = [str(c) for c in df.columns]
    key = re.sub(r"[\s_]+", " ", str(term)).strip().upper()
    for c in cols:
        if re.sub(r"[\s_]+", " ", c).strip().upper() == key:
            return c
    def _norm(s):
        return re.sub(r"[^A-Z0-9]", "", s.upper())
    cands = [c for c in cols if _norm(c).endswith(_norm(key))]
    if not cands:
        cands = [c for c in cols if _norm(key) in _norm(c)]
    if not cands:
        return None
    if entity:
        pref = [c for c in cands if c.lower().startswith(str(entity).lower())]
        if pref:
            return pref[0]
    return cands[0]


def energy_series(df, term):
    """取出某能量项的数值序列(Series)。"""
    col = find_term_column(df, term)
    if col is None:
        raise ValueError("找不到能量项 %s" % term)
    return pd.to_numeric(df[col], errors="coerce")


def delta_terms(tidy, preferred=None):
    """从宽表里挑出"结合自由能"相关的能量项。"""
    if tidy is None or tidy.empty:
        return []
    pref = preferred or DELTA_PREFERRED
    have = [t for t in pref if t in tidy.index]
    if not have:
        have = [t for t in tidy.index]
    return have


def entity_table(res, entity="Differences"):
    """取某个实体(默认 Differences)的汇总表。"""
    ents = (res or {}).get("entities") or {}
    if entity in ents:
        return ents[entity]
    if ents:
        return list(ents.values())[0]
    return pd.DataFrame()


def per_frame_stats(df, col):
    """逐帧数据的 mean / SD / SEM / 95%CI / 块平均标准误。"""
    v = pd.to_numeric(df[col], errors="coerce").dropna().values
    st = series_stats(v)
    out = dict(st)
    out["ci95"] = 1.96 * st["sem"] if st["n"] else np.nan
    # 块平均(每块 10%)—— 轨迹帧不独立时更保守的误差估计
    if st["n"] >= 50:
        nb = 10
        blocks = np.array_split(v, nb)
        means = np.array([b.mean() for b in blocks if b.size])
        out["block_sem"] = float(np.std(means, ddof=1) / np.sqrt(len(means))) if means.size > 1 else np.nan
    else:
        out["block_sem"] = np.nan
    return out


def correlation_matrix(df, terms=None, method="pearson"):
    """逐帧能量项之间的相关矩阵。"""
    if df is None or df.empty:
        return pd.DataFrame()
    cols = [c for c in (terms or list(df.columns)) if c in df.columns and c not in ("Frame", "Resid")]
    if len(cols) < 2:
        return pd.DataFrame()
    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    sub.columns = [_short_term_name(c) for c in cols]
    sub = sub.loc[:, ~sub.columns.duplicated()]
    return sub.corr(method=method)


def _short_term_name(col):
    """'Differences.DELTA TOTAL' -> 'DELTA TOTAL'。"""
    s = str(col)
    if "." in s:
        s = s.split(".")[-1]
    return tidy_component(s)


def residue_ranking(decomp_df, term="DELTA TOTAL", top=None, by="abs"):
    """按贡献排序的残基表(用于 hot-spot 分析)。"""
    if decomp_df is None or decomp_df.empty:
        return pd.DataFrame()
    col = term if term in decomp_df.columns else decomp_df.columns[-1]
    df = decomp_df[[col]].copy()
    df.columns = ["value"]
    nums, names = parse_decomp_residue_labels(df.index)
    df["resnum"] = nums
    df["resname"] = names
    df["abs"] = df["value"].abs()
    df = df.sort_values("abs" if by == "abs" else "value", ascending=False)
    if top:
        df = df.head(int(top))
    return df.reset_index().rename(columns={"index": "Residue"})


def summarize_decomp(decomp_df, term="DELTA TOTAL"):
    """分解结果的总体统计: 残基数 / 有利残基 / 不利残基 / 总和。"""
    if decomp_df is None or decomp_df.empty or term not in decomp_df.columns:
        return {}
    v = pd.to_numeric(decomp_df[term], errors="coerce").dropna()
    return dict(n=int(v.size), total=float(v.sum()),
                n_fav=int((v < -0.5).sum()), n_unfav=int((v > 0.5).sum()),
                strongest=float(v.min()) if v.size else np.nan,
                strongest_abs=float(v.abs().max()) if v.size else np.nan)


# =====================================================================
# 4. 绘图: 结合自由能组分
# =====================================================================

_STD_GRID = dict(show=True, style=":", alpha=0.30, lw=0.8)
_STD_SPINES = dict(hide_top=True, hide_right=True, lw=1.5, tick_dir="in", minor=False, tick_len=5.0)

DEFAULT_BAR_CFG = dict(
    title="MM-PBSA binding free energy", xlabel="", ylabel="Energy (kcal/mol)",
    title_show=True, figsize=(6.8, 4.6), dpi=150,
    font="Times New Roman", font_size=12.5,
    title_size=15, label_size=13.5, tick_size=11.5, legend_size=11,
    error="sd",                       # none | sd | sem
    show_values=True, value_fmt="%.1f", value_offset_frac=0.015,
    label_lang="sym",                 # sym(符号, 推荐) | cn | en | both
    auto_layout=True, auto_font=True, auto_wrap=True, max_tick_step=12, caption=False,
    color_mode="sign",                # sign(正负着色) | term(按能量项) | fixed(单色)
    pos_color="#E64B35", neg_color="#4DBBD5", fixed_color="#4DBBD5",
    term_colors=None,
    bar_width=0.62, edge_color="black", edge_lw=0.9,
    hatch_totals=True, zero_line=True, rotate_xtick=0,
    grid=_STD_GRID, spines=_STD_SPINES,
    legend=dict(show=False, loc="best", ncol=1, frame=False, alpha=1.0),
    bg="#FFFFFF", transparent=False, panel_label=None,
    xlim=None, ylim=None, xdigits=None, ydigits=None, logx=False, logy=False,
)


def _term_label(term, lang="sym"):
    """能量项标签。lang: sym(论文符号, 默认) / cn(中文) / en(英文原名) / both(中文+英文)。"""
    meta = TERM_META.get(term)
    lang = lang or "sym"
    if lang == "sym":
        return TERM_SYMBOLS.get(term, str(term))
    if lang == "en":
        return str(term)
    if lang == "both":
        return ("%s (%s)" % (meta[0], term)) if meta else str(term)
    return meta[0] if meta else str(term)


def _apply_auto_font(cfg):
    """图幅偏小时自动缩小字号, 避免标签糊成一团。"""
    if not cfg.get("auto_font", True):
        return cfg
    base = auto_font_size(cfg.get("figsize", (6.8, 4.6)), cfg.get("font_size", 12.5),
                          min_size=cfg.get("min_font_size", 7.0), ref_width=6.0)
    k = float(base) / max(1e-6, float(cfg.get("font_size", 12.5)))
    if k < 0.995:
        cfg["font_size"] = round(float(base), 1)
        for key in ("title_size", "label_size", "tick_size", "legend_size"):
            if key in cfg:
                cfg[key] = round(float(cfg[key]) * max(k, 0.72), 1)
    return cfg


def apply_tick_layout(fig, ax, labels, cfg, axis="x", default_rotation=None):
    """按配置自动排版刻度标签(旋转 / 折行 / 抽稀), 返回 (rotation, step)。

    cfg['rotate_xtick'] 为 None 时自动选择; 指定角度则只在该角度下抽稀。
    """
    if not cfg.get("auto_layout", True):
        return None
    rot = cfg.get("rotate_xtick", None)
    if rot in ("auto", None):
        rot = default_rotation
    rots = (0, 30, 45, 60, 90) if rot in ("auto", None) else (int(rot),)
    try:
        return autofit_tick_labels(fig, ax, axis=axis, labels=labels, rotations=rots,
                                   allow_wrap=bool(cfg.get("auto_wrap", True)),
                                   max_step=int(cfg.get("max_tick_step", 12)))
    except Exception:
        return None


def ticks_caption(terms, cfg):
    """生成图注文字: 符号 -> 中文全名(仅在符号标签模式下)。"""
    if not cfg.get("caption", False) or (cfg.get("label_lang") or "sym") != "sym":
        return ""
    items = []
    for t in terms:
        cn = TERM_CAPTION.get(t) or (TERM_META.get(t, ("", ""))[0] or "")
        if cn:
            items.append("%s = %s" % (_term_label(t, "sym"), cn))
    return "; ".join(items)


def make_energy_bar_figure(values, errors=None, cfg=None):
    """结合自由能组分条形图(单体系)。

    values : OrderedDict(能量项 -> 数值)
    errors : dict(能量项 -> 误差), 与 cfg['error'] 搭配使用
    """
    cfg = _deep_update(DEFAULT_BAR_CFG, cfg or {})
    cfg = _apply_auto_font(cfg)
    terms = [t for t in (cfg.get("terms") or list(values.keys())) if t in values]
    vals = np.array([float(values[t]) for t in terms], dtype=float)
    errs = np.array([float((errors or {}).get(t, 0.0) or 0.0) for t in terms], dtype=float)
    if cfg["error"] == "none":
        errs = np.zeros_like(vals)

    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("ylabel"),
                                             cfg.get("xlabel")] + [_term_label(t, cfg.get("label_lang", "cn"))
                                                                   for t in terms],
                               cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])

    x = np.arange(len(terms))
    if cfg["color_mode"] == "term":
        tcol = cfg.get("term_colors") or {}
        colors = [tcol.get(t, TERM_META.get(t, ("", DEFAULT_COLORS[0]))[1]) for t in terms]
    elif cfg["color_mode"] == "fixed":
        colors = [cfg["fixed_color"]] * len(terms)
    else:
        colors = [cfg["pos_color"] if v > 0 else cfg["neg_color"] for v in vals]
    hatches = [""] * len(terms)
    if cfg["hatch_totals"]:
        hatches = ["//" if t in ("TOTAL", "DELTA TOTAL") else "" for t in terms]

    bars = ax.bar(x, vals, width=cfg["bar_width"], color=colors, edgecolor=cfg["edge_color"],
                  linewidth=cfg["edge_lw"], yerr=(errs if cfg["error"] != "none" else None),
                  capsize=3.5, error_kw=dict(elinewidth=1.1, ecolor="black"), zorder=3)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)

    if cfg["zero_line"]:
        ax.axhline(0, color="black", lw=1.0, zorder=2)

    if cfg["show_values"]:
        span = float(np.nanmax(np.abs(vals))) or 1.0
        off = span * float(cfg["value_offset_frac"])
        for xi, v, e in zip(x, vals, errs):
            top = v + (e if cfg["error"] != "none" else 0.0)
            ax.annotate(cfg["value_fmt"] % v, xy=(xi, top + (off if v >= 0 else -off)),
                        ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=cfg["tick_size"] - 1.5, fontweight="bold", color="#222222",
                        zorder=5)

    ax.set_xticks(x)
    lng = cfg.get("label_lang", "sym")
    labels = cfg["term_labels"] if cfg.get("term_labels") is not None \
        else [_term_label(t, lng) for t in terms]
    ax.set_xticklabels(labels)
    _apply_axes_style(ax, cfg)
    _style_figure(fig, ax, cfg)
    fig.tight_layout()
    apply_tick_layout(fig, ax, labels, cfg, default_rotation=0)
    cap = ticks_caption(terms, cfg)
    if cap:
        add_figure_caption(fig, cap, font_size=max(6.5, cfg["tick_size"] - 2.0))
    else:
        fig.tight_layout()
    return fig


def make_energy_compare_figure(datasets, terms=None, cfg=None):
    """多体系 / 多突变体 结合自由能组分对比条形图。

    datasets : [dict(name='WT', values={term: v}, errors={term: e}, color='#..'), ...]
    """
    cfg = _deep_update(DEFAULT_BAR_CFG, cfg or {})
    cfg = _deep_update(cfg, dict(show_values=False, legend=dict(show=True, loc="best", ncol=1,
                                                                frame=False, alpha=1.0)))
    cfg = _apply_auto_font(cfg)
    if not datasets:
        raise ValueError("没有可对比的数据")
    if terms is None:
        terms = [t for t in DELTA_PREFERRED if any(t in d.get("values", {}) for d in datasets)]
    if not terms:
        terms = list(datasets[0].get("values", {}).keys())

    all_labels = [d.get("name", "") for d in datasets] + \
                 [_term_label(t, cfg.get("label_lang", "cn")) for t in terms]
    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("ylabel")] + all_labels,
                               cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])

    n = len(datasets)
    x = np.arange(len(terms), dtype=float)
    bw = cfg["bar_width"] / max(1, n)
    colors = cfg.get("colors") or DEFAULT_COLORS
    for i, d in enumerate(datasets):
        vals = np.array([float(d.get("values", {}).get(t, np.nan)) for t in terms])
        errs = np.array([float(d.get("errors", {}).get(t, 0.0) or 0.0) for t in terms])
        if cfg["error"] == "none":
            errs = np.zeros_like(vals)
        ax.bar(x + (i - (n - 1) / 2.0) * bw, vals, width=bw * 0.92,
               color=d.get("color") or colors[i % len(colors)], label=d.get("name", ""),
               edgecolor=cfg["edge_color"], linewidth=cfg["edge_lw"],
               yerr=(errs if cfg["error"] != "none" else None), capsize=3.0,
               error_kw=dict(elinewidth=1.0, ecolor="black"), zorder=3)
    if cfg["zero_line"]:
        ax.axhline(0, color="black", lw=1.0, zorder=2)
    ax.set_xticks(x)
    _lbl = [_term_label(t, cfg.get("label_lang", "sym")) for t in terms]
    ax.set_xticklabels(_lbl)
    _apply_axes_style(ax, cfg)
    _style_figure(fig, ax, cfg)
    fig.tight_layout()
    apply_tick_layout(fig, ax, _lbl, cfg, default_rotation=0)
    cap = ticks_caption(terms, cfg)
    if cap:
        add_figure_caption(fig, cap, font_size=max(6.5, cfg["tick_size"] - 2.0))
    else:
        fig.tight_layout()
    return fig


DEFAULT_RESIDUE_CFG = dict(
    title="Per-residue energy decomposition", xlabel="Residue", ylabel="Energy (kcal/mol)",
    title_show=True, figsize=(9.0, 4.2), dpi=150,
    font="Times New Roman", font_size=12.0,
    title_size=14.5, label_size=12.5, tick_size=10.5, legend_size=10.5,
    mode="total",                      # total(单色柱) | stacked(按能量项堆叠)
    term="DELTA TOTAL",                # mode='total' 时使用的能量项
    stack_terms=None,                  # mode='stacked' 时堆叠的能量项
    top_n=0,                           # 0 = 全部残基; >0 只画贡献最大的 N 个
    sort_by="resnum",                  # resnum | value | abs
    threshold=None,                    # |ΔG| >= 阈值 的残基高亮
    highlight_color="#DC0000", normal_color="#8491B4",
    cumulative=False,                  # 叠加累积贡献曲线(右轴)
    annotate_hotspots=0,               # 标注贡献最大的 N 个残基名
    rotate_xtick=None,                 # None = 自动排版
    horizontal=False, bar_width=0.8, edge_color="black", edge_lw=0.6,
    auto_layout=True, auto_font=True, auto_wrap=True, max_tick_step=12, caption=False,
    label_lang="sym", tick_step=0,        # tick_step>0 时强制按该间隔显示残基标签
    grid=_STD_GRID, spines=_STD_SPINES,
    legend=dict(show=True, loc="best", ncol=1, frame=False, alpha=1.0),
    bg="#FFFFFF", transparent=False, panel_label=None,
    xlim=None, ylim=None, xdigits=None, ydigits=None, logx=False, logy=False,
)


def _prepare_residue_frame(df, cfg):
    """按配置筛选/排序残基, 返回 (labels, frame)。"""
    if df is None or df.empty:
        raise ValueError("没有可绘制的逐残基数据")
    work = df.copy()
    nums, names = parse_decomp_residue_labels(work.index)
    work["__resnum"] = nums
    work["__resname"] = names
    term = find_term_column(work, cfg.get("term", "DELTA TOTAL")) or         (work.columns[-3] if len(work.columns) > 3 else work.columns[0])
    sort_by = cfg.get("sort_by", "resnum")
    if sort_by == "resnum":
        work = work.sort_values("__resnum")
    elif sort_by in ("value", "abs"):
        key = work[term].abs() if sort_by == "abs" else work[term]
        work = work.loc[key.sort_values(ascending=(sort_by == "value")).index]
    top_n = int(cfg.get("top_n") or 0)
    if top_n > 0:
        work = work.loc[work[term].abs().sort_values(ascending=False).index].head(top_n)
        if sort_by == "resnum":
            work = work.sort_values("__resnum")
    labels = ["%d %s" % (n, r) for n, r in zip(work["__resnum"], work["__resname"])]
    return labels, work, term


def make_residue_bar_figure(df, cfg=None):
    """逐残基能量分解条形图(total 或按能量项堆叠)。"""
    cfg = _deep_update(DEFAULT_RESIDUE_CFG, cfg or {})
    cfg = _apply_auto_font(cfg)
    labels, work, term = _prepare_residue_frame(df, cfg)
    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("ylabel"),
                                             cfg.get("xlabel")] + labels,
                               cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])
    x = np.arange(len(labels), dtype=float)

    if cfg["mode"] == "stacked":
        terms = cfg.get("stack_terms") or [t for t in ["VDWAALS", "EEL", "EPB", "EGB",
                                                       "ESURF", "ENPOLAR", "ECAVITY", "EDISPER"]
                                           if t in work.columns]
        pos_base = np.zeros(len(work))
        neg_base = np.zeros(len(work))
        for t in terms:
            v = pd.to_numeric(work[t], errors="coerce").fillna(0.0).values
            base = np.where(v >= 0, pos_base, neg_base)
            ax.bar(x, v, bottom=base, width=cfg["bar_width"],
                   color=TERM_META.get(t, ("", DEFAULT_COLORS[0]))[1],
                   edgecolor=cfg["edge_color"], linewidth=cfg["edge_lw"],
                   label=_term_label(t, cfg.get("label_lang", "cn")), zorder=3)
            pos_base = pos_base + np.where(v >= 0, v, 0.0)
            neg_base = neg_base + np.where(v < 0, v, 0.0)
    else:
        v = pd.to_numeric(work[term], errors="coerce").fillna(0.0).values
        colors = [cfg["normal_color"]] * len(v)
        thr = cfg.get("threshold")
        if thr:
            colors = [cfg["highlight_color"] if abs(xx) >= float(thr) else cfg["normal_color"]
                      for xx in v]
        ax.bar(x, v, width=cfg["bar_width"], color=colors, edgecolor=cfg["edge_color"],
               linewidth=cfg["edge_lw"], zorder=3)

    ax.axhline(0, color="black", lw=1.0, zorder=2)

    if cfg.get("cumulative") and cfg["mode"] != "stacked":
        v = pd.to_numeric(work[term], errors="coerce").fillna(0.0).values
        ax2 = ax.twinx()
        ax2.plot(x, np.cumsum(v), color="#333333", lw=1.6, ls="--", zorder=4)
        ax2.set_ylabel("Cumulative (kcal/mol)", fontsize=cfg["label_size"] - 0.5,
                       fontweight="bold", color="#333333")
        ax2.tick_params(labelsize=cfg["tick_size"], colors="#333333", direction="in")

    if cfg.get("annotate_hotspots"):
        k = int(cfg["annotate_hotspots"])
        v = pd.to_numeric(work[term], errors="coerce").fillna(0.0).values
        idx = np.argsort(-np.abs(v))[:k]
        for i in idx:
            ax.annotate(labels[i], xy=(x[i], v[i]), xytext=(0, 8 if v[i] >= 0 else -14),
                        textcoords="offset points", ha="center",
                        fontsize=cfg["tick_size"] - 2, fontweight="bold", color=cfg["highlight_color"],
                        zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    _apply_axes_style(ax, cfg)
    _style_figure(fig, ax, cfg)
    fig.tight_layout()
    forced = int(cfg.get("tick_step") or 0)
    if forced > 0:                      # 用户指定间隔: 先按间隔显示, 仍然放不下再继续抽稀
        sel = list(range(0, len(labels), forced))
        sub = [labels[i] for i in sel]
        ax.set_xticks(x[sel])
        ax.set_xticklabels(sub, rotation=90, ha="center")
        fig.tight_layout()
        apply_tick_layout(fig, ax, sub, cfg, default_rotation=90)
    else:
        apply_tick_layout(fig, ax, labels, cfg, default_rotation=90)
    fig.tight_layout()
    return fig


DEFAULT_HEATMAP_CFG = dict(
    title="Residue energy decomposition", xlabel="Residue", ylabel="",
    title_show=True, figsize=(9.5, 4.2), dpi=150,
    font="Times New Roman", font_size=12.0,
    title_size=14.5, label_size=12.5, tick_size=10.5, legend_size=10.5,
    cmap="RdBu_r", center_zero=True, clim=None, top_n=0, sort_by="resnum",
    show_values=False, value_fmt="%.1f", cbar_label="Energy (kcal/mol)",
    label_lang="sym", auto_layout=True, auto_font=True, auto_wrap=True,
    max_tick_step=15, rotate_xtick=None, tick_step=0, caption=False,
    grid=dict(show=False, style=":", alpha=0.3, lw=0.8), spines=_STD_SPINES,
    legend=dict(show=False, loc="best", ncol=1, frame=False, alpha=1.0),
    bg="#FFFFFF", transparent=False, panel_label=None,
    xlim=None, ylim=None, xdigits=None, ydigits=None, logx=False, logy=False,
)


def make_residue_heatmap(df, cfg=None):
    """残基 x 能量项 热图(发散配色, 0 居中)。"""
    cfg = _deep_update(DEFAULT_HEATMAP_CFG, cfg or {})
    cfg = _apply_auto_font(cfg)
    labels, work, term = _prepare_residue_frame(df, cfg)
    terms = cfg.get("terms") or [c for c in work.columns if not str(c).startswith("__")]
    terms = [t for t in terms if t in work.columns]
    mat = work[terms].apply(pd.to_numeric, errors="coerce").fillna(0.0).T.values

    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("xlabel"),
                                             cfg.get("cbar_label")] + labels,
                               cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])
    fig.patch.set_facecolor(cfg["bg"])
    ax.set_facecolor(cfg["bg"])
    vmax = cfg.get("clim") or float(np.nanmax(np.abs(mat))) or 1.0
    im = ax.imshow(mat, aspect="auto", cmap=cfg["cmap"], vmin=-vmax, vmax=vmax,
                   interpolation="nearest")
    if cfg.get("show_values"):
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                ax.text(c, r, cfg["value_fmt"] % mat[r, c], ha="center", va="center",
                        fontsize=max(4.0, cfg["tick_size"] - 4.5), color="#222222")
    _tl = [_term_label(t, cfg.get("label_lang", "sym")) for t in terms]
    ax.set_yticks(np.arange(len(terms)))
    ax.set_yticklabels(_tl)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel(cfg["xlabel"], fontsize=cfg["label_size"], fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(cfg["cbar_label"], fontsize=cfg["label_size"] - 1, fontweight="bold")
    cb.ax.tick_params(labelsize=cfg["tick_size"] - 1)
    if cfg.get("title") and cfg.get("title_show", True):
        ax.set_title(cfg["title"], fontsize=cfg["title_size"], fontweight="bold", pad=10)
    if cfg.get("panel_label"):
        ax.text(-0.10, 1.06, str(cfg["panel_label"]), transform=ax.transAxes,
                fontsize=cfg["title_size"] + 1, fontweight="bold", va="top", ha="left")
    fig.tight_layout()
    # 刻度排版必须放在色标之后: 色标会挤占坐标轴宽度
    forced = int(cfg.get("tick_step") or 0)
    if forced > 0:
        sel = list(range(0, len(labels), forced))
        ax.set_xticks(np.arange(len(labels))[sel])
        ax.set_xticklabels([labels[i] for i in sel])
        fig.tight_layout()
        apply_tick_layout(fig, ax, [labels[i] for i in sel], cfg, axis="x", default_rotation=90)
    else:
        apply_tick_layout(fig, ax, labels, cfg, axis="x", default_rotation=90)
    apply_tick_layout(fig, ax, _tl, cfg, axis="y", default_rotation=0)
    fig.tight_layout()
    return fig


# =====================================================================
# 5. 绘图: 收敛曲线 / 相关性 / 分布
# =====================================================================

DEFAULT_CONV_CFG = dict(
    title="Energy convergence along the trajectory", xlabel="Frame", ylabel="Energy (kcal/mol)",
    title_show=True, figsize=(6.8, 4.4), dpi=150,
    font="Times New Roman", font_size=12.5,
    title_size=15, label_size=13.5, tick_size=11.5, legend_size=11,
    term="DELTA TOTAL",
    show_raw=True, raw_alpha=0.30, raw_lw=0.8, raw_color="#9ECAE1",
    running=True, running_lw=2.2, running_color="#0072B2",
    mean_line=True, band="sd", band_alpha=0.15, band_color="#4DBBD5",
    block_average=False, n_blocks=10, block_color="#D55E00",
    annotate_stats=True, stats_fmt="mean ± SD = %.2f ± %.2f",
    window=dict(start=None, end=None, shade=True, color="#888888", alpha=0.10),
    grid=_STD_GRID, spines=_STD_SPINES,
    legend=dict(show=True, loc="best", ncol=1, frame=False, alpha=1.0),
    bg="#FFFFFF", transparent=False, panel_label=None,
    xlim=None, ylim=None, xdigits=None, ydigits=None, logx=False, logy=False,
)


def make_convergence_figure(df, cfg=None):
    """能量随时间(帧)的收敛图: 原始曲线 + 累积平均 + 均值±SD 带 + 分块平均误差棒。"""
    cfg = _deep_update(DEFAULT_CONV_CFG, cfg or {})
    cfg = _apply_auto_font(cfg)
    term = cfg.get("term", "DELTA TOTAL")
    if df is None or df.empty:
        raise ValueError("没有可绘制的逐帧数据")
    col = find_term_column(df, term)
    if col is None:
        raise ValueError("缺少能量项 %s, 无法绘制收敛曲线" % term)
    if "Frame" in df.columns:
        x = pd.to_numeric(df["Frame"], errors="coerce").values
    else:
        x = np.arange(1, len(df) + 1, dtype=float)
    y = pd.to_numeric(df[col], errors="coerce").values
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if y.size < 3:
        raise ValueError("有效帧数太少, 无法绘制收敛曲线")

    win = cfg.get("window") or {}
    start, end = win.get("start"), win.get("end")
    mask = np.ones(x.shape, dtype=bool)
    if start is not None:
        mask &= (x >= float(start))
    if end is not None:
        mask &= (x <= float(end))
    if mask.sum() < 3:
        mask = np.ones(x.shape, dtype=bool)
    yw = y[mask]

    st = series_stats(yw)
    err = st["std"] if cfg["band"] == "sd" else st["sem"]

    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("xlabel"), cfg.get("ylabel")],
                               cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])
    fig.patch.set_facecolor(cfg["bg"])
    ax.set_facecolor(cfg["bg"])

    if win.get("shade") and (start is not None or end is not None):
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
        if start is not None and float(start) > lo:
            ax.axvspan(lo, float(start), color=win["color"], alpha=win["alpha"], lw=0, zorder=0)
        if end is not None and float(end) < hi:
            ax.axvspan(float(end), hi, color=win["color"], alpha=win["alpha"], lw=0, zorder=0)

    if cfg["show_raw"]:
        ax.plot(x, y, color=cfg["raw_color"], lw=cfg["raw_lw"], alpha=cfg["raw_alpha"],
                zorder=1, label="Raw")
    if cfg["mean_line"]:
        ax.axhline(st["mean"], color="#333333", ls="--", lw=1.3, zorder=3,
                   label="Mean = %.2f" % st["mean"])
        if cfg["band"] != "none" and np.isfinite(err) and err > 0:
            ax.axhspan(st["mean"] - err, st["mean"] + err, color=cfg["band_color"],
                       alpha=cfg["band_alpha"], lw=0, zorder=2)
    if cfg["running"]:
        run = np.cumsum(y) / np.arange(1, y.size + 1, dtype=float)
        ax.plot(x, run, color=cfg["running_color"], lw=cfg["running_lw"],
                zorder=4, label="Cumulative average")
    if cfg["block_average"]:
        nb = max(2, int(cfg["n_blocks"]))
        blocks = np.array_split(np.arange(y.size), nb)
        bx = np.array([np.mean(x[b]) for b in blocks if b.size])
        bm = np.array([np.mean(y[b]) for b in blocks if b.size])
        bs = np.array([np.std(y[b], ddof=1) / np.sqrt(b.size) if b.size > 1 else 0.0
                       for b in blocks if b.size])
        ax.errorbar(bx, bm, yerr=bs, fmt="o", ms=5, color=cfg["block_color"],
                    ecolor=cfg["block_color"], elinewidth=1.2, capsize=3, zorder=5,
                    label="Block mean ± SEM")

    _apply_axes_style(ax, cfg)
    _style_figure(fig, ax, cfg)
    if cfg["annotate_stats"]:
        txt = cfg["stats_fmt"] % (st["mean"], err)
        if np.isfinite(st.get("sem", np.nan)) and st["n"]:
            txt += "\nN = %d" % st["n"]
        loc = str(cfg["legend"].get("loc", "best")).lower()
        bottom = cfg["legend"].get("show") and ("upper" in loc or loc == "best")
        ax.text(0.985, 0.03 if bottom else 0.97, txt, transform=ax.transAxes,
                fontsize=cfg["legend_size"] - 0.5, ha="right",
                va="bottom" if bottom else "top", color="#222222",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#BBBBBB", alpha=0.85))
    fig.tight_layout()
    return fig


DEFAULT_CORR_CFG = dict(
    title="Correlation between energy components", xlabel="", ylabel="",
    title_show=True, figsize=(6.2, 5.4), dpi=150,
    font="Times New Roman", font_size=12.0,
    title_size=14.5, label_size=12.5, tick_size=10.5, legend_size=10.5,
    cmap="RdBu_r", show_values=True, value_fmt="%.2f", mask_upper=False,
    cbar_label="Pearson r", label_lang="sym", auto_layout=True, auto_font=True,
    auto_wrap=True, max_tick_step=12, rotate_xtick=None,
    grid=dict(show=False, style=":", alpha=0.3, lw=0.8),
    spines=dict(hide_top=True, hide_right=True, lw=1.3, tick_dir="in", minor=False, tick_len=3.0),
    legend=dict(show=False, loc="best", ncol=1, frame=False, alpha=1.0),
    bg="#FFFFFF", transparent=False, panel_label=None,
    xlim=None, ylim=None, xdigits=None, ydigits=None, logx=False, logy=False,
)


def make_correlation_heatmap(corr, cfg=None):
    """能量项相关矩阵热图(带数值标注)。"""
    if corr is None or corr.empty:
        raise ValueError("相关矩阵为空")
    cfg = _deep_update(DEFAULT_CORR_CFG, cfg or {})
    cfg = _apply_auto_font(cfg)
    labels = [_term_label(str(c), cfg.get("label_lang", "sym")) for c in corr.columns]
    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("cbar_label")] + labels,
                               cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])
    fig.patch.set_facecolor(cfg["bg"])
    ax.set_facecolor(cfg["bg"])

    mat = corr.values.astype(float)
    if cfg["mask_upper"]:
        mat = np.tril(mat)
    im = ax.imshow(mat, cmap=cfg["cmap"], vmin=-1, vmax=1, aspect="auto")
    if not cfg["mask_upper"]:
        np.fill_diagonal(mat, np.nan)
    if cfg["show_values"]:
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                if np.isfinite(mat[r, c]):
                    ax.text(c, r, cfg["value_fmt"] % mat[r, c], ha="center", va="center",
                            fontsize=max(4.5, cfg["tick_size"] - 3.5), color="#222222")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cfg["cbar_label"], fontsize=cfg["label_size"] - 1, fontweight="bold")
    cb.ax.tick_params(labelsize=cfg["tick_size"] - 1)
    if cfg.get("title") and cfg.get("title_show", True):
        ax.set_title(cfg["title"], fontsize=cfg["title_size"], fontweight="bold", pad=10)
    if cfg.get("panel_label"):
        ax.text(-0.10, 1.06, str(cfg["panel_label"]), transform=ax.transAxes,
                fontsize=cfg["title_size"] + 1, fontweight="bold", va="top", ha="left")
    fig.tight_layout()
    apply_tick_layout(fig, ax, labels, cfg, axis="x", default_rotation=45)
    apply_tick_layout(fig, ax, labels, cfg, axis="y", default_rotation=0)
    fig.tight_layout()
    return fig


# =====================================================================
# 6. 单位换算 / 汇总
# =====================================================================

UNIT_FACTORS = {"kcal/mol": 1.0, "kJ/mol": 4.184}


def convert_energy(value, src_unit="kcal/mol", dst_unit="kcal/mol"):
    """能量单位换算(kcal/mol <-> kJ/mol)。"""
    try:
        f = UNIT_FACTORS[dst_unit] / UNIT_FACTORS[src_unit]
    except KeyError:
        return value
    if value is None:
        return value
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return value * f
    if isinstance(value, dict):
        return dict((k, (v * f if isinstance(v, (int, float, np.floating)) else v))
                    for k, v in value.items())
    return value * f


def results_summary_frame(res, unit_src="kcal/mol", unit_dst="kcal/mol", terms=None):
    """把解析结果整理成论文用的汇总表: 行=能量项, 列=Complex/Receptor/Ligand/Differences。"""
    if not res or res.get("kind") != "results":
        return pd.DataFrame()
    ents = res.get("entities") or {}
    if not ents:
        return pd.DataFrame()
    rows = []
    want = terms or (delta_terms(res.get("tidy")) + ["G gas", "G solv", "TOTAL"])
    seen = []
    for t in want:
        if t not in seen:
            seen.append(t)
    for t in seen:
        rec = {"能量项": t, "中文名": TERM_META.get(t, ("", ""))[0] or t}
        for ent, df in ents.items():
            if t in df.index:
                a = float(df.loc[t, "Average"])
                sd = float(df.loc[t, "Std. Dev."]) if "Std. Dev." in df.columns else np.nan
                rec[ent] = convert_energy(a, unit_src, unit_dst)
                rec[ent + " ± SD"] = "%.2f ± %.2f" % (convert_energy(a, unit_src, unit_dst),
                                                      convert_energy(sd, unit_src, unit_dst))
            else:
                rec[ent] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)



# =====================================================================
# 7. 整体单位换算 (汇总结果 / 逐帧表 / 分解表)
# =====================================================================

def scale_results(res, factor):
    """把解析出的能量汇总整体乘一个系数(用于 kcal/mol <-> kJ/mol 换算)。"""
    if not res or abs(float(factor) - 1.0) < 1e-12:
        return res
    out = dict(res)
    out["entities"] = OrderedDict(
        (k, (df * factor) if isinstance(df, pd.DataFrame) else df)
        for k, df in (res.get("entities") or {}).items())
    for key in ("tidy", "tidy_sd", "tidy_sem"):
        if isinstance(res.get(key), pd.DataFrame):
            out[key] = res[key] * factor
    return out


def scale_decomp(dec, factor):
    """把逐残基分解表整体换算单位。"""
    if not dec or abs(float(factor) - 1.0) < 1e-12:
        return dec
    out = dict(dec)
    out["entities"] = OrderedDict(
        (k, (df * factor) if isinstance(df, pd.DataFrame) else df)
        for k, df in (dec.get("entities") or {}).items())
    if isinstance(dec.get("tidy"), pd.DataFrame):
        out["tidy"] = dec["tidy"] * factor
    lng = dec.get("long")
    if isinstance(lng, pd.DataFrame) and not lng.empty:
        lng = lng.copy()
        for c in ("average", "std", "sem"):
            if c in lng.columns:
                lng[c] = pd.to_numeric(lng[c], errors="coerce") * factor
        out["long"] = lng
    return out


def scale_frame(df, factor):
    """逐帧表整体换算单位(跳过 Frame / Resid 列)。"""
    if df is None or df.empty or abs(float(factor) - 1.0) < 1e-12:
        return df
    out = df.copy()
    for c in out.columns:
        if str(c) in ("Frame", "Resid"):
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce") * factor
    return out


# =====================================================================
# 8. 绘图: 相关性散点
# =====================================================================

DEFAULT_SCATTER_CFG = dict(
    title="", xlabel="", ylabel="", title_show=True,
    figsize=(5.4, 4.6), dpi=150,
    font="Times New Roman", font_size=12.5,
    title_size=15, label_size=13.5, tick_size=11.5, legend_size=11,
    color="#0072B2", point_size=16, alpha=0.65, edge_color="white", edge_lw=0.4,
    fit=True, fit_color="#D55E00", fit_lw=1.8, show_r=True, identity=False,
    grid=_STD_GRID, spines=_STD_SPINES,
    legend=dict(show=False, loc="best", ncol=1, frame=False, alpha=1.0),
    bg="#FFFFFF", transparent=False, panel_label=None,
    xlim=None, ylim=None, xdigits=None, ydigits=None, logx=False, logy=False,
)


def format_energy_label(unit):
    """轴标签用的能量单位写法。"""
    return "Energy (%s)" % unit if unit else "Energy"


def unit_note(unit):
    """图注/说明用的单位提示。"""
    return "单位: %s" % unit


def make_scatter_figure(x, y, cfg=None):
    """能量项之间的相关散点图(含线性拟合与 Pearson r), 常用于说明两项强耦合。"""
    cfg = _deep_update(DEFAULT_SCATTER_CFG, cfg or {})
    cfg = _apply_auto_font(cfg)
    xv = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce"), dtype=float)
    yv = np.asarray(pd.to_numeric(pd.Series(y), errors="coerce"), dtype=float)
    ok = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[ok], yv[ok]
    if xv.size < 3:
        raise ValueError("有效数据点太少, 无法做散点/相关分析")
    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("xlabel"),
                                             cfg.get("ylabel")], cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])
    fig.patch.set_facecolor(cfg["bg"])
    ax.set_facecolor(cfg["bg"])
    ax.scatter(xv, yv, s=cfg["point_size"], c=cfg["color"], alpha=cfg["alpha"],
               edgecolors=cfg["edge_color"], linewidths=cfg["edge_lw"], zorder=3)
    r = float(np.corrcoef(xv, yv)[0, 1])
    if cfg["fit"]:
        k, b = np.polyfit(xv, yv, 1)
        xs = np.linspace(float(xv.min()), float(xv.max()), 50)
        ax.plot(xs, k * xs + b, color=cfg["fit_color"], lw=cfg["fit_lw"], zorder=4)
    if cfg["identity"]:
        lo = min(float(xv.min()), float(yv.min()))
        hi = max(float(xv.max()), float(yv.max()))
        ax.plot([lo, hi], [lo, hi], ls=":", color="#888888", lw=1.2, zorder=2)
    if cfg["show_r"]:
        ax.text(0.03, 0.97, "r = %.3f\nn = %d" % (r, xv.size), transform=ax.transAxes,
                fontsize=cfg["legend_size"], va="top", ha="left", color="#222222",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.85))
    _apply_axes_style(ax, cfg)
    _style_figure(fig, ax, cfg)
    fig.tight_layout()
    return fig

