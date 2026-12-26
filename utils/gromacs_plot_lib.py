# -*- coding: utf-8 -*-
"""
gromacs_plot_lib.py  —  GROMACS XVG 解析 / 统计 / 出版级绘图核心库
==================================================================
被 pages/05gromacs自动作图.py 调用, 也可独立使用(不依赖 streamlit)。

模块划分
--------
1) 环境修复   repair_lxml_backend()      —— 避免 PDF/EPS 导出时进程崩溃
2) XVG 解析   parse_xvg_content()        —— 解析 @ 头(标题/轴标签/图例) + 全部数据列
               detect_file_type()        —— 改进的文件类型识别
               clean_label()             —— 改进的曲线命名逻辑
3) 数据处理   smooth_series() / series_stats() / apply_window() / build_stats_table()
4) 绘图       make_trajectory_figure() / make_distribution_figure() / make_panel_figure()
5) 自由能景观 compute_fel() / find_basins() / compute_pmf_1d()
               make_fel_figure() / make_fel_3d_matplotlib() / make_fel_3d_plotly()
6) 导出       fig_to_bytes() / safe_filename() / EXPORT_FORMATS

所有绘图函数统一用 cfg(dict) 传参, 缺省值由各自的 DEFAULT_*_CFG 提供。
"""

from __future__ import annotations

import io
import os
import re
import sys
import copy
import subprocess
import datetime as _dt

import numpy as np
import pandas as pd
from scipy.ndimage import (gaussian_filter, gaussian_filter1d, minimum_filter,
                           distance_transform_edt, label as _ndlabel)
from scipy.signal import savgol_filter
from scipy import stats as sstats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator, MaxNLocator,
                               FormatStrFormatter)


# =====================================================================
# 1. 环境修复
# =====================================================================

def repair_lxml_backend():
    """修复 PDF/EPS 导出崩溃问题。

    本机 conda 环境(DLKcat)里的 lxml 因 DLL 版本冲突, 执行 import lxml 时会直接
    触发 access violation 让 Python 进程异常退出; 而 matplotlib 的 PDF/EPS/PS 后端
    会通过 fontTools -> fontTools.misc.etree 间接导入 lxml, 于是"保存 PDF"会把整个
    Streamlit 进程一起搞崩(这种崩溃无法用 try/except 捕获)。

    处理: 先用子进程探测 lxml 是否可用; 若不可用, 就在 sys.modules 里把 lxml 置为
    None, 使 fontTools 自动回退到标准库 xml.etree.ElementTree —— 从而恢复
    PDF/EPS/PS/SVG/TIFF 全部导出能力。

    返回 'ok' / 'broken' / 'unknown'。
    """
    if "lxml.etree" in sys.modules:        # 已经成功导入过, 不要动它
        return "ok"
    status = "unknown"
    try:
        proc = subprocess.run([sys.executable, "-c", "import lxml.etree"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=30)
        status = "ok" if proc.returncode == 0 else "broken"
    except Exception:
        status = "unknown"
    if status != "ok":
        sys.modules["lxml"] = None          # -> import lxml 抛 ImportError
        sys.modules["lxml.etree"] = None
    return status


LXML_STATUS = repair_lxml_backend()


# =====================================================================
# 2. XVG 解析 / 类型识别 / 命名
# =====================================================================

#: 文件类型识别规则(自上而下, 先匹配者优先 —— 顺序很重要)
TYPE_RULES = [
    (r"rmsf|fluct|b.?factor", "rmsf"),
    (r"rmsd|rms_?dev|deviation", "rmsd"),
    (r"gyrate|gyration|radius_?of_?gyration|(^|[_\-\s])rg([_\-\s]|$)", "gyrate"),
    (r"hbond|h.?bond|hydrogen", "hbond"),
    (r"sasa|solvent_?access", "sasa"),
    (r"mindist|min_?dist|minimum_?distance", "mindist"),
    (r"numcont|ncontacts?|native_?contact|contact", "numcont"),
    (r"distance|(^|[_\-\s])dist([_\-\s]|$)", "distance"),
    (r"potential|(^|[_\-\s])epot([_\-\s]|$)|coulomb|lj_?sr", "potential"),
    (r"kinetic|(^|[_\-\s])ekin([_\-\s]|$)", "kinetic"),
    (r"total_?energy|(^|[_\-\s])etot([_\-\s]|$)|enthalpy|(^|[_\-\s])energy([_\-\s]|$)", "energy"),
    (r"temperature|(^|[_\-\s])temp([_\-\s]|$)", "temperature"),
    (r"pressure|(^|[_\-\s])pres([_\-\s]|$)", "pressure"),
    (r"density|(^|[_\-\s])dens([_\-\s]|$)", "density"),
    (r"(^|[_\-\s])box([_\-\s]|$)|volume|(^|[_\-\s])vol([_\-\s]|$)", "box"),
    (r"pca|eigen|projection|(^|[_\-\s])pc[0-9]", "pca"),
    (r"angle|dihedral|torsion|(^|[_\-\s])(phi|psi|chi)([_\-\s]|$)", "angle"),
    (r"(^|[_\-\s])msd([_\-\s]|$)|diffusion", "msd"),
    (r"cluster", "cluster"),
    (r"sham|(^|[_\-\s])fel([_\-\s]|$)|free_?energy|landscape|gibbs", "fel"),
    (r"profile|perp|sfo|thickness|(^|[_\-\s])order([_\-\s]|$)|scd", "profile"),
]
_TYPE_RULES_C = [(re.compile(p, re.I), k) for p, k in TYPE_RULES]

#: 各类型的默认标题 / 轴标签 / 是否时间轴 / 默认平滑参数
TYPE_META = {
    "rmsd":        dict(cn="RMSD",    title="RMSD 动态分析",         x="Time (ns)", y="RMSD (nm)",   time=True,  smooth=2.0),
    "rmsf":        dict(cn="RMSF",    title="RMSF 残基波动",         x="Residue ID", y="RMSF (nm)",                   time=False, smooth=1.0),
    "gyrate":      dict(cn="Rg",      title="回转半径 (Rg)",         x="Time (ns)", x_alt="Time (ns)", y="Rg (nm)",    time=True,  smooth=2.0),
    "hbond":       dict(cn="氢键",     title="氢键数量随时间变化",     x="Time (ns)", x_alt="Time (ns)", y="Number of H-bonds", time=True, smooth=2.0),
    "sasa":        dict(cn="SASA",    title="溶剂可及表面积 (SASA)",  x="Time (ns)", x_alt="Time (ns)", y="SASA (nm^2)", time=True, smooth=2.0),
    "mindist":     dict(cn="最小距离",  title="最小距离随时间变化",     x="Time (ns)", x_alt="Time (ns)", y="Min. distance (nm)", time=True, smooth=2.0),
    "distance":    dict(cn="距离",     title="距离随时间变化",        x="Time (ns)", x_alt="Time (ns)", y="Distance (nm)", time=True, smooth=2.0),
    "numcont":     dict(cn="接触数",    title="分子间接触数",         x="Time (ns)", x_alt="Time (ns)", y="Number of contacts", time=True, smooth=2.0),
    "potential":   dict(cn="势能",     title="势能随时间变化",        x="Time (ns)", x_alt="Time (ns)", y="Potential energy (kJ/mol)", time=True, smooth=2.0),
    "kinetic":     dict(cn="动能",     title="动能随时间变化",        x="Time (ns)", x_alt="Time (ns)", y="Kinetic energy (kJ/mol)", time=True, smooth=2.0),
    "energy":      dict(cn="总能量",    title="总能量随时间变化",      x="Time (ns)", x_alt="Time (ns)", y="Total energy (kJ/mol)", time=True, smooth=2.0),
    "temperature": dict(cn="温度",     title="温度随时间变化",        x="Time (ns)", x_alt="Time (ns)", y="Temperature (K)", time=True, smooth=2.0),
    "pressure":    dict(cn="压力",     title="压力随时间变化",        x="Time (ns)", x_alt="Time (ns)", y="Pressure (bar)", time=True, smooth=2.0),
    "density":     dict(cn="密度",     title="密度随时间变化",        x="Time (ns)", x_alt="Time (ns)", y="Density (kg/m^3)", time=True, smooth=2.0),
    "box":         dict(cn="盒子体积",  title="盒子体积随时间变化",     x="Time (ns)", x_alt="Time (ns)", y="Volume (nm^3)", time=True, smooth=2.0),
    "pca":         dict(cn="PCA",     title="PCA 投影随时间变化",     x="Time (ns)", x_alt="Time (ns)", y="Projection (nm)", time=True, smooth=2.0),
    "angle":       dict(cn="角度",     title="角度随时间变化",        x="Time (ns)", x_alt="Time (ns)", y="Angle (deg)", time=True, smooth=2.0),
    "msd":         dict(cn="MSD",     title="均方位移 (MSD)",        x="Time (ns)", x_alt="Time (ns)", y="MSD (nm^2)",  time=True, smooth=0.0),
    "cluster":     dict(cn="簇",       title="簇大小分布",           x="Cluster", y="Population",                    time=False, smooth=0.0),
    "fel":         dict(cn="自由能",    title="自由能地形 (FEL)",      x="Reaction coordinate 1", y="DG (kJ/mol)",     time=False, smooth=0.0),
    "profile":     dict(cn="剖面",     title="密度 / 序参数剖面",      x="Coordinate (nm)", y="Value",                time=False, smooth=2.0),
}
TYPE_META["user"] = dict(cn="自定义", title="自定义分析", x="X Axis", y="Y Axis", time=False, smooth=0.0)

#: 命名清洗: 需要从文件名里剔除的噪声词
_LABEL_NOISE = re.compile(
    r"(^|[_\-\s\.])(prod|production|md|run|traj|trajectory|final|out|output|data|result"
    r"|analysis|ana|rep|replica|copy|sim|simulation|new|test)([_\-\s\.]|$)", re.I)

_ATTR_PATTERNS = (
    (re.compile(r'^@\s+title\s+"?(.*?)"?\s*$', re.I), "title"),
    (re.compile(r'^@\s+xaxis\s+label\s+"?(.*?)"?\s*$', re.I), "xlabel"),
    (re.compile(r'^@\s+yaxis\s+label\s+"?(.*?)"?\s*$', re.I), "ylabel"),
    (re.compile(r'^@\s+s(\d+)\s+legend\s+"?(.*?)"?\s*$', re.I), "legend"),
)


def parse_xvg_content(content):
    """解析 XVG 文本 -> (DataFrame, meta)。

    DataFrame 列: X(第1列), Y(第2列), Y2(第3列), Y3(第4列) ...;
    只有 1 列数据时 X = 帧序号(1..N)。
    meta: dict(title / xlabel / ylabel / legends / ncols)。解析失败返回 (None, meta)。
    """
    meta = {"title": "", "xlabel": "", "ylabel": "", "legends": [], "ncols": 0}
    rows = []
    for raw in content.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line[0] == "@":
            for pat, key in _ATTR_PATTERNS:
                m = pat.match(line)
                if not m:
                    continue
                if key == "legend":
                    idx = int(m.group(1))
                    while len(meta["legends"]) <= idx:
                        meta["legends"].append("")
                    meta["legends"][idx] = m.group(2).strip()
                else:
                    meta[key] = m.group(1).strip()
                break
            continue
        if line[0] == "#":            # 注释行
            continue
        parts = line.split()
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            continue                  # 文本表头
        if nums:
            rows.append(nums)

    if not rows:
        return None, meta

    ncol = max(len(r) for r in rows)
    rows = [r + [np.nan] * (ncol - len(r)) for r in rows]
    arr = np.asarray(rows, dtype=float)
    meta["ncols"] = ncol

    if ncol == 1:
        df = pd.DataFrame({"X": np.arange(1.0, arr.shape[0] + 1.0), "Y": arr[:, 0]})
    else:
        cols = {"X": arr[:, 0], "Y": arr[:, 1]}
        for i in range(2, ncol):
            cols["Y%d" % i] = arr[:, i]      # Y2 = 第3列, Y3 = 第4列 ...
        df = pd.DataFrame(cols)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(how="any").reset_index(drop=True)
    if df.empty:
        return None, meta
    return df, meta


def read_xvg_file(uploaded_file):
    """读取 Streamlit 上传对象 -> (DataFrame, meta)。"""
    try:
        content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
    except Exception:
        try:
            content = uploaded_file.getvalue().decode("gbk", errors="ignore")
        except Exception:
            return None, {}
    return parse_xvg_content(content)


def detect_file_type(filename):
    """根据文件名识别分析类型(去扩展名 + 正则规则表)。"""
    name = os.path.basename(str(filename)).lower()
    name = re.sub(r"\.(xvg|dat|csv|txt|out|log|xls|xlsx|png)$", "", name)
    for pat, key in _TYPE_RULES_C:
        if pat.search(name):
            return key
    return "user"


def clean_label(filename, ftype=None, keep_case=True):
    """把文件名清洗成适合放进图例的曲线名。

    例: WT_rmsd_prod.xvg -> WT ;  apo-RMSD.xvg -> apo ; 3_gyrate_rep2.xvg -> 3 rep2
    """
    base = os.path.basename(str(filename))
    base = re.sub(r"\.(xvg|dat|csv|txt|out|log)$", "", base, flags=re.I)
    key = ftype or detect_file_type(base)
    if key and key in TYPE_META:
        words = [re.escape(key)]
        if key == "gyrate":
            words += [r"gyration", r"radius_?of_?gyration"]
        if key == "hbond":
            words += [r"h.?bonds?"]
        if key == "rmsd":
            words += [r"rms_?d", r"rms"]
        for w in words:
            base = re.sub(r"(^|[_\-\s\.])" + w + r"([_\-\s\.]|$)", "_", base, flags=re.I)
    prev = None
    while prev != base:                     # 反复剔除生产/重复等噪声词
        prev = base
        base = _LABEL_NOISE.sub("_", base)
    base = base.replace("_", " ").replace(".", " ").replace("-", " ").replace("+", " ")
    base = re.sub(r"\s+", " ", base).strip(" _-")
    if not base:
        base = TYPE_META.get(key, TYPE_META["user"])["cn"]
    return base if keep_case else base.title()


def unique_labels(labels):
    """重复标签自动加 (1)(2) 后缀。"""
    seen, out = {}, []
    for lab in labels:
        if lab in seen:
            seen[lab] += 1
            out.append("%s (%d)" % (lab, seen[lab]))
        else:
            seen[lab] = 0
            out.append(lab)
    return out


def safe_filename(title, suffix="", ext="png", prefix="", maxlen=80, stamp=True):
    """生成安全导出文件名(保留中文, 去非法字符, 可选时间戳)。"""
    t = str(title or "figure")
    t = re.sub(r"[\\/:*?\"<>|\r\n\t]+", "_", t)
    t = re.sub(r"[$\\{}^]+", "", t)                 # 清理 LaTeX 残留
    t = re.sub(r"\s+", "_", t.strip())
    if len(t) > maxlen:
        t = t[:maxlen].rstrip("_")
    parts = [p for p in (prefix, t, suffix) if p]
    name = "_".join(parts)
    if stamp:
        name += "_" + _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return "%s.%s" % (name, str(ext).lstrip("."))


def suggest_title(meta, ftype, filename=""):
    """从 XVG 头信息 / 类型默认值推断标题。"""
    t = ((meta or {}).get("title") or "").strip().strip('"')
    if t and not re.search(r"^gmx\s", t, re.I):
        return t
    return TYPE_META.get(ftype, TYPE_META["user"])["title"]


def suggest_axis_labels(meta, ftype, convert_ps_to_ns=True):
    """推断 X/Y 轴标签, 并按需把 ps 换算成 ns。"""
    base = TYPE_META.get(ftype, TYPE_META["user"])
    xl = ((meta or {}).get("xlabel") or "").strip().strip('"') or base["x"]
    yl = ((meta or {}).get("ylabel") or "").strip().strip('"') or base["y"]
    if convert_ps_to_ns and re.search(r"\bps\b|\(ps\)", xl, re.I):
        xl = re.sub(r"ps", "ns", xl)
    return xl, yl


def needs_ps_conversion(meta, ftype):
    """默认是否需要把 X 轴 ps -> ns。"""
    xl = ((meta or {}).get("xlabel") or "")
    if re.search(r"\bps\b|\(ps\)", xl, re.I):
        return True
    return bool(TYPE_META.get(ftype, TYPE_META["user"]).get("time"))


def contains_cjk(text):
    """是否含中文/日韩字符(字体兼容性提示用)。"""
    return bool(re.search(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]", str(text or "")))


# =====================================================================
# 3. 数据处理 / 统计
# =====================================================================

def auto_range(values, pad=0.02):
    """根据数据自动给出坐标范围。"""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (0.0, 1.0)
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return (lo - 0.5, hi + 0.5)
    d = (hi - lo) * pad
    return (lo - d, hi + d)


def smooth_series(y, method="gaussian", sigma=2.0, window=51, polyorder=2):
    """平滑曲线。

    method: 'none' | 'gaussian'(高斯滤波) | 'moving'(滑动平均) | 'savgol'(S-G 滤波)
    """
    y = np.asarray(y, dtype=float)
    if method in (None, "none", "None") or y.size < 3:
        return y.copy()
    if method == "gaussian":
        s = float(sigma)
        return gaussian_filter1d(y, sigma=s, mode="nearest") if s > 0 else y.copy()
    if method == "moving":
        w = int(max(1, int(window)))
        if w <= 1:
            return y.copy()
        w = min(w, y.size)
        pad = w // 2
        ypad = np.pad(y, pad, mode="edge")
        kern = np.ones(w, dtype=float) / float(w)
        sm = np.convolve(ypad, kern, mode="same")
        return sm[pad:pad + y.size]
    if method == "savgol":
        w = int(max(3, int(window)))
        if w % 2 == 0:
            w += 1
        if w > y.size:
            w = y.size if y.size % 2 == 1 else max(3, y.size - 1)
        if w <= int(polyorder):
            return y.copy()
        return savgol_filter(y, window_length=w, polyorder=int(polyorder), mode="interp")
    return y.copy()


def running_mean(y):
    """累积平均(收敛性检查用): 第 i 个点 = 前 i 个点的均值。"""
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return y.copy()
    return np.cumsum(y) / np.arange(1, y.size + 1, dtype=float)


def window_dt(x):
    """估算相邻帧间隔(用于把滑动平均窗口换算成 ns)。"""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return None
    d = np.diff(x)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None
    dt = float(np.median(d))
    return dt if dt > 0 else None


def apply_window(x, y, window=None):
    """按分析窗口 [start, end] 截取数据; window 为空则返回全量。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not window:
        return x, y
    start, end = window.get("start"), window.get("end")
    m = np.ones(x.shape, dtype=bool)
    if start is not None:
        m &= (x >= float(start))
    if end is not None:
        m &= (x <= float(end))
    if m.sum() < 2:
        return x, y
    return x[m], y[m]


def series_stats(y):
    """单条曲线的描述统计。"""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    n = int(y.size)
    if n == 0:
        return dict(n=0, mean=np.nan, std=np.nan, sem=np.nan, median=np.nan,
                    min=np.nan, max=np.nan, q1=np.nan, q3=np.nan)
    sd = float(np.std(y, ddof=1)) if n > 1 else 0.0
    return dict(n=n, mean=float(np.mean(y)), std=sd,
                sem=(sd / np.sqrt(n)) if n > 1 else 0.0,
                median=float(np.median(y)), min=float(np.min(y)), max=float(np.max(y)),
                q1=float(np.percentile(y, 25)), q3=float(np.percentile(y, 75)))


def format_mean_pm(y, digits=3, kind="sd", unit=""):
    """把统计量格式化成论文常见的 mean +- SD 写法。"""
    st = series_stats(y)
    if st["n"] == 0:
        return "n/a"
    err = st["std"] if kind == "sd" else st["sem"]
    txt = ("%.{0}f +- %.{0}f".format(digits) % (st["mean"], err))
    return txt + ((" " + unit) if unit else "")


def build_stats_table(entries, digits=4):
    """entries: [(label, y_array, ftype), ...] -> DataFrame(论文统计表)。"""
    rows = []
    for item in entries:
        label, y = item[0], item[1]
        ftype = item[2] if len(item) > 2 else "user"
        st = series_stats(y)
        rows.append({
            "曲线": label,
            "类型": TYPE_META.get(ftype, TYPE_META["user"])["cn"],
            "帧数 N": st["n"],
            "均值 Mean": round(st["mean"], digits) if st["n"] else np.nan,
            "标准差 SD": round(st["std"], digits) if st["n"] else np.nan,
            "标准误 SEM": round(st["sem"], digits) if st["n"] else np.nan,
            "中位数": round(st["median"], digits) if st["n"] else np.nan,
            "最小值": round(st["min"], digits) if st["n"] else np.nan,
            "最大值": round(st["max"], digits) if st["n"] else np.nan,
            "Q1": round(st["q1"], digits) if st["n"] else np.nan,
            "Q3": round(st["q3"], digits) if st["n"] else np.nan,
            "Mean +- SD": format_mean_pm(y, 3) if st["n"] else "n/a",
        })
    return pd.DataFrame(rows)


def format_pvalue_stars(p):
    """p 值 -> 显著性星号。"""
    if p is None or not np.isfinite(p):
        return "n.s."
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def format_pvalue(p):
    """p 值 -> 论文常用写法。"""
    if p is None or not np.isfinite(p):
        return "n.s."
    if p < 1e-4:
        return "p < 0.0001"
    if p < 0.001:
        return "p < 0.001"
    return "p = %.3f" % p


def significance_test(a, b, method="auto"):
    """两组数据差异检验 -> (p, 星号, 方法名)。

    method: 'auto' | 'welch' | 'student' | 'mannwhitney'
    auto: 两组均近似正态(>=8 个样本且 normaltest p>0.05)用 Welch t 检验, 否则用
    Mann-Whitney U 非参数检验。
    """
    a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
    b = np.asarray(b, dtype=float); b = b[np.isfinite(b)]
    if a.size < 3 or b.size < 3:
        return np.nan, "n.s.", "样本不足"
    use = method
    try:
        if method == "auto":
            normal = (a.size >= 8) and (b.size >= 8)
            if normal:
                try:
                    if sstats.normaltest(a).pvalue < 0.05 or sstats.normaltest(b).pvalue < 0.05:
                        normal = False
                except Exception:
                    normal = False
            use = "welch" if normal else "mannwhitney"
        if use == "welch":
            p = float(sstats.ttest_ind(a, b, equal_var=False).pvalue)
            name = "Welch t-test"
        elif use == "student":
            p = float(sstats.ttest_ind(a, b, equal_var=True).pvalue)
            name = "Student t-test"
        else:
            p = float(sstats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
            name = "Mann-Whitney U"
    except Exception:
        return np.nan, "n.s.", "检验失败"
    return p, format_pvalue_stars(p), name


# =====================================================================
# 4. 字体 / 配色 / 导出
# =====================================================================

#: 可选字体
FONT_CHOICES = ["Times New Roman", "Arial", "Helvetica", "Calibri", "Cambria",
                "SimSun (宋体)", "SimHei (黑体)", "Microsoft YaHei (微软雅黑)",
                "KaiTi (楷体)", "DejaVu Sans", "Liberation Serif"]
_SERIF = {"Times New Roman", "Cambria", "SimSun", "KaiTi", "Liberation Serif"}
_CJK_FALLBACK = ["SimSun", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
#: 同时含中英文字形的字体(中英混排时推荐)
MIXED_FONTS = ["SimSun (宋体)", "SimHei (黑体)", "Microsoft YaHei (微软雅黑)", "KaiTi (楷体)"]


def font_family_name(font_choice):
    """'SimSun (宋体)' -> 'SimSun'。"""
    return re.sub(r"\s*\(.*\)\s*$", "", str(font_choice or "")).strip()


def resolve_font(font_choice, texts=None, auto_cjk=True):
    """中英混排字体兜底。

    matplotlib 3.5 没有多字体回退, 用 Times New Roman 画中文会变成方框(豆腐块)。
    这里检测待绘制文本是否含中文: 若含中文而所选字体是纯西文字体, 自动换成
    SimSun(衬线) / 微软雅黑(无衬线), 保证中文正常显示。
    """
    fam = font_family_name(font_choice)
    if not auto_cjk:
        return font_choice
    if fam in ("SimSun", "SimHei", "Microsoft YaHei", "KaiTi"):
        return font_choice
    blob = " ".join([str(t) for t in (texts or []) if t])
    if contains_cjk(blob):
        return "SimSun (宋体)" if fam in _SERIF else "Microsoft YaHei (微软雅黑)"
    return font_choice


def configure_matplotlib_font(font_choice="Times New Roman", base_size=12, math_font=None):
    """统一配置期刊级字体。

    * pdf/ps fonttype = 42 (TrueType 嵌入 -> 投稿要求的"可编辑矢量文字")
    * svg fonttype = none (文字保持可编辑)
    * axes.unicode_minus = False (负号用 ASCII, 避免缺字形方框)

    注意: matplotlib 3.5 不支持多字体自动回退, 中英混排请选 SimSun/SimHei/微软雅黑;
    纯英文论文推荐 Times New Roman / Arial。
    """
    fam = font_family_name(font_choice)
    is_serif = fam in _SERIF
    serif_list = [fam] + [f for f in _CJK_FALLBACK if f != fam]
    sans_list = [fam] + [f for f in ["SimHei", "Microsoft YaHei", "Arial", "DejaVu Sans"] if f != fam]
    if math_font is None:
        math_font = "stix" if is_serif else "dejavusans"
    plt.rcParams.update({
        "font.family": "serif" if is_serif else "sans-serif",
        "font.serif": serif_list,
        "font.sans-serif": sans_list,
        "font.size": float(base_size),
        "axes.unicode_minus": False,
        "mathtext.fontset": math_font,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 1.2,
        "savefig.bbox": "tight",
        "figure.autolayout": False,
    })
    return fam


#: 配色方案(前 4 组色盲友好, 后 5 组期刊常用)
PALETTES = {
    "Okabe-Ito (色盲友好)": ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442",
                             "#0072B2", "#D55E00", "#CC79A7", "#999999", "#117733"],
    "Wong 8 色 (色盲友好)": ["#000000", "#E69F00", "#56B4E9", "#009E73",
                             "#F0E442", "#0072B2", "#D55E00", "#CC79A7"],
    "Paul Tol Bright (色盲友好)": ["#4477AA", "#EE6677", "#228833", "#CCBB44",
                                   "#66CCEE", "#AA3377", "#BBBBBB"],
    "Paul Tol Muted (色盲友好)": ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933",
                                  "#DDCC77", "#CC6677", "#882255", "#AA4499"],
    "Nature / NPG": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F",
                     "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85"],
    "Science / AAAS": ["#3B4992", "#EE0000", "#008B45", "#631879", "#008280",
                       "#BB0021", "#5F559B", "#A20056", "#808180", "#1B1919"],
    "Lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F",
               "#FDAF91", "#AD002A", "#ADB6B6", "#1B1919"],
    "JAMA": ["#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97", "#6A6599", "#80796B"],
    "经典亮色": ["#FF0000", "#0000FF", "#00AA00", "#FFA500", "#800080",
                 "#00CCCC", "#FF00FF", "#A52A2A", "#008080", "#808000"],
    "灰度 (黑白打印)": ["#000000", "#4D4D4D", "#737373", "#999999", "#B3B3B3",
                        "#CCCCCC", "#666666", "#8C8C8C"],
}

DEFAULT_COLORS = PALETTES["Okabe-Ito (色盲友好)"]

#: FEL 连续色标
CMAPS = ["turbo", "jet", "viridis", "plasma", "inferno", "magma", "cividis",
         "coolwarm", "Spectral_r", "RdYlBu_r", "rainbow", "nipy_spectral", "YlGnBu"]

#: 期刊图幅预设 (宽, 高) cm
JOURNAL_SIZES = {
    "单栏 8.5 x 6.5 cm": (8.5, 6.5),
    "单栏 8.5 x 8.5 cm": (8.5, 8.5),
    "1.5 栏 12 x 8 cm": (12.0, 8.0),
    "双栏 17.5 x 10 cm": (17.5, 10.0),
    "双栏 17.5 x 13 cm": (17.5, 13.0),
    "方图 12 x 12 cm": (12.0, 12.0),
    "自定义": None,
}

#: 支持的导出格式
EXPORT_FORMATS = {
    "png": ("PNG (位图, 最常用)", "image/png"),
    "pdf": ("PDF (矢量, 期刊首选)", "application/pdf"),
    "svg": ("SVG (矢量, 文字可编辑)", "image/svg+xml"),
    "eps": ("EPS (矢量, 传统期刊)", "application/postscript"),
    "tif": ("TIFF (600 dpi 位图)", "image/tiff"),
}


def cm_to_inch(*cm):
    """厘米 -> 英寸。"""
    out = tuple(float(c) / 2.54 for c in cm)
    return out[0] if len(out) == 1 else out


def fig_to_bytes(fig, fmt="png", dpi=300, transparent=False):
    """把 matplotlib 图导出为字节流。fmt: png/pdf/svg/eps/ps/tif。"""
    fmt = str(fmt).lower()
    buf = io.BytesIO()
    kw = {}
    if fmt in ("tif", "tiff"):
        fmt = "tiff"
        kw["pil_kwargs"] = {"compression": "tiff_lzw"}
    fig.savefig(buf, format=fmt, dpi=int(dpi), bbox_inches="tight",
                transparent=bool(transparent), **kw)
    return buf.getvalue()


def cmap_to_plotly(cmap_name, n=32):
    """matplotlib 色标 -> plotly colorscale(保证 2D/3D 配色一致)。"""
    cmap = plt.get_cmap(cmap_name)
    return [[i / float(n - 1), mcolors.to_hex(cmap(i / float(n - 1)))] for i in range(n)]


def get_cmap_copy(cmap_name):
    """返回色标副本(可安全 set_bad, 不污染全局)。"""
    cmap = plt.get_cmap(cmap_name)
    try:
        return cmap.copy()
    except Exception:
        return cmap


def _deep_update(base, upd):
    """递归合并字典。"""
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


# =====================================================================
# 5. 轨迹类图形 (RMSD / Rg / RMSF / H-bond ...)
# =====================================================================

DEFAULT_TRAJ_CFG = dict(
    title="", xlabel="", ylabel="", title_show=True,
    figsize=(6.8, 4.4), dpi=150,
    font="Times New Roman", font_size=12.5,
    title_size=15, label_size=13.5, tick_size=11.5, legend_size=11.5,
    line_width=2.0, line_alpha=0.95,
    colors=None,
    smooth=dict(enable=False, method="gaussian", sigma=2.0, window=51,
                polyorder=2, show_raw=True, raw_alpha=0.30),
    mean=dict(show=False, kind="mean", band="none", annotate=True, lw=1.4, ls="--",
              color="#333333", use_curve_color=True, alpha=0.95, cross_replica=False,
              cross_label="Mean ± SD"),
    window=dict(start=None, end=None, shade=True, color="#888888", alpha=0.10),
    grid=dict(show=True, style=":", alpha=0.35, lw=0.8),
    spines=dict(hide_top=True, hide_right=True, lw=1.5, tick_dir="in",
                minor=True, tick_len=5.0),
    legend=dict(show=True, loc="best", ncol=1, frame=False, alpha=1.0),
    xlim=None, ylim=None, logx=False, logy=False, xdigits=None, ydigits=None,
    bg="#FFFFFF", transparent=False, panel_label=None,
    fill_zero=False,
)


def _apply_axes_style(ax, cfg):
    """统一刻度 / 边框 / 网格样式(期刊风格)。"""
    sp = cfg["spines"]
    ax.tick_params(axis="both", which="major", direction=sp["tick_dir"],
                   length=sp["tick_len"], width=sp["lw"],
                   labelsize=cfg["tick_size"], top=False, right=False)
    if sp["minor"]:
        ax.minorticks_on()
        ax.tick_params(axis="both", which="minor", direction=sp["tick_dir"],
                       length=sp["tick_len"] * 0.55, width=sp["lw"] * 0.8, top=False, right=False)
    for name, spine in ax.spines.items():
        spine.set_linewidth(sp["lw"])
    ax.spines["top"].set_visible(not sp["hide_top"])
    ax.spines["right"].set_visible(not sp["hide_right"])
    if cfg["grid"]["show"]:
        ax.grid(True, linestyle=cfg["grid"]["style"], alpha=cfg["grid"]["alpha"],
                linewidth=cfg["grid"]["lw"], zorder=0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    if cfg.get("xdigits") is not None:
        ax.xaxis.set_major_formatter(FormatStrFormatter("%%.%df" % int(cfg["xdigits"])))
    if cfg.get("ydigits") is not None:
        ax.yaxis.set_major_formatter(FormatStrFormatter("%%.%df" % int(cfg["ydigits"])))
    if cfg.get("xlim"):
        ax.set_xlim(*cfg["xlim"])
    if cfg.get("ylim"):
        ax.set_ylim(*cfg["ylim"])
    if cfg.get("logx"):
        ax.set_xscale("log")
    if cfg.get("logy"):
        ax.set_yscale("log")


def _style_figure(fig, ax, cfg):
    """底色 + 标题/轴标签 + 图例。"""
    fig.patch.set_facecolor(cfg["bg"])
    ax.set_facecolor(cfg["bg"])
    if cfg.get("title") and cfg.get("title_show", True):
        ax.set_title(cfg["title"], fontsize=cfg["title_size"], fontweight="bold", pad=12)
    if cfg.get("xlabel"):
        ax.set_xlabel(cfg["xlabel"], fontsize=cfg["label_size"], fontweight="bold", labelpad=6)
    if cfg.get("ylabel"):
        ax.set_ylabel(cfg["ylabel"], fontsize=cfg["label_size"], fontweight="bold", labelpad=6)
    lg = cfg["legend"]
    if lg["show"]:
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(fontsize=cfg["legend_size"], loc=lg["loc"], ncol=lg["ncol"],
                      frameon=lg["frame"], framealpha=lg["alpha"], fancybox=False,
                      edgecolor="black", borderpad=0.5, handlelength=2.2)
    if cfg.get("panel_label"):
        ax.text(-0.13, 1.06, str(cfg["panel_label"]), transform=ax.transAxes,
                fontsize=cfg["title_size"] + 1, fontweight="bold",
                va="top", ha="left", color="black")


def _mean_and_error(y, kind="mean", band="none"):
    """返回 (中心值, 误差半宽)。"""
    st = series_stats(y)
    if st["n"] == 0:
        return np.nan, np.nan
    center = st["median"] if kind == "median" else st["mean"]
    if band == "sd":
        err = st["std"]
    elif band == "sem":
        err = st["sem"]
    else:
        err = 0.0
    return center, err


def _cross_replica_stats(series):
    """把多条曲线插值到公共 X 网格, 求跨重复体系的 mean / SD。"""
    xs = [np.asarray(s["x"], dtype=float) for s in series]
    lo = max(float(x.min()) for x in xs)
    hi = min(float(x.max()) for x in xs)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None
    grid = xs[0][(xs[0] >= lo) & (xs[0] <= hi)]
    if grid.size < 3:
        grid = np.linspace(lo, hi, 200)
    stack = np.vstack([np.interp(grid, x, np.asarray(s["y"], dtype=float)) for x, s in zip(xs, series)])
    m = stack.mean(axis=0)
    sd = stack.std(axis=0, ddof=1) if stack.shape[0] > 1 else np.zeros_like(m)
    return grid, m, sd


def make_trajectory_figure(series, cfg=None):
    """轨迹类曲线图(含平滑开关 / 均值线 / 误差带 / 跨重复带 / 分析窗口)。

    series: [dict(label, x, y, color?, lw?, ls?, alpha?), ...]
    cfg:    见 DEFAULT_TRAJ_CFG, 用 _deep_update 合并
    """
    cfg = _deep_update(DEFAULT_TRAJ_CFG, cfg or {})
    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("xlabel"), cfg.get("ylabel")]
                               + [s.get("label") for s in series], cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])

    colors = list(cfg["colors"]) if cfg.get("colors") else list(DEFAULT_COLORS)
    sm = cfg["smooth"]
    mn = cfg["mean"]
    win = cfg["window"]
    prepared = []

    for i, s in enumerate(series):
        x = np.asarray(s["x"], dtype=float)
        y = np.asarray(s["y"], dtype=float)
        color = s.get("color") or colors[i % len(colors)]
        lw = float(s.get("lw", cfg["line_width"]))
        ls = s.get("ls", "-")
        alpha = float(s.get("alpha", cfg["line_alpha"]))

        if sm["enable"]:
            kw = dict(method=sm["method"], sigma=sm["sigma"], window=sm["window"],
                      polyorder=sm["polyorder"])
            y_sm = smooth_series(y, **kw)
            if sm.get("show_raw", True):
                ax.plot(x, y, color=color, lw=max(lw * 0.55, 0.5), alpha=sm["raw_alpha"],
                        zorder=1, solid_capstyle="round")
        else:
            y_sm = y

        ax.plot(x, y_sm, color=color, lw=lw, ls=ls, alpha=alpha,
                label=s["label"], zorder=3, solid_capstyle="round")
        prepared.append((s["label"], x, y, color))

        # ---- 单曲线均值 / 中位数线(可开关) ----
        if mn["show"]:
            xw, yw = apply_window(x, y, win)
            center, err = _mean_and_error(yw, mn["kind"], mn["band"])
            if np.isfinite(center):
                mcolor = color if mn["use_curve_color"] else mn["color"]
                ax.axhline(center, color=mcolor, ls=mn["ls"], lw=mn["lw"],
                           alpha=mn["alpha"], zorder=2)
                if mn["band"] != "none" and np.isfinite(err) and err > 0:
                    ax.axhspan(center - err, center + err, color=mcolor,
                               alpha=0.13, lw=0, zorder=1)

    # ---- 跨重复体系 均值 ± SD 带 ----
    if mn["cross_replica"] and len(series) > 1:
        cr = _cross_replica_stats(series)
        if cr is not None:
            grid, m, sd = cr
            ccolor = mn["color"]
            ax.fill_between(grid, m - sd, m + sd, color=ccolor, alpha=0.16, lw=0,
                            zorder=4, label="%s (n=%d)" % (mn["cross_label"], len(series)))
            ax.plot(grid, m, color=ccolor, lw=mn["lw"] + 0.4, zorder=5)

    # ---- 分析窗口外区域阴影 ----
    if win.get("shade") and (win.get("start") is not None or win.get("end") is not None):
        allx = np.concatenate([np.asarray(s["x"], dtype=float) for s in series])
        lo, hi = float(np.nanmin(allx)), float(np.nanmax(allx))
        if win.get("start") is not None and float(win["start"]) > lo:
            ax.axvspan(lo, float(win["start"]), color=win["color"], alpha=win["alpha"], lw=0)
        if win.get("end") is not None and float(win["end"]) < hi:
            ax.axvspan(float(win["end"]), hi, color=win["color"], alpha=win["alpha"], lw=0)

    if cfg.get("fill_zero"):
        for i, s in enumerate(series):
            color = s.get("color") or colors[i % len(colors)]
            ax.fill_between(np.asarray(s["x"], dtype=float), 0,
                            np.asarray(s["y"], dtype=float), color=color, alpha=0.15, lw=0)

    _apply_axes_style(ax, cfg)
    _style_figure(fig, ax, cfg)

    # ---- 均值 ± SD 数值标注 ----
    if mn["show"] and mn["annotate"] and mn["band"] != "none":
        lines_txt = []
        for label, x, y, color in prepared:
            xw, yw = apply_window(x, y, win)
            center, err = _mean_and_error(yw, mn["kind"], mn["band"])
            if np.isfinite(center):
                lines_txt.append("%s: %.3f ± %.3f" % (label, center, err))
        if lines_txt:
            # 统计标注放在与图例相反的一角, 避免两者重叠
            loc_l = str(cfg["legend"]["loc"]).lower()
            bottom = bool(cfg["legend"]["show"]) and ("upper" in loc_l or loc_l == "best")
            ax.text(0.985, 0.03 if bottom else 0.97, "\n".join(lines_txt),
                    transform=ax.transAxes, fontsize=cfg["legend_size"] - 0.5,
                    va="bottom" if bottom else "top", ha="right", color="#222222",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#BBBBBB", alpha=0.85))

    fig.tight_layout()
    return fig


# =====================================================================
# 6. 分布图 (小提琴 / 箱线 / 直方图 / KDE) 与多面板组合图
# =====================================================================

DEFAULT_DIST_CFG = dict(
    title="", xlabel="", ylabel="", title_show=True,
    kind="violin",                     # violin | box | box+strip | hist | kde
    figsize=(5.8, 4.4), dpi=150,
    font="Times New Roman", font_size=12.5,
    title_size=15, label_size=13.5, tick_size=11.5, legend_size=11,
    colors=None, show_mean=True, show_median=False, show_points=False,
    point_size=3.0, box_width=0.55, violin_width=0.75, hist_bins=30, bandwidth=None,
    mean_color="#D55E00", error_kind="sd",
    sig=dict(enable=False, method="auto", mode="first_vs_all", lw=1.2),
    grid=dict(show=True, style=":", alpha=0.30, lw=0.8),
    spines=dict(hide_top=True, hide_right=True, lw=1.5, tick_dir="in",
                minor=True, tick_len=5.0),
    legend=dict(show=False, loc="best", ncol=1, frame=False, alpha=1.0),
    bg="#FFFFFF", transparent=False, panel_label=None, rotate_xtick=0,
    auto_layout=True,
    ylim=None, xlim=None, logx=False, logy=False, xdigits=None, ydigits=None,
)


def _kde_curve(values, grid=None, bandwidth=None, npts=256):
    """高斯核密度估计曲线。"""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 3 or np.allclose(v, v[0]):
        return None, None
    try:
        kde = sstats.gaussian_kde(v, bw_method=bandwidth)
    except Exception:
        return None, None
    if grid is None:
        lo, hi = float(v.min()), float(v.max())
        pad = (hi - lo) * 0.15 + 1e-9
        grid = np.linspace(lo - pad, hi + pad, npts)
    return grid, kde(grid)


def _sig_bracket(ax, x1, x2, y, h, stars, lw=1.2, fontsize=11):
    """在两组之间画显著性括号 + 星号。"""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=lw, c="black", clip_on=False, zorder=6)
    ax.text((x1 + x2) / 2.0, y + h, stars, ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", zorder=6)


def make_distribution_figure(series, cfg=None):
    """分布图: 小提琴 / 箱线 / 箱线+散点 / 直方图 / 核密度, 可加显著性标注。

    series: [dict(label, y, color?), ...]
    """
    cfg = _deep_update(DEFAULT_DIST_CFG, cfg or {})
    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("xlabel"), cfg.get("ylabel")]
                               + [s.get("label") for s in series], cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])

    colors = list(cfg["colors"]) if cfg.get("colors") else list(DEFAULT_COLORS)
    labels = [s["label"] for s in series]
    datasets = [np.asarray(s["y"], dtype=float) for s in series]
    datasets = [d[np.isfinite(d)] for d in datasets]
    cols = [series[i].get("color") or colors[i % len(colors)] for i in range(len(series))]
    pos = np.arange(1, len(series) + 1)

    kind = cfg["kind"]
    if kind == "violin":
        vp = ax.violinplot(datasets, positions=pos, widths=cfg["violin_width"],
                           showmeans=False, showmedians=False, showextrema=False)
        for body, c in zip(vp["bodies"], cols):
            body.set_facecolor(c)
            body.set_edgecolor("black")
            body.set_linewidth(0.8)
            body.set_alpha(0.65)

    elif kind in ("box", "box+strip"):
        bp = ax.boxplot(datasets, positions=pos, widths=cfg["box_width"],
                        patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
            patch.set_edgecolor("black")
            patch.set_linewidth(1.0)
        for key in ("whiskers", "caps", "medians"):
            for art in bp[key]:
                art.set_color("black")
                art.set_linewidth(1.0)
        if kind == "box+strip":
            rng = np.random.RandomState(0)
            for p, d, c in zip(pos, datasets, cols):
                jitter = (rng.rand(d.size) - 0.5) * cfg["box_width"] * 0.6
                ax.scatter(np.full(d.size, p) + jitter, d, s=cfg["point_size"] ** 2,
                           color=c, alpha=0.55, edgecolors="none", zorder=3)

    elif kind == "hist":
        for d, c, lab in zip(datasets, cols, labels):
            ax.hist(d, bins=cfg["hist_bins"], density=True, histtype="step",
                    linewidth=1.8, color=c, label=lab)

    elif kind == "kde":
        for d, c, lab in zip(datasets, cols, labels):
            gx, gy = _kde_curve(d, bandwidth=cfg["bandwidth"])
            if gx is not None:
                ax.plot(gx, gy, color=c, lw=2.0, label=lab)
                ax.fill_between(gx, 0, gy, color=c, alpha=0.15, lw=0)
    else:
        raise ValueError("未知的分布图类型: %s" % kind)

    # 均值 / 中位数 标记 + 误差棒
    if kind in ("violin", "box", "box+strip"):
        for p, d, c in zip(pos, datasets, cols):
            st = series_stats(d)
            if st["n"] == 0:
                continue
            if cfg["show_mean"]:
                err = st["std"] if cfg["error_kind"] == "sd" else st["sem"]
                ax.errorbar([p], [st["mean"]], yerr=[err], fmt="s", ms=5.5,
                            color=cfg["mean_color"], ecolor="black",
                            elinewidth=1.1, capsize=3.5, zorder=5)
            if cfg["show_median"]:
                ax.plot([p - 0.18, p + 0.18], [st["median"]] * 2, lw=1.6,
                        color="black", zorder=5)

    # 显著性标注
    if cfg["sig"]["enable"] and len(datasets) >= 2:
        pairs = []
        if cfg["sig"]["mode"] == "all_pairs":
            for i in range(len(datasets)):
                for j in range(i + 1, len(datasets)):
                    pairs.append((i, j))
        else:
            for j in range(1, len(datasets)):
                pairs.append((0, j))
        allv = np.concatenate([d for d in datasets if d.size]) if datasets else np.array([0.0])
        span = float(np.nanmax(allv) - np.nanmin(allv)) or 1.0
        step = span * 0.09
        for k, (i, j) in enumerate(pairs):
            p, stars, _method = significance_test(datasets[i], datasets[j], cfg["sig"]["method"])
            top = max(float(np.nanmax(datasets[i])), float(np.nanmax(datasets[j])))
            _sig_bracket(ax, pos[i], pos[j], top + step * (0.4 + k * 1.05), step * 0.6,
                         stars, lw=cfg["sig"]["lw"], fontsize=cfg["tick_size"])

    if kind in ("violin", "box", "box+strip"):
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, rotation=cfg["rotate_xtick"],
                           ha="right" if cfg["rotate_xtick"] else "center")
        if cfg.get("auto_layout", True):
            # 组名可能很长(体系名/文件名), 自动排版避免标签互相压字
            rot = cfg.get("rotate_xtick")
            try:
                autofit_tick_labels(fig, ax, axis="x", labels=labels,
                                    rotations=((int(rot),) if rot else (0, 30, 45, 60, 90)),
                                    allow_wrap=True)
            except Exception:
                pass
    if cfg["legend"]["show"]:
        cfg = _deep_update(cfg, {"legend": {"show": True}})

    _apply_axes_style(ax, cfg)
    _style_figure(fig, ax, cfg)
    fig.tight_layout()
    return fig


DEFAULT_PANEL_CFG = dict(
    figsize=(7.2, 6.4), dpi=150, ncols=2, nrows=None,
    font="Times New Roman", font_size=11.5,
    title_size=12.5, label_size=12.0, tick_size=10.5, legend_size=10.0,
    panel_labels=True, panel_label_pos=(-0.16, 1.07),
    hspace=0.55, wspace=0.38, bg="#FFFFFF", transparent=False,
    colors=None, line_width=1.8,
    smooth=dict(enable=False, method="gaussian", sigma=2.0, window=51, polyorder=2),
    mean=dict(show=False, kind="mean", band="none", lw=1.2, ls="--", cross_replica=False),
    spines=dict(hide_top=True, hide_right=True, lw=1.3, tick_dir="in",
                minor=True, tick_len=4.0),
    grid=dict(show=False, style=":", alpha=0.30, lw=0.8),
    legend=dict(show=True, loc="best", ncol=1, frame=False, alpha=1.0),
)


def make_panel_figure(panels, cfg=None):
    """多面板组合图(论文 Figure 1 常用): 自动排布 + A/B/C 面板编号。

    panels: [dict(label='A', title=..., xlabel=..., ylabel=..., series=[dict(...)], cfg=dict(...)), ...]
    """
    cfg = _deep_update(DEFAULT_PANEL_CFG, cfg or {})
    if not panels:
        raise ValueError("没有可绘制的内容")
    _txt = []
    for p in panels:
        _txt += [p.get("title"), p.get("xlabel"), p.get("ylabel")]
    cfg["font"] = resolve_font(cfg["font"], _txt, cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    n = len(panels)
    ncols = int(cfg["ncols"] or 2)
    ncols = max(1, min(ncols, n))
    nrows = int(cfg["nrows"]) if cfg.get("nrows") else int(np.ceil(n / float(ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=cfg["figsize"], dpi=cfg["dpi"],
                             squeeze=False)
    axes = axes.ravel()
    base_colors = list(cfg["colors"]) if cfg.get("colors") else list(DEFAULT_COLORS)

    for idx, panel in enumerate(panels):
        ax = axes[idx]
        pcfg = _deep_update(cfg, panel.get("cfg") or {})
        pcfg = _deep_update(pcfg, {"title": panel.get("title", ""),
                                   "xlabel": panel.get("xlabel", ""),
                                   "ylabel": panel.get("ylabel", "")})
        pcfg["panel_label"] = panel.get("label") if cfg["panel_labels"] else None
        series = panel.get("series") or []
        for i, s in enumerate(series):
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            color = s.get("color") or base_colors[i % len(base_colors)]
            yplot = y
            if pcfg["smooth"]["enable"]:
                yplot = smooth_series(y, method=pcfg["smooth"]["method"],
                                      sigma=pcfg["smooth"]["sigma"],
                                      window=pcfg["smooth"]["window"],
                                      polyorder=pcfg["smooth"]["polyorder"])
            ax.plot(x, yplot, color=color, lw=float(s.get("lw", pcfg["line_width"])),
                    label=s.get("label", ""), solid_capstyle="round")
            if pcfg["mean"]["show"]:
                center, err = _mean_and_error(y, pcfg["mean"]["kind"], pcfg["mean"]["band"])
                if np.isfinite(center):
                    ax.axhline(center, color=color, ls=pcfg["mean"]["ls"],
                               lw=pcfg["mean"]["lw"], alpha=0.9)
                    if pcfg["mean"]["band"] != "none" and np.isfinite(err) and err > 0:
                        ax.axhspan(center - err, center + err, color=color, alpha=0.12, lw=0)
            if pcfg["mean"]["cross_replica"] and len(series) > 1:
                cr = _cross_replica_stats(series)
                if cr is not None:
                    grid, m, sd = cr
                    ax.fill_between(grid, m - sd, m + sd, color="#555555", alpha=0.18, lw=0)
        _apply_axes_style(ax, pcfg)
        fig.patch.set_facecolor(pcfg["bg"])
        ax.set_facecolor(pcfg["bg"])
        if pcfg.get("title") and pcfg.get("title_show", True):
            ax.set_title(pcfg["title"], fontsize=pcfg["title_size"], fontweight="bold", pad=8)
        if pcfg.get("xlabel"):
            ax.set_xlabel(pcfg["xlabel"], fontsize=pcfg["label_size"], fontweight="bold")
        if pcfg.get("ylabel"):
            ax.set_ylabel(pcfg["ylabel"], fontsize=pcfg["label_size"], fontweight="bold")
        if pcfg["legend"]["show"]:
            handles, labels = ax.get_legend_handles_labels()
            if labels:
                ax.legend(fontsize=pcfg["legend_size"], loc=pcfg["legend"]["loc"],
                          ncol=pcfg["legend"]["ncol"], frameon=pcfg["legend"]["frame"],
                          fancybox=False, handlelength=2.0)
        if cfg["panel_labels"] and panel.get("label"):
            ax.text(cfg["panel_label_pos"][0], cfg["panel_label_pos"][1], str(panel["label"]),
                    transform=ax.transAxes, fontsize=cfg["title_size"] + 1.5,
                    fontweight="bold", va="top", ha="left")

    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.subplots_adjust(hspace=cfg["hspace"], wspace=cfg["wspace"])
    return fig


# =====================================================================
# 7. 自由能景观 (Free Energy Landscape, FEL)
# =====================================================================

KB_KJ = 0.008314462618      # 玻尔兹曼常数 (kJ/mol/K)


def compute_fel(x, y, temp=300.0, bins=100, sigma=0.0, smooth_target="P",
                x_range=None, y_range=None, cutoff=None, kT=None, min_prob=1e-12,
                cutoff_percentile=95.0):
    """由两条反应坐标计算二维自由能景观。

    G(x, y) = -kT * ln P(x, y),  并将全局最小值平移为 0。

    参数
    ----
    temp          : 模拟温度 (K)
    bins          : 网格数
    sigma         : 高斯平滑强度 (0 = 不平滑)
    smooth_target : 'P'(先平滑概率密度, 推荐) 或 'G'(直接平滑自由能面)
    x_range/y_range: 手动指定范围, None 表示按数据自动
    cutoff        : 能量上限 (kJ/mol), 超过的部分截断显示; None = 自动(见 cutoff_percentile)
    cutoff_percentile: 自动上限所用分位数(默认 95), 参考"未平滑直方图中真正含数据的格点"估计,
                    避免高斯平滑的尾部把色标拉满

    返回 dict:
        xedges/yedges/xc/yc, G(含 nan 的原始面), G_plot(填充+截断后, 用于绘图),
        mask(True = 无数据区), P(概率密度), pmf_x/pmf_y(边缘一维自由能剖面),
        cutoff, kT, temp, bins, x_range, y_range, gmin(全局极小点)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 10:
        raise ValueError("有效数据点太少(%d 个), 无法计算自由能面" % x.size)

    if kT is None:
        kT = KB_KJ * float(temp)
    xr = tuple(x_range) if x_range else auto_range(x, pad=0.0)
    yr = tuple(y_range) if y_range else auto_range(y, pad=0.0)
    nb = int(max(10, bins))

    hist, xedges, yedges = np.histogram2d(x, y, bins=nb, range=[list(xr), list(yr)])
    total = float(hist.sum())
    P = hist / total if total > 0 else hist

    P_use = P.copy()
    if sigma and float(sigma) > 0 and smooth_target == "P":
        P_use = gaussian_filter(P_use, sigma=float(sigma), mode="nearest")
        s = float(P_use.sum())
        if s > 0:
            P_use = P_use / s

    with np.errstate(divide="ignore", invalid="ignore"):
        G = -kT * np.log(np.where(P_use > min_prob, P_use, np.nan))

    if sigma and float(sigma) > 0 and smooth_target == "G":
        finite = G[np.isfinite(G)]
        gmax0 = float(finite.max()) if finite.size else 0.0
        G = gaussian_filter(np.where(np.isfinite(G), G, gmax0), sigma=float(sigma),
                            mode="nearest")

    finite = G[np.isfinite(G)]
    if finite.size == 0:
        raise ValueError("自由能面全为无效值, 请检查数据或减小 bins")
    G = G - float(finite.min())
    finite = G[np.isfinite(G)]
    gmax_fin = float(finite.max())
    # 自动能量上限: 以"未平滑直方图中真正含数据的格点"为参考估计能量尺度。
    # 高斯平滑会把概率抹到大量空格点上, 直接取最大值会让色标被尾部拉满, 图形失真。
    with np.errstate(divide="ignore", invalid="ignore"):
        G_ref = -kT * np.log(np.where(P > min_prob, P, np.nan))
    ref = G_ref[np.isfinite(G_ref)]
    if ref.size:
        ref = ref - float(ref.min())
    if cutoff is not None and float(cutoff) > 0:
        cut = float(cutoff)
    elif ref.size:
        cut = float(np.percentile(ref, float(cutoff_percentile)))
        cut = min(max(cut, 1.0), gmax_fin)
    else:
        cut = gmax_fin
    cut = max(cut, 1e-6)

    mask = ~np.isfinite(G)                      # True = 无数据
    G_plot = np.where(mask, cut, np.minimum(G, cut))

    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])

    # 边缘一维自由能剖面 (PMF)
    pmf_x = _pmf_from_prob(P_use.sum(axis=1), xc, kT, cut)
    pmf_y = _pmf_from_prob(P_use.sum(axis=0), yc, kT, cut)

    gmin_idx = np.unravel_index(np.nanargmin(np.where(mask, np.inf, G)), G.shape)
    gmin = dict(ix=int(gmin_idx[0]), iy=int(gmin_idx[1]),
                x=float(xc[gmin_idx[0]]), y=float(yc[gmin_idx[1]]), g=0.0)

    return dict(xedges=xedges, yedges=yedges, xc=xc, yc=yc, G=G, G_plot=G_plot,
                mask=mask, P=P_use, hist=hist, cutoff=cut, kT=kT, temp=float(temp),
                bins=nb, x_range=xr, y_range=yr, gmin=gmin, npoints=int(x.size),
                pmf_x=pmf_x, pmf_y=pmf_y)


def _pmf_from_prob(prob, centers, kT, cutoff):
    """一维边缘概率 -> 自由能剖面(最小值归零)。"""
    prob = np.asarray(prob, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = -kT * np.log(np.where(prob > 0, prob, np.nan))
    finite = g[np.isfinite(g)]
    if finite.size == 0:
        return centers, np.full_like(prob, np.nan)
    g = g - float(finite.min())
    g = np.where(np.isfinite(g), np.minimum(g, cutoff), cutoff)
    return centers, g


def compute_pmf_1d(values, bins=100, temp=300.0, value_range=None, sigma=0.0, cutoff=None):
    """单个反应坐标的一维自由能剖面 (PMF)。"""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 10:
        raise ValueError("有效数据点太少(%d 个)" % v.size)
    vr = tuple(value_range) if value_range else auto_range(v, pad=0.0)
    hist, edges = np.histogram(v, bins=int(max(10, bins)), range=list(vr))
    P = hist.astype(float) / float(hist.sum() or 1)
    if sigma and float(sigma) > 0:
        P = gaussian_filter(P, sigma=float(sigma), mode="nearest")
        s = float(P.sum())
        if s > 0:
            P = P / s
    centers = 0.5 * (edges[:-1] + edges[1:])
    kT = KB_KJ * float(temp)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = -kT * np.log(np.where(P > 0, P, np.nan))
    finite = g[np.isfinite(g)]
    g = g - float(finite.min())
    cut = float(cutoff) if (cutoff is not None and float(cutoff) > 0) else float(finite.max())
    g = np.where(np.isfinite(g), np.minimum(g, cut), cut)
    return dict(centers=centers, G=g, P=P, cutoff=cut, kT=kT)


def find_basins(G, xc, yc, max_basins=5, min_distance=6, threshold=10.0):
    """在自由能面上寻找局部极小(亚稳态盆地)。"""
    Gf = np.array(G, dtype=float)
    finite = np.isfinite(Gf)
    if not finite.any():
        return []
    fill = float(np.nanmax(Gf[finite]))
    Gf = np.where(finite, Gf, fill)
    size = int(max(3, min_distance * 2 + 1))
    mf = minimum_filter(Gf, size=size, mode="nearest")
    peaks = (Gf <= mf + 1e-9) & (Gf <= float(threshold))
    lab, nlab = _ndlabel(peaks)
    out = []
    for i in range(1, nlab + 1):
        iy, ix = np.where(lab == i)
        k = int(np.argmin(Gf[iy, ix]))
        py, px = int(iy[k]), int(ix[k])
        out.append(dict(ix=px, iy=py, x=float(xc[px]), y=float(yc[py]),
                        g=float(Gf[py, px])))
    out.sort(key=lambda d: d["g"])
    return out[:int(max_basins)]


def fel_surface_arrays(fel, mode="full", ceiling=None, zmax=None, fill="max",
                       fill_smooth=0.0, cutoff=None):
    """构造三维 FEL 曲面用的网格数据。

    mode —— 曲面的画法
      * 'full'    默认。**完整的能貌面**: 整个 XY 网格都铺满, 没有任何镂空。
                  没有采样的格点用高能值补齐, 于是盆地四周自然抬起成"围墙",
                  这就是文献里最常见的立体自由能地形图。
      * 'plateau' 同样是完整网格, 但超过能量上限的区域统一压平到上限(红顶平台)。
      * 'clip'    只画低能盆地, 高能区镂空 —— 漏斗形, 不推荐用于正式出图。
      * 'data'    只画真正有采样的格点, 其余镂空。

    fill —— 'full' 模式下无数据格点的补齐方式
      'max'     用曲面自身的最高值(默认, 形成围墙, 最接近常规画法)
      'nearest' 用最近的有数据格点外推(没有人为平台, 形态最自然)
      'ceiling' 用色标上限补齐

    ceiling —— 色标映射上限(默认取 fel['cutoff'])；zmax —— z 轴高度上限, None/0 = 自动。

    关键: 返回的 z_hi 一定 >= 曲面的实际最高点, 且高于 z_hi 的数据会被夹紧,
    因此曲面永远落在坐标盒内 —— 不会像旧版那样"飞出"坐标盒。

    返回 (X, Y, Z, z_hi, cmax)。
    """
    cut = float(cutoff) if cutoff else float(fel["cutoff"])
    cmax = float(ceiling) if (ceiling and float(ceiling) > 0) else cut
    Gm = np.array(fel["G"], dtype=float)
    bad = np.array(fel["mask"], dtype=bool) | ~np.isfinite(Gm)
    good = ~bad
    gmax = float(np.nanmax(Gm[good])) if good.any() else cmax

    if mode == "plateau":
        Z = np.where(bad, cmax, np.minimum(Gm, cmax))
    elif mode == "clip":
        Z = np.where(bad, np.nan, Gm)
        Z = np.where(Z > cmax, np.nan, Z)
    elif mode == "data":
        Z = np.where(bad, np.nan, Gm)
    else:                                        # full: 完整能貌面
        if str(fill) == "nearest" and good.any():
            idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
            Z = Gm[tuple(idx)]
        elif str(fill) == "ceiling":
            Z = np.where(bad, cmax, Gm)
        else:
            Z = np.where(bad, gmax, Gm)
        if fill_smooth and float(fill_smooth) > 0:
            Z = gaussian_filter(Z, sigma=float(fill_smooth), mode="nearest")

    have = np.isfinite(Z)
    z_auto = float(np.nanmax(Z[have])) if have.any() else cmax
    if zmax and float(zmax) > 0:
        z_hi = float(zmax)
        if z_hi < z_auto:                        # 压缩高度时必须夹紧, 否则曲面会跑出坐标盒
            Z = np.minimum(Z, z_hi)
    else:
        z_hi = z_auto
    X, Y = np.meshgrid(fel["xc"], fel["yc"])
    return X, Y, np.ma.masked_invalid(Z).T, max(z_hi, 1e-6), cmax


DEFAULT_FEL_CFG = dict(
    title="", xlabel="Reaction coordinate 1", ylabel="Reaction coordinate 2",
    title_show=True, cmap="turbo", figsize=(6.8, 5.8), dpi=150,
    font="Times New Roman", font_size=12.5,
    title_size=15, label_size=13.5, tick_size=11.5, legend_size=11,
    cbar_label="DG (kJ/mol)", cbar_ticks=None, cbar_ticks_n=6, cbar_extend="max",
    cbar_horizontal=False, cbar_pad=0.02, cbar_width=0.046,
    levels_show=True, n_levels=8, level_step=0.0, contour_labels=True,
    contour_color="#333333", contour_lw=0.6, contour_label_bg=True,
    marginals=True, marginals_size=1.15, marginal_color="#8C8C8C",
    mask_style="fill", interpolation="bicubic", aspect="auto",
    mark_basins=True, n_basins=4, basin_min_distance=6, basin_threshold=10.0,
    mark_minimum=True, min_marker="white", min_annotate=True,
    grid=dict(show=False, style=":", alpha=0.30, lw=0.8),
    spines=dict(hide_top=False, hide_right=False, lw=1.3, tick_dir="in",
                minor=False, tick_len=4.5),
    legend=dict(show=False, loc="best", ncol=1, frame=False, alpha=1.0),
    bg="#FFFFFF", transparent=False, panel_label=None,
    xlim=None, ylim=None, xdigits=None, ydigits=None, logx=False, logy=False,
)


def make_fel_figure(fel, cfg=None):
    """出版级二维自由能景观图: 填色热图 + 等值线 + 盆地标注 + 边缘 PMF。"""
    cfg = _deep_update(DEFAULT_FEL_CFG, cfg or {})
    cfg["font"] = resolve_font(cfg["font"], [cfg.get("title"), cfg.get("xlabel"),
                                             cfg.get("ylabel"), cfg.get("cbar_label")],
                               cfg.get("auto_cjk_font", True))
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    cmap = get_cmap_copy(cfg["cmap"])
    xc, yc = fel["xc"], fel["yc"]
    x0, x1 = float(fel["xedges"][0]), float(fel["xedges"][-1])
    y0, y1 = float(fel["yedges"][0]), float(fel["yedges"][-1])
    cut = float(fel["cutoff"])

    if cfg["mask_style"] == "white":
        cmap.set_bad("white")
        Z = np.ma.masked_where(fel["mask"], fel["G"])
        face = "white"
    else:
        Z = fel["G_plot"]
        face = cmap(1.0)

    if cfg["marginals"]:
        fig = plt.figure(figsize=cfg["figsize"], dpi=cfg["dpi"])
        gs = GridSpec(2, 2, figure=fig, width_ratios=[4.0, 1.15],
                      height_ratios=[1.15, 4.0], wspace=0.06, hspace=0.06)
        ax = fig.add_subplot(gs[1, 0])
        ax_top = fig.add_subplot(gs[0, 0], sharex=ax)
        ax_right = fig.add_subplot(gs[1, 1], sharey=ax)
        ax_top.tick_params(labelbottom=False)
        ax_right.tick_params(labelleft=False)
    else:
        fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])
        ax_top = ax_right = None

    fig.patch.set_facecolor(cfg["bg"])
    ax.set_facecolor(face)

    im = ax.imshow(Z, origin="lower", extent=[x0, x1, y0, y1], aspect=cfg["aspect"],
                   cmap=cmap, vmin=0.0, vmax=cut, interpolation=cfg["interpolation"],
                   zorder=1)

    if cfg["levels_show"]:
        if cfg.get("level_step") and float(cfg["level_step"]) > 0:
            levels = np.arange(float(cfg["level_step"]), cut, float(cfg["level_step"]))
        else:
            nlv = int(max(2, cfg["n_levels"]))
            levels = np.linspace(0.0, cut, nlv + 2)[1:-1]
        levels = levels[(levels > 1e-9) & (levels < cut - 1e-9)]
        Zc = np.where(fel["mask"], np.nan, fel["G"])
        try:
            if levels.size:
                cs = ax.contour(xc, yc, Zc.T, levels=levels, colors=cfg["contour_color"],
                                linewidths=cfg["contour_lw"], alpha=0.75, zorder=3)
                if cfg["contour_labels"]:
                    texts = ax.clabel(cs, inline=True, fontsize=cfg["tick_size"] - 2.5,
                                      fmt="%.0f", colors=cfg["contour_color"])
                    if cfg["contour_label_bg"]:
                        for tx in texts:
                            tx.set_bbox(dict(boxstyle="round,pad=0.12", fc="white",
                                             ec="none", alpha=0.7))
        except Exception:
            pass

    # 盆地 / 全局极小点标注
    if cfg["mark_basins"]:
        basins = find_basins(fel["G"], xc, yc, max_basins=cfg["n_basins"],
                             min_distance=cfg["basin_min_distance"],
                             threshold=cfg["basin_threshold"])
        for k, b in enumerate(basins):
            ax.plot(b["x"], b["y"], marker="*", ms=13, mfc=cfg["min_marker"],
                    mec="black", mew=1.0, zorder=6)
            txt = "B%d  %.1f" % (k + 1, b["g"])
            if k == 0 and cfg["min_annotate"]:
                # B1 就是全局最小点, 坐标直接并到同一个标签里, 免得两个标注互相压字
                txt += "\n(%.2f, %.2f)" % (b["x"], b["y"])
            ax.annotate(txt, xy=(b["x"], b["y"]),
                        xytext=(6, 6), textcoords="offset points",
                        fontsize=cfg["tick_size"] - 1, fontweight="bold",
                        color="black", zorder=7, linespacing=1.25,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                  ec="none", alpha=0.65))
    gm = fel["gmin"]
    if cfg["mark_minimum"] and not cfg["mark_basins"]:
        ax.plot(gm["x"], gm["y"], marker="*", ms=14, mfc=cfg["min_marker"],
                mec="black", mew=1.0, zorder=6, label="Global minimum")
        if cfg["min_annotate"]:
            ax.annotate("(%.2f, %.2f)" % (gm["x"], gm["y"]),
                        xy=(gm["x"], gm["y"]), xytext=(8, -12), textcoords="offset points",
                        fontsize=cfg["tick_size"] - 1.5, color="black", zorder=7,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.7))

    # 边缘一维自由能剖面
    if ax_top is not None:
        mx, gx = fel["pmf_x"]
        my, gy = fel["pmf_y"]
        mc = cfg["marginal_color"]
        ax_top.plot(mx, gx, color="#222222", lw=1.3, zorder=3)
        ax_top.fill_between(mx, 0, gx, color=mc, alpha=0.40, lw=0, zorder=2)
        ax_top.set_ylim(0, cut)
        ax_top.set_ylabel(r"$\Delta$G", fontsize=cfg["label_size"] - 3, labelpad=2)
        ax_right.plot(gy, my, color="#222222", lw=1.3, zorder=3)
        ax_right.fill_betweenx(my, 0, gy, color=mc, alpha=0.40, lw=0, zorder=2)
        ax_right.set_xlim(0, cut)
        for a in (ax_top, ax_right):
            a.grid(False)
            a.tick_params(labelsize=cfg["tick_size"] - 1.5,
                          direction=cfg["spines"]["tick_dir"], length=3.0)
            for sp in a.spines.values():
                sp.set_linewidth(max(0.8, cfg["spines"]["lw"] - 0.5))
        ax_top.spines["bottom"].set_visible(False)
        ax_right.spines["left"].set_visible(False)
        if not cfg["cbar_horizontal"]:
            ax_right.set_xlabel(r"$\Delta$G", fontsize=cfg["label_size"] - 3, labelpad=2)

    clipped = bool(np.any(np.isfinite(fel["G"]) & (fel["G"] > cut)))
    ext = "max" if (cfg.get("cbar_extend") == "max" and clipped) else "neither"
    if cfg["cbar_horizontal"]:
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.075,
                          pad=0.16, aspect=32, extend=ext)
    else:
        cb = fig.colorbar(im, ax=[ax, ax_top, ax_right] if ax_top is not None else ax,
                          fraction=cfg["cbar_width"], pad=cfg["cbar_pad"], extend=ext)
    cb.set_label(cfg["cbar_label"], fontsize=cfg["label_size"], fontweight="bold")
    cb.ax.tick_params(labelsize=cfg["tick_size"], width=cfg["spines"]["lw"] * 0.8)
    cb.outline.set_linewidth(max(0.8, cfg["spines"]["lw"] - 0.4))
    if cfg["cbar_ticks"]:
        cb.set_ticks(cfg["cbar_ticks"])
    else:
        cb.locator = MaxNLocator(nbins=int(cfg["cbar_ticks_n"]))
        cb.update_ticks()

    _apply_axes_style(ax, cfg)
    ax.set_xlabel(cfg["xlabel"], fontsize=cfg["label_size"], fontweight="bold", labelpad=6)
    ax.set_ylabel(cfg["ylabel"], fontsize=cfg["label_size"], fontweight="bold", labelpad=6)
    if cfg.get("title") and cfg.get("title_show", True):
        ax.set_title(cfg["title"], fontsize=cfg["title_size"], fontweight="bold", pad=12)
    if cfg.get("panel_label"):
        ax.text(-0.13, 1.06, str(cfg["panel_label"]), transform=ax.transAxes,
                fontsize=cfg["title_size"] + 1, fontweight="bold", va="top", ha="left")
    return fig


DEFAULT_FEL3D_CFG = dict(
    title="", xlabel="Reaction coordinate 1", ylabel="Reaction coordinate 2",
    zlabel="DG (kJ/mol)", cmap="turbo", figsize=(7.0, 6.0), dpi=150,
    font="Times New Roman", font_size=12.0,
    title_size=14.5, label_size=12.5, tick_size=10.5,
    elev=28.0, azim=-58.0, box_aspect=(1.0, 1.0, 0.55), stride=1, surface_points=0,
    # surface_mode: 'full' 完整能貌面(默认) / 'plateau' 高能区压平到上限 /
    #               'clip' 漏斗(只画盆地) / 'data' 只画采样格点
    # fill: 'max' 无数据区补齐成高能围墙(默认) / 'nearest' 最近邻外推 / 'ceiling' 用色标上限补齐
    surface_mode="full", fill="max", fill_smooth=0.0,
    ceiling=None, cutoff=None, zmax=None, shade=False, project_contour=True,
    contour_levels=10, contour_lines=True, antialiased=True,
    cbar_shrink=0.62, bg="#FFFFFF", transparent=False, title_show=True,
)


def make_fel_3d_matplotlib(fel, cfg=None):
    """静态 3D 自由能景观(matplotlib, 可导出矢量 PDF/EPS)。"""
    cfg = _deep_update(DEFAULT_FEL3D_CFG, cfg or {})
    configure_matplotlib_font(cfg["font"], cfg["font_size"])
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=cfg["figsize"], dpi=cfg["dpi"])
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor(cfg["bg"])

    X, Y, Z, z_hi, cmax = fel_surface_arrays(
        fel, cfg.get("surface_mode", "full"), ceiling=cfg.get("ceiling"),
        zmax=cfg.get("zmax"), fill=cfg.get("fill", "max"),
        fill_smooth=cfg.get("fill_smooth", 0.0), cutoff=cfg.get("cutoff"))
    npts = int(cfg.get("surface_points") or 0)
    if npts > 0:
        grid_kw = dict(rcount=npts, ccount=npts)
    else:
        st_ = max(1, int(cfg["stride"]))
        grid_kw = dict(rstride=st_, cstride=st_)

    surf = ax.plot_surface(X, Y, Z, cmap=cfg["cmap"], vmin=0, vmax=cmax,
                           linewidth=0.0, antialiased=cfg["antialiased"],
                           shade=bool(cfg.get("shade", False)), **grid_kw)
    if cfg["project_contour"]:
        try:
            lv = np.linspace(0.0, cmax, int(cfg["contour_levels"]) + 2)[1:-1]
            ax.contour(X, Y, np.ma.filled(Z, np.nan), zdir="z", offset=0.0, levels=lv,
                       cmap=cfg["cmap"], vmin=0, vmax=cmax, linewidths=0.7, alpha=0.85)
        except Exception:
            pass
    ax.set_xlabel(cfg["xlabel"], fontsize=cfg["label_size"], fontweight="bold", labelpad=8)
    ax.set_ylabel(cfg["ylabel"], fontsize=cfg["label_size"], fontweight="bold", labelpad=8)
    ax.set_zlabel(cfg["zlabel"], fontsize=cfg["label_size"], fontweight="bold", labelpad=6)
    ax.tick_params(labelsize=cfg["tick_size"])
    try:
        ax.set_box_aspect(tuple(cfg["box_aspect"]))
    except Exception:
        pass
    ax.view_init(elev=float(cfg["elev"]), azim=float(cfg["azim"]))
    ax.set_zlim(0, z_hi)
    if cfg.get("title") and cfg.get("title_show", True):
        ax.set_title(cfg["title"], fontsize=cfg["title_size"], fontweight="bold", pad=6)
    clipped = bool(np.any(np.isfinite(fel["G"]) & (fel["G"] > cmax))) or z_hi > cmax + 1e-9
    cb = fig.colorbar(surf, shrink=cfg["cbar_shrink"], pad=0.09, aspect=18,
                      extend="max" if clipped else "neither")
    cb.set_label(cfg["zlabel"], fontsize=cfg["label_size"] - 1)
    cb.ax.tick_params(labelsize=cfg["tick_size"] - 1)
    return fig


def make_fel_3d_plotly(fel, cfg=None, plotly_go=None):
    """交互式 3D 自由能景观(plotly Surface, 配色与 2D 图一致)。"""
    if plotly_go is None:
        import plotly.graph_objects as go
        plotly_go = go
    cfg = _deep_update(DEFAULT_FEL3D_CFG, cfg or {})
    X, Y, Z, z_hi, cmax = fel_surface_arrays(
        fel, cfg.get("surface_mode", "full"), ceiling=cfg.get("ceiling"),
        zmax=cfg.get("zmax"), fill=cfg.get("fill", "max"),
        fill_smooth=cfg.get("fill_smooth", 0.0), cutoff=cfg.get("cutoff"))
    Z = np.ma.filled(np.ma.masked_invalid(Z), np.nan)      # plotly 用 NaN 表示镂空
    contours = dict(z=dict(show=True, usecolormap=True, project=dict(z=True))) \
        if cfg.get("contour_lines", True) else None
    fig = plotly_go.Figure(data=[plotly_go.Surface(
        x=fel["xc"], y=fel["yc"], z=Z,
        colorscale=cmap_to_plotly(cfg["cmap"]),
        cmin=0.0, cmax=cmax, connectgaps=False,
        colorbar=dict(title=cfg["zlabel"], len=0.75,
                      titleside="right"),
        contours=contours,
        hovertemplate="%s: %%{x:.3f}<br>%s: %%{y:.3f}<br>DG: %%{z:.2f}<extra></extra>"
                      % (cfg["xlabel"], cfg["ylabel"]),
    )])
    fig.update_layout(
        title=cfg["title"] or None,
        scene=dict(xaxis_title=cfg["xlabel"], yaxis_title=cfg["ylabel"],
                   zaxis_title=cfg["zlabel"],
                   zaxis=dict(range=[0, float(z_hi)]),
                   aspectratio=dict(x=1, y=1, z=0.6),
                   camera=dict(eye=dict(x=1.5, y=-1.5, z=0.85))),
        margin=dict(l=0, r=0, t=40 if cfg["title"] else 10, b=0),
        height=620,
        paper_bgcolor=cfg["bg"],
        font=dict(family=font_family_name(cfg["font"]), size=int(cfg["font_size"])),
    )
    return fig


# =====================================================================
# 9. 坐标轴自动排版 (防止刻度标签糊成一团)
# =====================================================================

def wrap_two_lines(text):
    """把 "范德华 (VDWAALS)" 折成两行, 降低标签横向宽度。"""
    t = str(text)
    if "\n" in t or not t.strip():
        return t
    m = re.search(r"\s+(\([^)]*\))\s*$", t)
    if m and m.start() > 0:
        return t[:m.start()].strip() + "\n" + m.group(1).strip()
    parts = t.split(" ")
    if len(parts) >= 2 and max(len(p) for p in parts) <= 14:
        mid = (len(parts) + 1) // 2
        return " ".join(parts[:mid]) + "\n" + " ".join(parts[mid:])
    return t


def _tick_overlaps(fig, ax, axis):
    """实际渲染后统计相邻刻度标签的重叠对数 -> (重叠数, 可见标签数)。"""
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except Exception:
        return 0, 0
    a = ax.xaxis if axis == "x" else ax.yaxis
    labs = [l for l in a.get_ticklabels() if l.get_text().strip()]
    if len(labs) < 2:
        return 0, len(labs)
    boxes = [l.get_window_extent(renderer) for l in labs]
    ov = 0
    for i in range(len(boxes) - 1):
        b1, b2 = boxes[i], boxes[i + 1]
        dx = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        dy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if dx > -1.0 and dy > -1.0:
            ov += 1
    return ov, len(labs)


def autofit_tick_labels(fig, ax, axis="x", labels=None,
                        rotations=(0, 30, 45, 60, 90), allow_wrap=True,
                        max_step=10, min_labels=4):
    """自动决定刻度标签的旋转角、折行与显示密度, 让标签互不重叠。

    依次尝试: 原始标签 0/30/45/60/90 度 -> 折成两行再试 -> 竖排逐步抽稀;
    每一步都用渲染器真实测量文本框是否相交, 因此对中英文混排与任意字号都可靠。

    labels : 完整标签列表(与当前刻度一一对应), 省略则取现有刻度标签
    返回 (rotation, step)
    """
    a = ax.xaxis if axis == "x" else ax.yaxis
    pos = list(a.get_ticklocs())
    if labels is None:
        labels = [l.get_text() for l in a.get_ticklabels()]
    labels = [str(t) for t in labels]
    if not labels or len(pos) != len(labels):
        return 0, 1
    wrapped = [wrap_two_lines(t) for t in labels]

    def apply(rot, step, labs):
        sel = list(range(0, len(labs), step))
        p = [pos[i] for i in sel]
        tx = [labs[i] for i in sel]
        if axis == "x":
            ax.set_xticks(p)
            kw = dict(rotation=rot, ha="right" if rot else "center")
            if rot:
                kw["rotation_mode"] = "anchor"
            ax.set_xticklabels(tx, **kw)
        else:
            ax.set_yticks(p)
            ax.set_yticklabels(tx)
        try:
            fig.tight_layout()
        except Exception:
            pass

    need = min(int(min_labels), len(labels))
    best = None
    trials = [(labels, rotations)]
    if allow_wrap:
        # 注意: 折行只在横向/斜排时有用; 竖排(90 度)标签的"宽度"其实就是文字高度,
        # 折成两行反而会让标签变宽一倍, 更容易重叠 —— 所以竖排只用原始标签。
        trials.append((wrapped, tuple(r for r in rotations if r != 90)))
    for labs, rot_list in trials:
        for rot in rot_list:
            apply(rot, 1, labs)
            ov, n = _tick_overlaps(fig, ax, axis)
            if ov == 0 and n >= need:
                return rot, 1
            if best is None or (ov, -n) < (best[0], -best[1]):
                best = (ov, n, rot)
    fallback_rot = best[2] if best else 90
    for step in range(2, int(max_step) + 1):
        apply(fallback_rot, step, labels)
        ov, n = _tick_overlaps(fig, ax, axis)
        if ov == 0 and n >= need:
            return fallback_rot, step
    final = max(int(max_step), 2)
    apply(fallback_rot, final, labels)
    return fallback_rot, final


def auto_tick_step(n_labels, axes_width_inch, font_size=11.0, mean_chars=7.0,
                   per_char=0.52, min_labels=6):
    """按可用宽度粗估标签抽稀步长(作为自动排版的起点)。"""
    if n_labels <= 0:
        return 1
    char_in = per_char * float(font_size) / 72.0
    fit = max(1.0, (float(axes_width_inch) * 0.92) / max(1e-6, mean_chars * char_in))
    if fit >= n_labels:
        return 1
    return max(1, int(np.ceil(n_labels / max(min_labels, fit))))


def auto_font_size(figsize, base_size, min_size=6.5, ref_width=4.7):
    """图幅偏小时按比例缩小字号(期刊单栏图通常 7-9 pt)。"""
    w = float(figsize[0])
    if w >= ref_width:
        return float(base_size)
    return float(max(min_size, base_size * (w / ref_width) ** 0.5))


def add_figure_caption(fig, text, font_size=8.5, wrap_chars=110, height_frac=0.16):
    """在图底部加说明文字, 并预留空间(导出时不会被裁掉)。"""
    if not text:
        return
    try:
        import textwrap
        lines = []
        for para in str(text).split("\n"):
            lines.extend(textwrap.wrap(para, width=wrap_chars) or [""])
        fig.tight_layout(rect=[0, height_frac, 1, 1])
        fig.text(0.01, 0.012, "\n".join(lines), ha="left", va="bottom",
                 fontsize=font_size, color="#333333", linespacing=1.35)
    except Exception:
        pass





