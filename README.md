# 🧪 MyBioTools · 我的科研工具箱

**把 16 个常用的生物信息学 / 计算化学脚本，装进一个 [Streamlit](https://streamlit.io/) 网页工作台。**

上传文件 → 点击运行 → 下载结果。不必再面对黑乎乎的命令行，在浏览器里就能完成序列翻译、序列 Logo、分子对接、GROMACS 后处理、PLIP / PyMOL 可视化、MM-PBSA、FoldX 稳定性分析、DLKcat 数据准备等常见任务。

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ 功能一览

| # | 工具 | 能做什么 |
| --- | --- | --- |
| 01 | 生物序列多模态转换 | DNA / 蛋白质双向翻译（多物种密码子表） |
| 02 | 强制反向翻译 | 蛋白质 → DNA |
| 03 | 序列 Logo 生成器 | FASTA / Excel → 期刊级 Sequence Logo |
| 04 | Vina 自动批量对接 | 分子对接（增强版，智能活性位点） |
| 05 | GROMACS 绘图大师 | XVG 数据自动作图 |
| 06 | Gibbs 自由能貌图 | 自由能热图 |
| 07 | PLIP 可视化 | 蛋白质-配体相互作用分析 |
| 08 | PyMOL 交互工作台 | 不依赖 PLIP 的 PyMOL 绘图 |
| 09 | Excel 转 FASTA 工具 | DLKcat 数据转换 |
| 10 | 序列比对 | ProCompare 双序列比对 |
| 11 | 进化树生成器 | 在线进化树绘制（Like MEGA） |
| 12 | FoldX 工作站 | 突变稳定性分析 |
| 13 | MM-PBSA 作图 | 结合自由能组分 / 残基分解 / 收敛分析 |
| 14 | PDBQT 转 GROMACS | 配体参数化工具（Sobtop） |
| 15 | Vina 进阶版 | 批量对接 + 结果分析 |
| 16 | DLKcat 数据准备 | FASTA → DLKcat TSV |

## 🚀 快速开始

**环境**：Windows + Python 3 + conda（`start.bat` 默认激活名为 `DLKcat` 的环境）。

```bat
:: 1. 激活环境并安装 Python 依赖
conda activate DLKcat
pip install streamlit pandas numpy scipy matplotlib seaborn biopython psutil plotly py3Dmol stmol logomaker

:: 2. 启动
start.bat
```

也可以手动启动：

```bat
conda activate DLKcat
streamlit run home.py
```

启动后在浏览器打开的页面里，从**左侧边栏**选择工具即可。

部分页面还需要调用下列**外部程序**（不随本仓库提供，请自行安装并加入 PATH）：

| 外部程序 | 用于 |
| --- | --- |
| [GROMACS](https://www.gromacs.org/) | 工具 05 / 13 / 14 |
| [AutoDock Vina](https://vina.scripps.edu/) | 工具 04 / 15 |
| [PyMOL](https://pymol.org/) | 工具 07 / 08（可在页面中填写 `PyMOLWin.exe` 路径） |
| [PLIP](https://plip-tool.biotec.tu-dresden.de/) | 工具 07（或使用不依赖 PLIP 的 08） |
| FoldX | 工具 12，见下方说明 |
| Sobtop | 工具 14，已随仓库附带 |

## 📂 目录结构

```
.
├── home.py          # Streamlit 首页 / 导航
├── start.bat        # Windows 一键启动（激活 conda 环境 DLKcat 并运行 streamlit）
├── pages/           # 16 个工具页面
├── utils/           # 共用引擎与绘图库（GROMACS 绘图、Logo、MM-PBSA、PLIP、FoldX 引擎等）
└── resources/       # 数据与资源（Sobtop、分子数据等）
```

## 🧩 第三方工具与许可

- **FoldX（需自行下载，不在本仓库）**
  FoldX 的学术许可禁止再分发其程序和随附数据，因此本仓库不包含 `foldx.exe`、`rotabase.txt` 及 YASARA FoldX 插件。使用「12 FoldX 工作站」前，请：
  1. 到官方站点 <https://foldxsuite.crg.eu> 按许可协议注册并下载 FoldX（学术用户免费，商业用途需单独许可）；
  2. 把 `foldx.exe` 和 `rotabase.txt` 放到本项目的 `resources/` 目录下。
  页面会自动检测这两个默认路径，也可以在界面里手动填写。
  FoldX 的版权归 CRG / EMBL / VIB 等原权利人所有，使用时请遵守其学术许可协议并引用相关文献。

- **Sobtop**
  `resources/sobtop_1.0_dev5/` 内为田璐（Tian Lu）开发的 Sobtop 1.0(dev5) 发行包，官方页面：<http://sobereva.com/soft/Sobtop/>。
  Sobtop 可免费用于学术与商业用途；如在论文中使用，请按官方要求引用：
  `Tian Lu, Sobtop, Version 1.0(dev5), http://sobereva.com/soft/Sobtop`。最新版本请以官网为准。其版权归原作者所有。

- **其他外部程序**（GROMACS、AutoDock Vina、PyMOL、PLIP 等）不随仓库分发，请自行安装并遵守各自许可。

- 本仓库 **自有代码**（`home.py`、`pages/`、`utils/` 等）采用 [MIT License](LICENSE) 开源；
  `resources/` 中的第三方内容保留其原有版权与许可，不在 MIT 许可范围内。

---

如果这个工具箱对你有帮助，欢迎 Star ⭐ 或开 Issue 交流。
