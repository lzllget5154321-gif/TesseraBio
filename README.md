# TesseraBio

**面向空间组学与三维显微成像的本地科研模型和分析工具**

TesseraBio 将细胞坐标、分子读数和显微图像转成可查询的细胞邻域、组织分区与三维表面。研究者可以从一个细胞出发，检查其周围的细胞组成，也可以沿连续光学切面追踪结构，在三维表面切换标记，并回到原始体素核对读数。

这里是 TesseraBio 的正式公开发布仓库，持续维护推理代码、权重、配套工具、版本记录和使用文档。当前公开版 **v0.6.0** 处于研发阶段，可在本地 CPU 上运行。不同输入有相应的模型和标定要求。

[下载当前版本](https://github.com/lzllget5154321-gif/TesseraBio/releases/latest)　·　[安装与首次运行](docs/quickstart.md)　·　[接入自己的样本](docs/data.md)　·　[模型与适用范围](docs/model.md)　·　[更新记录](CHANGELOG.md)

![TesseraBio 本地查看器，左侧为实测双通道图像，右侧为同一视野的三维核表面](docs/cells3d.png)

## 选择入口

| 你手上的数据 | 运行入口 | 得到的结果 |
|---|---|---|
| 单个视野的细胞坐标和 4 项或 12 项蛋白强度 | `protein` | 肿瘤与 B 细胞分数、邻居列表、有向邻接和局部组成 |
| 已配准的空间转录组成像切片，按固定面板提供 381 个基因计数 | `rna` | 九类节点分数、切片内图推理和物理半径内的三维邻域汇总 |
| 已标定的膜、核双通道荧光体积 | `cells3d` | 核候选、体积、触边状态、三角网格和表面双通道读值 |
| 符合当前小鼠胚胎协议的膜荧光体积 | `embryo` | 三维网络的界面分数、细胞分区、未触边对象表面 |

图模型使用共享图层和两个任务头，同时提供参数量相同的独立图层对照。胚胎膜分区由一组局部三维网络完成，双通道核示例使用经典分割。四个入口都生成可以离线打开的交互结果、数值文件和校验清单。输入之间的空间对应关系需要有实测依据。

## 体验三维查看器

下载 [离线演示包](https://github.com/lzllget5154321-gif/TesseraBio/releases/download/v0.6.0/TesseraBio-offline.zip)，解压后用浏览器打开任一页面。查看现有结果无需安装 Python。

- **cells3d.html**　选中 6 号核，拖动表面并切换通道。在第 33 层的 x = 112、y = 73 处，膜信号为 1,361，核信号为 7,635。层号与坐标从 0 开始。
- **embryo.html**　沿深度查看实测膜荧光、分区边界与三维表面。这个裁块共有 96 个分区，其中 21 个未触边。
- **protein.html 和 rna.html**　点选一个细胞，检查邻居、类别分数和局部组成。这两个演示使用合成输入及实际发布的权重。

![小鼠胚胎的实测膜荧光和局部三维网络分区](docs/embryo.png)

## 运行模型

安装 Python 3.11 或以上版本，下载 [v0.6.0 源码与权重](https://github.com/lzllget5154321-gif/TesseraBio/archive/refs/tags/v0.6.0.zip)，解压后进入含有 `requirements.txt` 的目录。以下示例使用 Windows PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tesserabio check
.\.venv\Scripts\python.exe -m tesserabio demo cells3d --out runs/cells
```

用浏览器打开 `runs/cells/view.html`。切换任务时，将 `cells3d` 换成 `embryo`、`rna` 或 `protein`，并指定新的输出目录。已有结果不会被覆盖。其他系统和 wheel 安装方法见[快速入门](docs/quickstart.md)。

## 数据与验证

- [输入格式和导出字段](docs/data.md)　核对通道顺序、坐标、间距、面板和体积上限。
- [模型卡与验证范围](docs/model.md)　区分同一组织的空间留出、按患者验证、跨平台迁移和软件回放。
- [运行环境](docs/environment.md)与[复算说明](docs/verify.md)　检查权重、数值和导出结果。
- [研究图集](figures/README.md)与[结果表](results)　查看不同版本在真实标本上的表现，含失败案例和定量比较。
- [数据来源与署名](NOTICE.md)　查看样例、训练来源、图版及使用条件。

本版本用于研究。跨平台强度标定、精确的肿瘤与 B 细胞配对、全组织逐细胞超微结构还原仍有验证缺口。17 位独立患者的早期验证中，冻结模型在该平台全部弃权。详见[证据与限制](docs/model.md)。

## 项目演进

长期方向是让研究者在同一工作环境里处理组织、细胞、细胞表面及细胞外结构，在有对应依据的位置联合查看不同模态的实测值与模型预测。已发布的入口与开发中的能力见[产品路线](docs/roadmap.md)。问题反馈请附版本、操作系统、输入形状和最小可复现示例，避免上传患者资料。

[版本归档](https://github.com/lzllget5154321-gif/TesseraBio/releases)　·　[报告问题](https://github.com/lzllget5154321-gif/TesseraBio/issues)
