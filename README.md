# TesseraBio

**肿瘤细胞邻域识别与三维组织重建** · 医学人工智能课程研究 · 本地推理版 0.6.0

从一张切片上选中一个肿瘤细胞，它周围有哪些细胞？换到相邻切面，还能追踪哪些结构？这里分别用细胞坐标与分子读数估计邻域组成，用连续成像重建可回查的三维表面。

[查看 27 张图及图注](figures/README.md)　·　[下载高清图集 PDF](https://raw.githubusercontent.com/lzllget5154321-gif/TesseraBio/v0.6.0/figures/TesseraBio.pdf)　·　[下载本版 ZIP](https://github.com/lzllget5154321-gif/TesseraBio/archive/refs/tags/v0.6.0.zip)　·　[重新生成 17 张图](docs/verify.md)　·　[模型与验证](docs/model.md)　·　[数据出处](NOTICE.md)

![细胞膜、细胞核实测荧光及同一体积的核候选表面](figures/F27.png)

*同一双通道体积的光学切面与三维核表面。膜信号和核信号来自独立通道。图中网格表示分割得到的核候选。原始观测来自 Allen Institute for Cell Science，图版由本项目绘制。*

## 三分钟复查一个结果

1. 下载上方 ZIP 并完整解压。用 Chrome、Edge 或 Firefox 打开 `examples/cells3d.html`。请在本地打开，GitHub 的文件预览只显示源码。
2. 找到 **6 号核**，将层号调到 **33**。在左图移动指针，读出 **x = 112、y = 73** 处的值。该体素属于 6 号核，膜通道为 **1,361**，核通道为 **7,635**。层号与坐标都从 0 开始。
3. 在三维视图拖动旋转，切换通道。对照 [F01](figures/F01.png) 的 P 点和 [F02](figures/F02.png) 的表面着色。再打开 `examples/embryo.html`，观察真实小鼠胚胎膜荧光与模型分区。

![离线双通道查看器实际运行界面](docs/cells3d.png)

| 离线入口 | 输入 | 可复查内容 |
|---|---|---|
| [cells3d.html](examples/cells3d.html) | 实测双通道荧光 | 22 个核候选，11 个未触边。核分割用 Otsu 与分水岭 |
| [embryo.html](examples/embryo.html) | 实测小鼠胚胎光片显微裁块 | 五个局部三维网络输出膜界面，经分水岭得到 96 个分区，21 个未触边 |
| [rna.html](examples/rna.html) | 合成坐标及 381 基因计数 | 实际运行图模型，查看节点分数、邻域组成和无邻居状态 |
| [protein.html](examples/protein.html) | 合成坐标及 12 通道强度 | 实际运行图模型，查看肿瘤与 B 细胞分数、有向邻接和邻居列表 |

这四个页面保留了推理时的交互结果，可断网查看。后两个样例用于检查接口。真实切片的结果见 [F04](figures/F04.png)、[F08](figures/F08.png) 与 [F13](figures/F13.png)。

## 在本机重新推理

解压后在项目根目录打开终端。使用 Python 3.11 或以上版本。以下为 Windows PowerShell 命令，首次安装依赖需要联网。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tesserabio check
.\.venv\Scripts\python.exe -m tesserabio demo cells3d --out runs/cells
.\.venv\Scripts\python.exe -m tesserabio demo embryo --out runs/embryo
.\.venv\Scripts\python.exe -m tesserabio demo rna --out runs/rna
.\.venv\Scripts\python.exe -m tesserabio demo protein --out runs/protein
```

每次运行新建一个目录。打开其中的 `view.html` 查看结果，`manifest.json` 记录版本和输出校验值。再次运行请选新目录。Linux 或 macOS 将解释器路径换成 `.venv/bin/python`。

[自有 CSV 与体积输入](docs/data.md) · [训练设计、证据边界与模型文件](docs/model.md) · [复算与测试](docs/verify.md)

## 研究中观察到了什么

| 问题 | 结果 | 复算材料 |
|---|---|---|
| 加入邻居有没有帮助？ | 同一息肉 809,066 个细胞，三个整块留出中，真实同层邻居的组成误差均低于打乱邻居。加入跨层边后，三块的集成误差均略有增加。 | [F15](figures/F15.png) · [F16](figures/F16.png) · [逐种子数据](results/F15_data.csv) |
| 肿瘤细胞周围 B 细胞占比能否预测？ | 伯尔尼 35 位开发患者，另一项 56 项蛋白面板实验中，30 µm 下平均绝对误差为 0.0180，对照为 0.0281。精确找对某一对细胞更难。 | [F18](figures/F18.png) · [F22](figures/F22.png) · [数据](results/F18_data.csv) |
| 换到其他平台后表现如何？ | 17 位封存患者的病理配对差可以计算。跨平台强度映射缺少标定，模型对 17 人均弃权。另一批结直肠癌 CosMx 数据中，联合模型只命中 24,786 个参考事件中的 2 个。 | [F19](figures/F19.png) · [F23](figures/F23.png) · [事件表](results/F23_data.csv) |
| 三维表面有多准？ | 另一组人源培养细胞的 19 个留出视野共 301 个完整核，经典方法命中 154 个。可算表面距离的 146 个核中，平均对称表面距离的中位数为 0.57 µm。 | [F24](figures/F24.png) · [分母与误差](results/F24_data.csv) |

![全量 RNA 的四种图输入与整块留出结果](figures/F15.png)

## 仓库内容

- [tesserabio](tesserabio) 包含 Joint13 双任务图模型、同预算对照、三维膜网络、核分割和自包含查看器。权重已随代码提供。
- [figures](figures/README.md) 收录 14 张实测与建模图、13 张数据图。[results](results) 提供用于绘图的汇总表。
- [tests](tests) 和 [tools](tools) 用于验证权重、回查实测值和复算表中结果。

公开版提供可运行的推理及查看流程。完整工作站的训练环境、受控材料、逐患者原表和人工回执留在本地。图集同时记录不同研究阶段的对照实验，各图采用的模型、样本和分母见图注。本项目用于科研与教学，尚无临床诊断性能结论。
