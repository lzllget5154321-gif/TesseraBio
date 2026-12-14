# 用自己的数据做一次推理

先安装 [依赖](../requirements.txt)。下列命令在解压后的根目录运行，以当前已安装依赖的 Python 为准。每次指定一个新输出目录。命令行的 `--confirm-assay` 表示操作者已经核对样本来源、通道含义、坐标系和物理标定。程序能检查数据类型和列名，无法从文件名判断染色质量。

[数据提供方、来源及许可](../NOTICE.md) · [模型设计与验证](model.md)

## 细胞表

输入为带标题行的 UTF-8 CSV。使用逗号分隔，保留下面的列序。先运行 `python -m tesserabio columns` 可打印三套完整表头。坐标是实测或已配准的微米值。每张表按非负整数 id 严格递增排列，最大 9,007,199,254,740,991。单表上限 220 MB。

### 蛋白

一张表只放一个视野的 10 至 50,000 个细胞。输入实际测得的强度。四项和十二项表头分别为

```text
id,x_um,y_um,CD20,CD68,CD8,panCK
id,x_um,y_um,CD20,CD3,CD68,CD4,CD8,CD163,HLA-DR,Ki67,Cytokeratin,CD45,CD31,Vimentin
```

CD20 与上皮通道各自都要有变化。发生通道缺失时请保留缺失记录，停止该表的推理。用零填满未经检测的通道会改变模型含义。接近裁块边缘时，图只能反映可见的邻居。

```sh
python -m tesserabio protein cells.csv --confirm-assay --out runs/p1
python -m tesserabio protein cells.csv --confirm-assay --arm private --out runs/p1-ref
```

在 `nodes.csv` 中，`probB` 与 `probT` 分别是 B 细胞和肿瘤细胞的分数。此处 T 代表 tumor。每个起点最多连接 30 µm 内的六个近邻。模型先判 B 类，再在其他细胞中判肿瘤起点。起点满足肿瘤条件且存在 B 邻居时，`event` 为 1。精确邻接评估还需要核对邻居的身份。`frac` 按邻接阈值计算 B 邻居比例，`composition` 使用单独为占比误差确定的阈值。阈值详见 [schema.json](../tesserabio/schema.json)。

### RNA

输入已经放入同一物理坐标系的局部切片。每行依次为 `id,x_um,y_um,section,z_um` 和 [固定序列](../tesserabio/schema.json) 中的 381 个基因的原始非负整数计数。每个 section 只有一个 Z 值，不同切片的 Z 值不同。不能把层号直接当成微米。上限 30,000 个细胞、256 张切片。高密度半径图设有内存上限。

```sh
python -m tesserabio rna registered.csv --confirm-assay --out runs/r1
```

同一切片的邻居参与节点预测。然后在已配准的 XYZ 坐标系里，对 30 µm 内其他细胞的九类分数取均值。表中 `node_*` 为自身分数，`composition_*` 为周围细胞的平均分数。带 `unknown` 的列保留为一类。没有邻居的节点标为 `no_neighbor`，组成留空。

两类表都输出 `graph.npz`、`nodes.csv` 和 `view.html`。在蛋白图中，`g` 存放零基行号，−1 表示空位。RNA 图的 `ptr` 和 `idx` 使用 CSR 行指针和零基列索引。可用 `numpy.load(..., allow_pickle=False)` 读取。

## 三维成像

输入为单一数值数组的 NumPy `.npy`，文件不超过 60 MB。请先从原始元数据核实轴和体素间距。以下命令里的间距仅用于相应标定。体素坐标从 0 开始。

| 入口 | 输入与尺寸 | 物理间距 |
|---|---|---|
| cells3d | ZCYX，C0 膜、C1 核，uint8 或 uint16。单通道不超过 700 万体素 | Z、Y、X 分别以 µm 表示，XY 等间距 |
| embryo | ZYX，uint8，小鼠胚胎膜荧光。各轴至少 16，不超过 1,200 万体素 | 仅适用 1.0、0.295、0.295 µm 及对应协议 |

```sh
python -m tesserabio cells3d local.npy --spacing 0.29 0.26 0.26 --confirm-assay --out runs/v1
python -m tesserabio embryo membrane.npy --spacing 1 0.295 0.295 --confirm-assay --out runs/v2
```

`labels.npy` 保留全部分区。胚胎另存 `interface.npy`。先在 `objects.csv` 查看编号、体积与触边状态。未触边对象才提供闭合表面。默认保存一个对象的 `surface.npz`，要指定编号，可在命令中添加 `--object 6` 并换用新目录。预览最多取 100 个未触边对象，并限制显示顶点数。没有合适的对象时不输出表面文件。

`xyz_um` 是物理坐标，`zyx_float` 是原数组内的连续位置，`faces` 是三角面索引，`intensity` 是各顶点三线性采样的原始通道值。表面采样和整像素点读数的坐标精度不同。

![小鼠胚胎膜荧光、三维分区及物理坐标查看器](embryo.png)

所有输入及输出在本机处理。`view.html` 内含样本衍生数据，体积页还含原通道数值。分享前须另行确认数据授权和隐私要求。
