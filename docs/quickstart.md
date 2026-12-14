# 安装与首次运行

选择一个方式即可。离线页面适合查看已有结果。要对新数据运行推理，请用 wheel 或源码。安装依赖后，示例、模型和数据处理均在本机运行。

## 查看示例

从[版本页](https://github.com/lzllget5154321-gif/TesseraBio/releases/latest)下载 `TesseraBio-offline.zip`，完整解压。用浏览器打开 `cells3d.html` 或 `embryo.html`。GitHub 网页的源码预览不能直接运行这些页面。演示中的 `rna.html`、`protein.html` 使用合成输入。

## 安装 v0.6.0

使用 Python 3.11 或更高版本，先建立虚拟环境。Windows PowerShell 示例

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install https://github.com/lzllget5154321-gif/TesseraBio/releases/download/v0.6.0/tesserabio-0.6.0-py3-none-any.whl
.\.venv\Scripts\python.exe -m tesserabio check
.\.venv\Scripts\python.exe -m tesserabio demo embryo --out runs/embryo
```

Linux 或 macOS 终端示例

```sh
python3 -m venv .venv
.venv/bin/python -m pip install https://github.com/lzllget5154321-gif/TesseraBio/releases/download/v0.6.0/tesserabio-0.6.0-py3-none-any.whl
.venv/bin/python -m tesserabio check
.venv/bin/python -m tesserabio demo embryo --out runs/embryo
```

也可以下载[固定版本源码](https://github.com/lzllget5154321-gif/TesseraBio/archive/refs/tags/v0.6.0.zip)，在解压后的根目录用同一解释器执行 `python -m pip install -r requirements.txt`。源码包另含测试、演示、研究数据表和绘图脚本。发布时的复验平台与依赖见[环境说明](environment.md)。

## 读懂输出

`check` 核对九份资产。首次运行后，先打开 `runs/embryo/view.html`。对象列表给出触边状态，可旋转查看未触边表面。隐藏覆盖层可以检查原信号。

| 输出 | 用途 |
|---|---|
| view.html | 离线交互页面，包含样本衍生数据。分享前请核对授权 |
| manifest.json | 版本、处理参数和各输出文件的 SHA-256 |
| nodes.csv 与 graph.npz | 分子任务的逐节点分数与邻接关系 |
| labels.npy 与 objects.csv | 体积任务的实例分区、体积和触边状态 |
| surface.npz | 有适合的未触边对象时，保存一个对象的表面、物理坐标及通道采样 |
| interface.npy | 胚胎三维网络的界面分数 |

## 换成自己的数据

用对应解释器运行 `python -m tesserabio columns` 获取表头。体积输入先核实 Z、Y、X 间距和通道顺序。完整命令及各任务的校验条件见[输入指南](data.md)。

若输出目录已经存在，请换新目录，保留旧结果。邻域状态显示 `no_neighbor` 时，检查坐标单位和视野边界。表面缺失时先查看 `touches_edge`，避免把截断对象测成完整体积。
