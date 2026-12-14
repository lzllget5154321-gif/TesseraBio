# 从下载包复查结论

## 只用 Python 标准库

需要 Python 3.11 或更高版本。在解压后的仓库根目录执行

```sh
python tools/verify.py
```

脚本读取 [校验清单](../SHA256SUMS)，逐个核对发行文件，再从 CSV 重新计算三块留出、逐种子增益、MAE 配对差、参考事件分母、表面可评数量等。校验清单覆盖源代码、权重、文档、离线样例、结果表、缩略图和 PDF，不包含清单自身。

有三处容易读错的数字。

- F15、F16 的三行代表同一标本的三个切片块。主半径 30 µm 下，加入跨层边后有改善的种子数依次为 1/5、1/5、3/5。五成员分数集成后，三个块的误差均略升。
- F18a 的柱高以百分点表示。公开表只提供排序后取四位小数的图上高度，移除了患者编号和对应顺序。F19 提供实测方向计数和模型覆盖。这两项均见 [plot_details.json](../results/plot_details.json)。
- F24 的分母分别为全部完整核、命中对象、可算表面的配对对象。一个被漏检的核没有表面距离。核对时请同时读取 hits、miss 和 surfaces。

## 运行模型测试

先按 [首页](../README.md) 安装依赖，在 PowerShell 执行

```powershell
$env:TESSERA_FULL_TEST='1'
python -m unittest discover -s tests -v
```

完整模式运行九项测试，含真实荧光栈。Linux 或 macOS 可运行 `TESSERA_FULL_TEST=1 python -m unittest discover -s tests -v`。另可用 `python -m tesserabio check` 快速核验两组图权重、五个三维网络和两个实测数组。各项测试详见 [测试代码](../tests/test_public.py)。

## 重新生成论文候选图

[绘图脚本](../tools/redraw.py) 可直接生成 F01、F02、F10、F14–F27，共 17 张。四张显微图从真实数组重新分割和取样，13 张统计图从冻结的绘图表与汇总数重新生成。其余十张依赖仓库外的原始视野和配准文件，可对照 [图注与出处](../figures/README.md) 复查。

安装 [绘图依赖](../requirements-figures.txt)，并确认系统装有支持中文的字体。先重画一张数据图和一张真实标本图，输出目录必须尚未存在。

```sh
python -m pip install -r requirements-figures.txt
python tools/redraw.py --out runs/preview --pdf 1 15
python tools/verify.py --redrawn runs/preview
```

不指定图号会生成全部 17 张。F10 调用五个三维网络，运行时间较长。

```sh
python tools/redraw.py --out runs/plates --pdf
python tools/verify.py --redrawn runs/plates
```

PNG 对照的是独立高清原图，网页预览使用更低的分辨率。在 [复验环境](environment.md) 配合 Arial、Microsoft YaHei、Matplotlib 3.10.9、pandas 2.3.3、Numba 0.65.1 时，17 张高清 PNG 的 SHA-256 与 [记录](../results/replot_sha256.json) 完全相符。字体或绘图库变化会改变文件字节，请分别判断数值是否相同、外观是否相同。

## 本地记录的适用范围

[迁移检查](../results/replay.json) 记录开发输入的数值差异和四个离线页面的浏览器检查。BERN12 为 1,095 个细胞，XRSPACE 为 665 个，XJOINT 为 19,078 个。两种图层配置均在已有开发输入上回放。两个三维样例分别比较标签，另检查 6 号核表面坐标及各通道取样。四个页面在断网浏览器中运行。开发表和人工回执未随包分发。

校验文件和重绘证明结果可以回查。若要评估新中心和新平台上的泛化，需要另有参考标注、事先冻结的判定规则及独立样本。
