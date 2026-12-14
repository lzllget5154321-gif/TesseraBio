# 数据来源与署名

图版由本项目从公开研究数据、配准与分割输出、预测及评分表制作。显示窗、伪彩、裁切、标尺、叠加、网格和统计汇总由本项目生成。数据提供方不对本项目的分析或模型作背书。文献图版及论文全文未随仓库分发。

## 随包提供的实测数组

- **Allen Institute for Cell Science** · [cells3d，scikit-image 数据说明](https://gitlab.com/scikit-image/data/-/blob/master/README.md) · [图像与标定](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.cells3d) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)。F01、F02、F27 和 cells3d 示例。保留两通道 uint16 数值，无损存为 NPZ。标签、表面和显示着色由本项目产生。
- **Vladyslav Bondarenko** · [Peri-implantation mouse embryos](https://doi.org/10.5281/zenodo.6546550) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。F10 和 embryo 示例。E3_first 裁块的零基 ZYX 起点为 (28, 140, 260)，形状为 (72, 128, 128)，原 uint8 值无损存为 NPZ。增加界面估计、分水岭分区、表面和查看器。

RNA 与蛋白网页样例中的输入均用固定随机种子生成。权重、真实开发视野的图版和汇总统计另有标注。

## 训练或图版所用研究

| 图号及用途 | 研究资料 | 出处与条款 |
|---|---|---|
| F03–07、F13–17、F26，RNA 图层 | HTAN Xenium-Polyp，Han 等 | [Space-map](https://doi.org/10.1038/s41592-026-03310-8) · [HTAN 数据访问](https://docs.humantumoratlas.org/data_access/introduction/) · [治理与署名](https://humantumoratlas.org/governance) |
| F18、F22、F26，伯尔尼蛋白 | Schürch 等，结直肠癌 CODEX | [Mendeley Data v1](https://doi.org/10.17632/mpjzbtfgfr.1) · [Cell](https://doi.org/10.1016/j.cell.2020.07.005) · CC BY 4.0 |
| F08、F22、F26，NeoTRIP 与 Stanford | Ranek、Greenwald 等，QUICHE | [Zenodo 14290163](https://doi.org/10.5281/zenodo.14290163) · CC BY 4.0 |
| F09，乳腺成像质谱 | Laura Kuett 等，Three-dimensional imaging mass cytometry | [Zenodo 5782846](https://doi.org/10.5281/zenodo.5782846) · [CC BY 1.0](https://creativecommons.org/licenses/by/1.0/) |
| F11，小鼠肝核荧光 | Jorge Vergara 等，NucVerse3D | [Zenodo 18517324](https://doi.org/10.5281/zenodo.18517324) · CC BY 4.0 |
| F12，体电镜局部及作者标签 | Janelia COSEM，jrc_ut21-1413-003，crop 224 | [开放数据入口](https://registry.opendata.aws/janelia-cosem/) · [Heinrich 等](https://doi.org/10.1038/s41586-021-03977-3) · CC BY 4.0 |
| F19，病理配对差汇总 | BioImage Archive，封存队列的汇总分数 | [S-BIAD2208](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2208) |
| F20–21，小鼠乳腺瘤 | Demeter Túrós 等，空间转录及蛋白观测 | [Zenodo 15096026](https://doi.org/10.5281/zenodo.15096026) · CC BY 4.0 |
| F23，跨来源精确邻接 | Ilkyu Park 等，结直肠癌 CosMx。Lena Cords 等，肺癌 IMC | [Zenodo 21844902](https://doi.org/10.5281/zenodo.21844902) · [Zenodo 7961844](https://doi.org/10.5281/zenodo.7961844) · CC BY 4.0 |
| F24，三维核分割 | Justin Sonneck 等，Allen hiPSC / bioGT | [Zenodo 8247136](https://doi.org/10.5281/zenodo.8247136) · CC BY 4.0 |
| F25，区域选择 | Lin 等，Orion CRC | [Nature Cancer](https://doi.org/10.1038/s43018-023-00576-1) |

本项目部分结果基于 Human Tumor Atlas Network（HTAN）生成的数据。感谢参与研究的患者、研究团队及 HTAN Data Coordinating Center。参见 [HTAN 引用指南](https://docs.humantumoratlas.org/data_access/citing_htan/)、[Rozenblatt-Rosen 等，Cell，2020](https://doi.org/10.1016/j.cell.2020.03.053) 与 [de Bruijn 等，Nature Methods，2025](https://doi.org/10.1038/s41592-025-02643-0)。

表中 CC BY 4.0 均指 [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)。来源许可适用于相应资料。每张图的图注和取数入口见 [图集](figures/README.md)。仓库未给全部原创代码、权重和图版统一指定再分发许可。
