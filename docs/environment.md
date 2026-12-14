# 复验环境

发布前在 Windows 上用 Python 3.14.5、NumPy 2.4.4、SciPy 1.17.1、scikit-image 0.26.0 和 ONNX Runtime 1.26.0 做 CPU 推理。浏览器核对用 Playwright 1.60.0 驱动 Chromium，在断网条件下打开本地页面。浏览器自动化工具只用于验收。

`requirements.txt` 列出可安装范围。下列版本是本次核对用的组合，其他 Python 版本可能需要选择相应的二进制包。

```text
numpy==2.4.4
scipy==1.17.1
scikit-image==0.26.0
onnxruntime==1.26.0
```

本地复验时限制 OMP、MKL 和 OpenBLAS 的线程数可减少并发导致的资源占用。三维膜分支使用 ONNX Runtime 的 CPU 执行提供程序。安装依赖后，示例、权重、页面脚本和数据均随本版提供。运行时无需调用外部推理服务。

若对象号或表面统计发生变化，先核对资产 SHA-256、依赖版本、通道顺序及轴间距。不同浮点实现可能改变接近阈值的少量预测。可复算输入相同与独立样本上的识别精度是两项不同检查，详见 [验证说明](verify.md)。
