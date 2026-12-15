# 多模态AI大模型的智能计算系统设计

《智能计算系统》第二次作业选题二。报告的具体选题为 **面向 Qwen3-VL-8B-Instruct 图表问答的跨请求视觉特征缓存设计**。报告从推理运行时与显存管理的角度，讨论同图换题时如何复用主视觉特征和三路 DeepStack 特征。

仓库演示 **Qwen3-VL-8B-Instruct 原模型的单图问答**。程序通过 Transformers 加载本地模型，读取一张图片和一个文字问题，输出模型生成的回答。每次调用均按原模型流程处理图片，跨请求缓存属于报告中的设计方案。

[Qwen3-VL 技术报告原文](https://arxiv.org/pdf/2511.21631v2) · [官方模型卡](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)

## 图表问答示例

图片来自 ChartQA 验证集的第 1 条记录。仓库已提供这张 PNG，运行示例只需这一张图。

![ChartQA 折线图，横轴为 2005 至 2018 年](data/example.png)

| 输入与输出 | 内容 |
|---|---|
| 中文提问 | 图中蓝色折线在哪一年达到最高点？只回答年份。 |
| 模型回答 | `2006` |

这次回答来自学校课题组服务器上的单张 RTX 4090。图中蓝线的最高点标为 56，对应横轴上的 2006 年。

## 安装依赖

在仓库根目录使用 Python 3.11。运行环境为 Linux、支持 BF16 的 NVIDIA GPU 和兼容 CUDA 12.6 版 PyTorch 的驱动。示例所用显卡有 24 GB 显存。

```bash
python -m pip install -r requirements.txt
```

已有离线安装包时，可改用 `python -m pip install --no-index --find-links /path/to/wheels -r requirements.txt`。

## 准备权重

源码包含[指定版本](manifests/model-revision.txt)的模型配置、分词器、图像处理器配置和对话模板。四个原始 safetensors 文件以 36 个分片存放在 [GitHub Release](https://github.com/chocoeatlate/intelligent_computing_system_homework2/releases/tag/repro-offline-v1)。从本仓库下载并重组权重时，建议为下载分片和重组文件共准备约 40 GB 磁盘空间。

```bash
python src/restore.py --download
```

如果已下载全部分片，把它们放在同一个目录，用下面的命令离线重组。恢复脚本按清单校验 SHA-256，将权重放到 `models/<版本号>/` 的配置文件旁。

```bash
python src/restore.py --assets /path/to/release-assets
```

已有完整模型目录时，可以跳过恢复步骤，在推理命令中加上 `--model-dir /path/to/Qwen3-VL-8B-Instruct`。

## 运行推理

直接运行以下命令即可在第 0 张可见 GPU 上使用上面的示例图和中文问题。

```bash
python src/inference.py
```

也可以指定图片、问题和设备。下面是本次运行使用的参数，只有一张可见 GPU 时请将编号改为 0。

```bash
python src/inference.py --image data/example.png --question "图中蓝色折线在哪一年达到最高点？只回答年份。" --gpu 1
```

用自己的图片提问时，可通过 `--max-new-tokens` 设置回答长度上限。

```bash
python src/inference.py --image /path/to/chart.png --question "这张图的横轴表示什么？" --gpu 0 --max-new-tokens 128
```

## 仓库结构

| 路径 | 内容 |
|---|---|
| [src/inference.py](src/inference.py) | 加载模型，处理图像与文本，生成并解码回答 |
| [src/restore.py](src/restore.py) | 下载、校验和重组原始权重 |
| [data/example.png](data/example.png) | 示例图片 |
| [models/](models/) | 模型配置、分词器、图像处理器配置、对话模板和权重位置 |
| [manifests/](manifests/) | 模型版本和权重分片清单 |
| [requirements.txt](requirements.txt) | Python 依赖 |
| [licenses/](licenses/) | 模型和图片的来源及许可 |
