# 多模态AI大模型的智能计算系统设计

《智能计算系统》第二次作业选题二。具体选题为 **面向 Qwen3-VL-8B-Instruct 图表问答的跨请求视觉特征缓存设计**。报告讨论同一张图被反复提问时，哪些计算可以复用。仓库提供原模型的单图问答示例，运行时使用 Transformers 的标准推理流程。

[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) 是一个稠密多模态指令模型。视觉编码器提取图像信息，合并器将它转换成语言模型可用的向量。Qwen3 解码器结合这些向量和问题文字，逐步生成回答。模型结构见 [Qwen3-VL 技术报告](https://arxiv.org/abs/2511.21631v2)。

## 仓库结构

| 文件或目录 | 用途 |
|---|---|
| [src/inference.py](src/inference.py) | 加载本地模型，处理一张图片和一条问题，输出回答 |
| [data/example.png](data/example.png) | ChartQA 验证集第 1 条记录的原图，供示例直接读取 |
| [requirements.txt](requirements.txt) | Python 依赖及 CUDA 版 PyTorch 安装源 |
| [src/restore.py](src/restore.py) | 从 GitHub Release 或本地分片恢复四个原版权重文件 |
| [models/](models/) | 模型配置、图像处理器、分词器、对话模板和权重放置位置 |
| [manifests/](manifests/) | 上游版本、文件列表及权重分片清单 |
| [data/](data/) | 示例图与保留的 ChartQA 原始 Val、Test 数据。示例无需读取 Parquet |
| [licenses/](licenses/) | 模型和数据的来源及许可 |

## 环境与安装

在仓库根目录使用 Linux、Python 3.11 和支持 BF16 的 NVIDIA GPU。示例在学校课题组的服务器上使用单张 24 GB RTX 4090 运行。需要兼容 CUDA 12.6 版 PyTorch 的驱动。大图和长回答会占用更多显存。

```bash
python -m pip install -r requirements.txt
```

如已备好全部依赖的离线安装包，可改用 `python -m pip install --no-index --find-links /path/to/wheels -r requirements.txt`。

## 准备模型权重

仓库已包含 [指定版本](manifests/model-revision.txt) 的配置和分词器。四个原始 safetensors 文件存放在 [GitHub Release](https://github.com/chocoeatlate/intelligent_computing_system_homework2/releases/tag/repro-offline-v1)。首次运行可用以下命令从本仓库下载并重组权重。保留下载分片和重组文件时，建议准备约 40 GB 磁盘空间。

```bash
python src/restore.py --download
```

已有分片时，将 Release 中的 36 个权重分片放在同一目录，使用以下离线命令。两种方式都会按清单核对文件，把四个权重文件放在 `models/<版本号>/` 的配置文件旁。

```bash
python src/restore.py --assets /path/to/release-assets
```

已有完整模型目录时可以跳过恢复步骤，在推理命令中加上 `--model-dir /path/to/Qwen3-VL-8B-Instruct`。推理过程只读取本地文件。

## 单图问答

直接执行 `python src/inference.py` 会使用示例图、默认问题和第 0 张可见 GPU。也可以像下面这样显式指定输入和设备。

```bash
python src/inference.py --image data/example.png --question "图中蓝色折线在哪一年达到最高点？只回答年份。" --gpu 1
```

这次在服务器上得到的回答为 `2006`。只有一张可见显卡时，请使用 `--gpu 0`。换成自己的图片和问题时，可用 `--max-new-tokens` 指定回答长度上限。

```bash
python src/inference.py --image /path/to/chart.png --question "这张图的横轴表示什么？" --gpu 0 --max-new-tokens 128
```

## 报告中的 DLP 设计思路

同图换题时，视觉编码器的输入可以保持不变。方案由 CPU 在主存中管理图片标识、访问顺序和字节数，GPU 在显存中成组保留主视觉特征和三路 DeepStack 特征。可按场景选择首次或再次访问时写入，空间不足时先淘汰最久未使用的条目。新问题仍需按自己的图像位置和文本完成图文融合与回答生成。跨请求复用只在报告中讨论，`src/inference.py` 每次都调用原模型处理图片。
