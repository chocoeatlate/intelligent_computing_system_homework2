# 多模态AI大模型的智能计算系统设计

《智能计算系统》第二次作业选题二。使用学校课题组的 mastlab8 对 Qwen3-VL-8B-Instruct 进行 ChartQA 图表问答实验，比较原生推理、首次访问就缓存四路视觉特征，以及第二次访问才缓存的策略。E0–E4 的原始实测来自服务器的单张 RTX 4090。

| 路径 | 内容 |
|---|---|
| study/、configs/ | 实验代码、Val pilot 及字段完整的冻结配置 |
| requirements.txt | 原实验的精确 Python 依赖版本，含 CUDA 版 PyTorch 索引 |
| manifests/ | 官方上游版本、完整文件 SHA-256、GitHub 资产及分片摘要 |
| notes/、licenses/ | 课程映射及上游许可 |
| models/ | 原模型配置、tokenizer 和权重说明 |
| data/ | 实验使用的 ChartQA Val 和 Test 原始 Parquet |
| GitHub Release | 四个原始 safetensors 的传输分片 |

[repro-offline-v1](https://github.com/chocoeatlate/intelligent_computing_system_homework2/releases/tag/repro-offline-v1) 提供原版权重。单个文件约 2.7–5.0 GB，普通 Git 提交无法容纳。恢复程序只下载缺失文件，按原文件名重组并校验 SHA-256。已随仓库提供的数据及模型配置也会做同样的完整性校验。

## 复现

使用 Linux x86_64、Python 3.11 和支持原生 BF16 的 NVIDIA GPU。原实验用单张 24 GiB RTX 4090、驱动 535.230.02 与 PyTorch 2.8.0+cu126。新机器需要已安装兼容驱动及足够显存，并支持 nvidia-smi。保存本仓库源码，进入仓库根目录，在自己的 Python 环境中执行以下命令。首次安装依赖需要对应安装包。已有离线 wheel 目录时，可使用第二条命令替代第一条。

~~~text
python -m pip install -r requirements.txt
python -m pip install --no-index --find-links /path/to/local/wheels -r requirements.txt
python -m pip check
~~~

选择以下一种输入准备方式。第一条只通过本 GitHub 仓库下载发布资产。第二条使用已下载到本地目录的 Release 权重分片，重组过程离线执行。

~~~text
python -m study.restore --download --assets release-assets
python -m study.restore --assets /path/to/downloaded/release-assets
~~~

把 GPU-UUID、批次名和 pilot 运行目录替换成本次执行的实际值。先检验一次视觉回答，E0 通过后再冻结方案，并运行完整矩阵。运行记录和生成的图表会写入本机的 runs/ 和 exports/。

~~~text
python -m study.reproduce smoke --gpu GPU-UUID
python -m study.reproduce run --stage E0 --config configs/pilot.json --gpu GPU-UUID --batch repro-val
python -m study.reproduce freeze --pilot-run runs/repro-val/E0-ACTUAL-ID --out configs/repro-frozen.json
python -m study.reproduce run --stage E1,E2 --config configs/repro-frozen.json --gpu GPU-UUID --batch repro-test
python -m study.reproduce run --stage E3 --config configs/repro-frozen.json --gpu GPU-UUID --batch repro-test
python -m study.reproduce run --stage E4 --config configs/repro-frozen.json --gpu GPU-UUID --batch repro-test
python -m study.reproduce summarize --batch repro-test
~~~

原始运行日志由服务器保留。许可与发布内容的对应关系见 [上游说明](licenses/README.md)。
