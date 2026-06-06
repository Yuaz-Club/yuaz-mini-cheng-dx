# Yuaz-mini-Cheng DX 1B

从零训练的 972M 参数中文对话模型，基于 LCCC + NaturalConv 数据集。

## 目录结构

```
yuaz-inference/
├── infer.py              # 推理脚本（主入口）
├── model/
│   ├── config.py         # 模型配置
│   ├── model.py          # Transformer 架构
│   ├── tokenizer.py      # BPE 分词器
│   └── __init__.py
├── tokenizer/
│   ├── vocab.json
│   ├── merges.txt
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── __init__.py
└── README.md

# 模型权重文件（需要自行下载，放在 yuaz-inference/ 目录下）：
├── yuaz-1b-fp32.pth      # FP32 精度  (3.7GB)
├── yuaz-1b-fp16.pth      # FP16 精度  (1.8GB)  ← 推荐
└── yuaz-1b-int8.pth      # INT8 量化  (0.9GB)
```

## 环境要求

- Python 3.10+
- PyTorch 2.0+（CPU 版即可）
- 内存：至少 4GB（INT8）/ 8GB（FP16）/ 16GB（FP32）

### 安装依赖

```bash
# 1. 进入目录
cd yuaz-inference

# 2. 安装依赖（CPU 版 PyTorch）
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu

# 如果要用 GPU 推理，去掉 --index-url 参数即可
# pip install -r requirements.txt
```

## 快速开始

```bash
cd yuaz-inference

# 把模型权重文件放到当前目录后：

# 自动选择（优先 FP16）
python infer.py

# 指定格式
python infer.py yuaz-1b-fp32.pth
python infer.py yuaz-1b-fp16.pth
python infer.py yuaz-1b-int8.pth

# 指定格式 + 温度
python infer.py yuaz-1b-fp32.pth 0.8
```

## 对话命令

| 命令 | 说明 |
|------|------|
| `/temp 0.7` | 调整采样温度（0.1-2.0，默认 1.0） |
| `/model` | 显示模型信息 |
| `/help` | 帮助 |
| `/exit` | 退出 |

> 温度越低回复越确定，越高越随机。推荐 0.7-1.0。

## 模型格式说明

| 格式 | 文件大小 | 加载速度 | 推理速度 | 精度 |
|------|----------|----------|----------|------|
| FP32 | 3.7 GB | 慢 | 快 | 最高 |
| **FP16** | **1.8 GB** | **快** | **快** | **高** |
| INT8 | 0.9 GB | 最慢* | 快 | 略低 |

*INT8 需要解量化到 FP32，加载时多花几秒。

## 生成参数

脚本内置参数可在 `infer.py` 中修改：

```python
max_new=60       # 最大生成长度
temperature=1.0  # 采样温度
device='cpu'     # 计算设备（cpu 或 cuda）
```

如果有 CUDA GPU，脚本会自动检测并使用。

## 技术细节

- 架构：Llama-style Decoder-only Transformer
- 参数量：972M（28 层，hidden=1792，GQA 4:1）
- 词表：8192（BPE）
- 训练数据：314 万对话（LCCC 3M + NaturalConv + 身份数据）
- 训练框架：PyTorch + bfloat16 + Flash Attention
