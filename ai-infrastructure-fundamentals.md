# AI Infrastructure 基础知识完全指南

本文档详细介绍AI基础设施的核心概念、架构设计和最佳实践。

## 目录

- [什么是AI Infrastructure](#什么是ai-infrastructure)
- [核心组件详解](#核心组件详解)
- [训练基础设施](#训练基础设施)
- [推理部署架构](#推理部署架构)
- [数据基础设施](#数据基础设施)
- [扩展策略](#扩展策略)
- [可观测性与监控](#可观测性与监控)

---

## 什么是AI Infrastructure

### 定义

AI Infrastructure（AI基础设施）是支持机器学习和人工智能应用的完整技术栈，涵盖从数据处理到模型部署的所有环节。

### 为什么重要

**挑战**：
- 深度学习模型越来越大（GPT-3: 1750亿参数，GPT-4更大）
- 训练数据规模指数增长（ImageNet: 1400万图片 → WebImage: 数十亿图片）
- 计算需求暴涨（训练一个大模型可能需要数千个GPU数月时间）
- 生产部署复杂（低延迟、高吞吐、可扩展）

**AI Infrastructure的作用**：
- 使大规模训练成为可能
- 优化资源利用率
- 加速开发周期
- 确保生产可靠性
- 降低运营成本

### 与传统IT基础设施的区别

| 维度 | 传统IT | AI Infrastructure |
|------|--------|------------------|
| **计算密集度** | 中等 | 极高（GPU/TPU密集） |
| **数据量** | GB-TB级 | TB-PB级 |
| **工作负载** | 可预测 | 波动大（训练vs推理） |
| **延迟要求** | 毫秒-秒级 | 微秒-毫秒级（推理）|
| **迭代速度** | 周-月 | 天-周（快速实验）|
| **资源使用** | 持续稳定 | 突发密集 |

---

## 核心组件详解

### 1. 计算层（Compute Layer）

**GPU（Graphics Processing Units）**

GPU是深度学习的主要加速器：

**为什么GPU适合深度学习？**
```
深度学习 = 大量矩阵乘法

例如：神经网络前向传播
input (1024维) × weight matrix (1024×2048) = output (2048维)

CPU方式：
- 顺序计算
- 高时钟频率
- 少量核心（8-64核）
→ 处理这个乘法：较慢

GPU方式：
- 并行计算
- 低时钟频率
- 大量核心（5000+核）
→ 处理这个乘法：快100-1000倍
```

**主流GPU对比**：

| GPU型号 | VRAM | 适用场景 | 价格范围 |
|---------|------|---------|---------|
| **NVIDIA T4** | 16GB | 推理、小模型训练 | $2000 |
| **NVIDIA A10** | 24GB | 中型模型（<13B参数）| $5000 |
| **NVIDIA A100** | 40/80GB | 大模型训练 | $10000-15000 |
| **NVIDIA H100** | 80GB | 超大模型、最快训练 | $25000-30000 |

**实际应用示例**：
```python
# 单GPU训练
import torch

model = MyModel().cuda()  # 移到GPU
optimizer = torch.optim.Adam(model.parameters())

for batch in dataloader:
    inputs, labels = batch
    inputs = inputs.cuda()  # 数据移到GPU
    labels = labels.cuda()

    outputs = model(inputs)  # GPU上计算
    loss = criterion(outputs, labels)

    loss.backward()  # GPU上反向传播
    optimizer.step()
```

**TPU（Tensor Processing Units）**

Google设计的专用AI芯片：

**TPU vs GPU**：
```
TPU优势：
✓ 专为矩阵运算优化
✓ 能效更高（性能/功耗比）
✓ 与TensorFlow深度集成
✓ 云端大规模部署成本低

TPU劣势：
✗ 只通过Google Cloud访问
✗ 生态系统较小
✗ 灵活性略低于GPU

使用建议：
- Google Cloud用户 → 优先考虑TPU
- 其他云/本地部署 → GPU
- 研究探索 → GPU（生态好）
- 大规模生产 → 对比成本后决定
```

**CPU在AI中的角色**

虽然不如GPU快，CPU仍然重要：

**适用场景**：
1. **数据预处理**：读取、解析、增强数据
2. **轻量级推理**：小模型（<50M参数）
3. **批处理**：非实时预测
4. **特征工程**：复杂的数据转换
5. **协调任务**：调度、监控、日志

**示例 - CPU推理**：
```python
# 部署轻量级模型到CPU（节省成本）
import torch

model = SmallModel()  # 不调用.cuda()
model.eval()  # 设为推理模式

# CPU推理
with torch.no_grad():
    output = model(input_data)  # 在CPU上运行
```

---

### 2. 存储层（Storage Layer）

**存储需求**：
```
AI项目的存储需求：

1. 训练数据集
   - ImageNet：150GB
   - LAION-5B：240TB（图文对）
   - 视频数据：可达PB级

2. 模型检查点
   - GPT-3 (175B参数)：约350GB（FP16）
   - 每个epoch保存 → 数TB空间

3. 中间数据
   - 特征缓存
   - 预处理结果
   - 日志和指标

4. 模型版本
   - 实验模型 × N
   - A/B测试版本
   - 回滚备份
```

**存储类型**：

**对象存储（Object Storage）**

最常用的AI数据存储：

**特点**：
```
✓ 海量存储（EB级）
✓ 高可用性（99.999%）
✓ 成本低（$0.01-0.05/GB/月）
✓ HTTP访问
✓ 版本控制
✗ 延迟较高（毫秒级）
✗ 不支持随机写入
```

**主要服务**：
- AWS S3
- Google Cloud Storage
- Azure Blob Storage
- MinIO（开源自建）

**使用示例**：
```python
# 从S3加载训练数据
import boto3
import torch

s3 = boto3.client('s3')

# 下载数据集
s3.download_file(
    'my-ml-bucket',
    'datasets/imagenet/train.tar',
    '/tmp/train.tar'
)

# 或者直接流式读取
from smart_open import open

for line in open('s3://my-ml-bucket/data.jsonl'):
    data = json.loads(line)
    # 处理数据...
```

**块存储（Block Storage）**

高性能存储，适合训练：

**特点**：
```
✓ 低延迟（微秒级）
✓ 高IOPS（100K+）
✓ 随机读写
✓ 挂载为磁盘
✗ 容量有限（几TB）
✗ 成本较高（$0.1-0.3/GB/月）
```

**使用场景**：
```
1. 训练时的数据缓存
   S3 → 下载到本地SSD → 训练

2. 检查点存储
   模型保存到本地SSD → 定期上传S3

3. 数据库存储
   向量数据库、特征存储
```

**分布式文件系统**

大规模集群的选择：

**HDFS（Hadoop Distributed File System）**：
```
优势：
- 成熟稳定
- 与Spark深度集成
- 自动副本管理

缺点：
- 配置复杂
- 小文件性能差

适用：大数据+AI混合场景
```

**Alluxio**：
```
分布式缓存层：
S3/HDFS → Alluxio（内存/SSD缓存）→ GPU训练

优势：
- 加速重复访问
- 跨存储统一接口
- 数据本地性优化

Spark → Alluxio → 数据源
PyTorch → Alluxio → 数据源
```

**Lustre**：
```
高性能并行文件系统：
- 超高吞吐（100+ GB/s）
- 专为HPC设计
- AWS FSx for Lustre

适用：超大规模训练集群
```

---

### 3. 网络层（Network Layer）

**为什么网络重要？**

分布式训练的瓶颈常常是网络：

```
场景：8个GPU训练ResNet-50

每个iteration：
1. 前向传播（本地GPU）
2. 反向传播（本地GPU）
3. 梯度同步（网络传输）← 瓶颈！
4. 参数更新（本地GPU）

梯度大小：
ResNet-50有25M参数
FP32: 25M × 4字节 = 100MB
FP16: 25M × 2字节 = 50MB

8个GPU all-reduce：
每GPU发送：50MB
总网络流量：50MB × 8 = 400MB

如果网络带宽1Gbps（125MB/s）：
传输时间：400MB / 125MB/s = 3.2秒

如果GPU计算只需0.5秒：
网络成为主要瓶颈！
```

**高速集群网络**

**InfiniBand**：
```
专为HPC/AI设计的网络技术

规格：
- 带宽：200-400 Gbps
- 延迟：<1微秒
- RDMA（远程直接内存访问）

优势：
✓ 超低延迟
✓ GPU Direct RDMA（跳过CPU）
✓ 成熟的HPC生态

成本：
高（网卡$1000+，交换机很贵）

使用者：
大型AI实验室、云厂商
Meta：24,576个H100用InfiniBand连接
```

**RoCE（RDMA over Converged Ethernet）**：
```
在以太网上实现RDMA

优势：
- 利用现有以太网基础设施
- 成本低于InfiniBand
- 400 Gbps带宽

权衡：
延迟略高于InfiniBand（仍<10微秒）

适用：
成本敏感的中大规模集群
```

**NCCL（NVIDIA Collective Communications Library）**

GPU通信的标准库：

```python
# PyTorch中的分布式训练
import torch.distributed as dist

# 初始化（自动使用NCCL）
dist.init_process_group(backend='nccl')

# All-reduce梯度
# NCCL自动优化通信模式
for param in model.parameters():
    dist.all_reduce(param.grad)

# NCCL优化：
# - Ring All-Reduce算法
# - GPU Direct（绕过CPU）
# - 多轨传输（并行通路）
```

**数据网络层**

存储到计算的网络：

```
架构：
对象存储(S3) ←→ 负载均衡器 ←→ GPU集群

优化：
1. 数据预取
   while training on batch N:
       prefetch batch N+1

2. 多连接
   并行下载多个文件

3. 本地缓存
   S3 → 本地SSD → GPU

4. 压缩传输
   网络 → 解压 → GPU
```

---

### 4. 机器学习框架（ML Frameworks）

**PyTorch vs TensorFlow**

| 维度 | PyTorch | TensorFlow |
|------|---------|------------|
| **设计哲学** | Python-first | Graph-first |
| **易用性** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **动态图** | 原生支持 | TF 2.0后支持 |
| **部署** | TorchServe, ONNX | TF Serving（成熟）|
| **移动端** | PyTorch Mobile | TFLite（更好）|
| **研究** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **生产** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **社区** | 学术界主导 | 工业界主导 |

**选择建议**：
```
PyTorch：
✓ 研究项目
✓ 快速原型
✓ 需要动态计算图
✓ NLP任务（Hugging Face生态）

TensorFlow：
✓ 生产部署
✓ 移动/边缘设备
✓ 大规模分布式训练
✓ 需要严格版本化
```

**JAX - 高性能计算**

```python
# JAX的核心优势：自动微分 + XLA编译

import jax
import jax.numpy as jnp

def loss_fn(params, x, y):
    predictions = model(params, x)
    return jnp.mean((predictions - y) ** 2)

# 自动求梯度
grad_fn = jax.grad(loss_fn)
grads = grad_fn(params, x_batch, y_batch)

# JIT编译（XLA）
@jax.jit
def train_step(params, x, y):
    grads = jax.grad(loss_fn)(params, x, y)
    return params - 0.01 * grads

# 自动向量化
vectorized_train = jax.vmap(train_step, in_axes=(None, 0, 0))

优势：
- 性能接近手写CUDA
- 代码简洁（NumPy风格）
- 自动并行化
```

**框架特性对比**：

```
自动微分：
PyTorch: torch.autograd
TensorFlow: tf.GradientTape
JAX: jax.grad

分布式训练：
PyTorch: DistributedDataParallel (DDP)
TensorFlow: tf.distribute.Strategy
JAX: jax.pmap

模型保存：
PyTorch: torch.save (pickle格式)
TensorFlow: SavedModel (protobuf)
JAX: checkpoint库

部署格式：
PyTorch: ONNX, TorchScript
TensorFlow: SavedModel, TFLite
JAX: TensorFlow (转换后)
```

---

## 训练基础设施

### 模式1：单节点GPU工作负载

**适用场景**：
- 模型参数 < 1B
- 数据集 < 100GB
- 训练时间 < 1周
- 预算有限

**架构**：
```
┌─────────────────────────────┐
│      单节点服务器              │
│  ┌──────┐ ┌──────┐ ┌──────┐ │
│  │ GPU1 │ │ GPU2 │ │ GPU4 │ │
│  └──────┘ └──────┘ └──────┘ │
│  ┌──────────────────────┐   │
│  │   NVLink桥接         │   │
│  └──────────────────────┘   │
│  ┌──────────────────────┐   │
│  │   本地SSD (2TB)      │   │
│  └──────────────────────┘   │
└─────────────────────────────┘
```

**代码示例**：
```python
# PyTorch DataParallel（简单但效率较低）
model = MyModel()
model = nn.DataParallel(model, device_ids=[0, 1, 2, 3])
model = model.cuda()

# 训练循环不变
for batch in dataloader:
    outputs = model(batch)  # 自动分布到4个GPU
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
```

**优化技巧**：
```
1. 使用NVLink（GPU间通信加速）
   - 带宽：300-600 GB/s（vs PCIe的16-32 GB/s）

2. 本地SSD缓存
   - 避免重复从网络下载数据
   - 使用tmpfs（内存文件系统）更快

3. 混合精度训练
   from torch.cuda.amp import autocast, GradScaler

   scaler = GradScaler()
   for batch in dataloader:
       with autocast():  # FP16前向传播
           output = model(input)
           loss = criterion(output, target)
       scaler.scale(loss).backward()  # 缩放梯度
       scaler.step(optimizer)
       scaler.update()

   # 效果：
   # - 速度提升：2-3倍
   # - 内存减半：可训练更大模型
   # - 精度：几乎无损失
```

---

### 模式2：分布式多节点训练

**什么时候需要多节点？**

```
单节点瓶颈：
1. GPU内存不够
   - GPT-3 (175B参数)需要约350GB显存
   - 单个A100最多80GB → 至少需要5个GPU

2. 训练时间太长
   - 单机训练3个月 vs 8机训练2周

3. 数据集过大
   - 无法fit到单机存储

4. 吞吐量需求
   - 需要更高的samples/sec
```

**架构示例**：
```
┌──────────────────────────────────────┐
│         Master Node (Rank 0)         │
│  4x A100 GPUs + NVLink               │
└──────────────────────────────────────┘
           ↕ InfiniBand (400Gbps)
┌──────────────────────────────────────┐
│         Worker Node (Rank 1)         │
│  4x A100 GPUs + NVLink               │
└──────────────────────────────────────┘
           ↕ InfiniBand
┌──────────────────────────────────────┐
│         Worker Node (Rank 2)         │
│  4x A100 GPUs + NVLink               │
└──────────────────────────────────────┘
           ↕ InfiniBand
┌──────────────────────────────────────┐
│         Worker Node (Rank 3)         │
│  4x A100 GPUs + NVLink               │
└──────────────────────────────────────┘

总计：16个A100 GPUs (1280GB显存)
```

**分布式训练模式**：

**数据并行（Data Parallelism）**

最常用的模式：

```python
# PyTorch DistributedDataParallel（推荐）
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# 初始化进程组
dist.init_process_group(backend='nccl', world_size=16)

# 包装模型
model = MyModel().cuda()
model = DDP(model)

# DistributedSampler确保每个GPU处理不同数据
from torch.utils.data.distributed import DistributedSampler
sampler = DistributedSampler(dataset)
dataloader = DataLoader(dataset, sampler=sampler)

# 训练循环
for epoch in range(num_epochs):
    sampler.set_epoch(epoch)  # 确保每个epoch打乱不同
    for batch in dataloader:
        outputs = model(batch)
        loss = criterion(outputs, labels)
        loss.backward()  # DDP自动同步梯度
        optimizer.step()
```

**工作流程**：
```
每个iteration：

1. 数据分发
   Batch size = 512
   16个GPU → 每个GPU处理32样本

2. 前向传播（并行，各GPU独立）
   GPU0: 计算32样本的loss
   GPU1: 计算32样本的loss
   ...
   GPU15: 计算32样本的loss

3. 反向传播（并行）
   每个GPU计算本地梯度

4. 梯度同步（通信）
   All-Reduce操作
   每个GPU获得平均梯度

5. 参数更新（并行）
   所有GPU用相同梯度更新
   → 保持模型同步
```

**模型并行（Model Parallelism）**

模型太大，单GPU放不下：

```python
# 简单的模型并行（手动分割）
class SplitModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 前半部分在GPU 0
        self.layer1 = nn.Linear(1000, 1000).cuda(0)
        self.layer2 = nn.Linear(1000, 1000).cuda(0)

        # 后半部分在GPU 1
        self.layer3 = nn.Linear(1000, 1000).cuda(1)
        self.layer4 = nn.Linear(1000, 100).cuda(1)

    def forward(self, x):
        x = x.cuda(0)
        x = self.layer1(x)
        x = self.layer2(x)

        x = x.cuda(1)  # 移动到GPU 1
        x = self.layer3(x)
        x = self.layer4(x)
        return x

# 问题：GPU利用率低（pipeline bubble）
```

**管道并行（Pipeline Parallelism）**

改进的模型并行：

```
朴素模型并行：
GPU0: [■■■■■] [空闲] [空闲] [空闲]
GPU1: [空闲] [■■■■■] [空闲] [空闲]
GPU2: [空闲] [空闲] [■■■■■] [空闲]
GPU3: [空闲] [空闲] [空闲] [■■■■■]

Pipeline并行（micro-batching）：
将batch分成4个micro-batch：

GPU0: [■1][■2][■3][■4][后向1][后向2][后向3][后向4]
GPU1: [空][■1][■2][■3][■4][后向1][后向2][后向3]
GPU2: [空][空][■1][■2][■3][■4][后向1][后向2]
GPU3: [空][空][空][■1][■2][■3][■4][后向1]

提升：GPU利用率从25% → 75%+
```

**实现（使用DeepSpeed）**：
```python
from deepspeed.pipe import PipelineModule

# 定义层
layers = [
    nn.Linear(1000, 1000),
    nn.ReLU(),
    nn.Linear(1000, 1000),
    nn.ReLU(),
    # ... 100层
]

# 自动分割到4个GPU
model = PipelineModule(
    layers=layers,
    num_stages=4,  # 4个GPU
    partition_method='uniform'
)

# 自动pipeline并行训练
engine, _, _, _ = deepspeed.initialize(
    model=model,
    config=config_dict
)
```

---

## 推理部署架构

### 推理与训练的区别

| 维度 | 训练 | 推理 |
|------|------|------|
| **计算强度** | 极高 | 相对较低 |
| **延迟要求** | 秒-小时 | 毫秒级 |
| **吞吐量** | 有限 | 需要高 |
| **硬件** | GPU必需 | GPU/CPU均可 |
| **成本** | 一次性 | 持续性（关键）|

**实际案例**：
```
GPT-3推理成本估算：

假设：
- 100M日活用户
- 每用户每天10次查询
- 总计：10亿次推理/天

单次推理成本（A100）：
- 延迟：2秒
- GPU成本：$2/小时
- 单GPU: 1800次推理/小时
- 成本：$2 / 1800 = $0.0011/次

每天成本：
10亿 × $0.0011 = $110万/天
→ 年成本：$4亿

优化目标：
降低延迟、提高吞吐、减少成本！
```

### 模型优化技术

**量化（Quantization）**

将FP32模型转为INT8：

```python
# PyTorch量化
import torch.quantization

# 1. 量化感知训练（QAT）
model = MyModel()
model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
model_prepared = torch.quantization.prepare_qat(model)

# 训练（会学习量化参数）
train(model_prepared)

# 转换为INT8
model_quantized = torch.quantization.convert(model_prepared)

# 效果：
# - 模型大小：减少4倍（32bit → 8bit）
# - 速度：提升2-4倍
# - 精度损失：通常<1%
```

**剪枝（Pruning）**

移除不重要的权重：

```python
import torch.nn.utils.prune as prune

# 对Linear层剪枝
prune.l1_unstructured(
    module.layer1,
    name="weight",
    amount=0.5  # 移除50%权重
)

# 结构化剪枝（移除整个通道）
prune.ln_structured(
    module.conv1,
    name="weight",
    amount=0.3,
    n=2,  # L2范数
    dim=0  # 输出通道维度
)

# 效果：
# - 计算量减少30-50%
# - 模型大小减少
# - 需要fine-tune恢复精度
```

**知识蒸馏（Knowledge Distillation）**

用大模型教小模型：

```python
# Teacher模型（大）
teacher = BigModel().eval()

# Student模型（小）
student = SmallModel()

# 蒸馏损失
def distillation_loss(student_logits, teacher_logits, labels, T=4, alpha=0.5):
    # 软标签损失（从teacher学习）
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction='batchmean'
    ) * (T * T)

    # 硬标签损失（从真实标签学习）
    hard_loss = F.cross_entropy(student_logits, labels)

    return alpha * soft_loss + (1 - alpha) * hard_loss

# 训练student
for batch in dataloader:
    student_out = student(batch)
    with torch.no_grad():
        teacher_out = teacher(batch)

    loss = distillation_loss(student_out, teacher_out, labels)
    loss.backward()
    optimizer.step()

# 效果：
# - Student速度快10倍（参数少90%）
# - 精度接近Teacher（损失2-5%）
```

### 推理服务部署

**TensorFlow Serving**

```bash
# 导出SavedModel
python
import tensorflow as tf

model.save('models/my_model/1')  # 版本1

# 启动TF Serving
docker run -p 8501:8501 \
  --mount type=bind,source=$(pwd)/models,target=/models \
  tensorflow/serving \
  --model_name=my_model
```

**REST API调用**：
```python
import requests
import json

data = {"instances": [[1.0, 2.0, 3.0]]}
response = requests.post(
    'http://localhost:8501/v1/models/my_model:predict',
    data=json.dumps(data)
)
predictions = response.json()['predictions']
```

**TorchServe**

```bash
# 1. 打包模型
torch-model-archiver \
  --model-name resnet50 \
  --version 1.0 \
  --model-file model.py \
  --serialized-file resnet50.pth \
  --handler image_classifier \
  --export-path model_store

# 2. 启动服务
torchserve --start \
  --model-store model_store \
  --models resnet50=resnet50.mar

# 3. 推理
curl http://localhost:8080/predictions/resnet50 \
  -T image.jpg
```

**NVIDIA Triton**

多框架支持：

```
model_repository/
├── resnet50_pytorch/
│   ├── config.pbtxt
│   └── 1/
│       └── model.pt
├── bert_tensorflow/
│   ├── config.pbtxt
│   └── 1/
│       └── model.savedmodel/
└── gpt2_onnx/
    ├── config.pbtxt
    └── 1/
        └── model.onnx
```

**config.pbtxt示例**：
```protobuf
name: "resnet50_pytorch"
platform: "pytorch_libtorch"
max_batch_size: 8

input [
  {
    name: "input__0"
    data_type: TYPE_FP32
    dims: [ 3, 224, 224 ]
  }
]

output [
  {
    name: "output__0"
    data_type: TYPE_FP32
    dims: [ 1000 ]
  }
]

instance_group [
  {
    count: 4
    kind: KIND_GPU
  }
]

# 动态批处理
dynamic_batching {
  max_queue_delay_microseconds: 100
}
```

---

## 数据基础设施

### 特征存储（Feature Store）

**为什么需要Feature Store？**

**问题**：
```
没有Feature Store的情况：

训练时：
Data → Feature Engineering → Model训练

推理时：
Data → Feature Engineering（重新计算！）→ 推理

问题：
1. 训练/推理不一致（Training-Serving Skew）
2. 重复计算浪费
3. 特征难以复用
4. 无法保证新鲜度
```

**Feature Store解决方案**：

**Feast（推荐开源方案）**

```python
from feast import FeatureStore, Entity, Feature, FeatureView
from feast.value_type import ValueType
from datetime import timedelta

# 定义实体
user = Entity(name="user_id", value_type=ValueType.INT64)

# 定义特征视图
user_features = FeatureView(
    name="user_features",
    entities=["user_id"],
    ttl=timedelta(days=1),
    features=[
        Feature(name="age", dtype=ValueType.INT64),
        Feature(name="country", dtype=ValueType.STRING),
        Feature(name="purchases_30d", dtype=ValueType.INT64),
    ],
    online=True,
    batch_source=...  # 批数据源
)

# 使用
fs = FeatureStore(repo_path=".")

# 在线推理：获取特征
features = fs.get_online_features(
    features=[
        "user_features:age",
        "user_features:purchases_30d"
    ],
    entity_rows=[{"user_id": 12345}]
).to_dict()

# 离线训练：获取历史特征
training_df = fs.get_historical_features(
    entity_df=entities_df,
    features=[
        "user_features:age",
        "user_features:purchases_30d"
    ]
).to_df()
```

**架构**：
```
         ┌─────────────┐
         │ Batch Data  │
         │ (Spark/SQL) │
         └──────┬──────┘
                │
         ┌──────▼──────┐
         │   Feast     │
         │   Registry  │
         └──────┬──────┘
                │
      ┌─────────┴─────────┐
      │                   │
┌─────▼──────┐    ┌──────▼─────┐
│  Offline   │    │   Online   │
│  Store     │    │   Store    │
│ (S3/BQ)    │    │ (Redis/DDB)│
└─────┬──────┘    └──────┬─────┘
      │                   │
      │                   │
┌─────▼──────┐    ┌──────▼─────┐
│  Training  │    │  Inference │
│  Pipeline  │    │   Service  │
└────────────┘    └────────────┘
```

---

## 扩展策略

### 水平扩展vs垂直扩展

**垂直扩展（Scale Up）**：
```
更强的硬件：
1个节点 4×V100 → 1个节点 8×A100

优势：
✓ 配置简单
✓ 通信快（NVLink）
✓ 无需分布式代码

劣势：
✗ 成本高（单机性能天花板）
✗ 单点故障风险
✗ 扩展有上限

适用：中小规模项目
```

**水平扩展（Scale Out）**：
```
更多的机器：
1个节点 8×A100 → 10个节点 80×A100

优势：
✓ 无限扩展
✓ 成本效益好
✓ 容错性强

劣势：
✗ 配置复杂
✗ 通信开销大
✗ 需要分布式优化

适用：大规模生产系统
```

### Auto-Scaling策略

**基于指标的自动伸缩**：

```yaml
# Kubernetes HPA配置
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: inference-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: model-inference
  minReplicas: 2
  maxReplicas: 20
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Custom
    custom:
      metricName: requests_per_second
      targetValue: 1000
  behavior:
    scaleUp:
      stabilizationWindowSeconds: 60
      policies:
      - type: Percent
        value: 100  # 每次扩容翻倍
        periodSeconds: 60
    scaleDown:
      stabilizationWindowSeconds: 300  # 5分钟稳定期
      policies:
      - type: Pods
        value: 1  # 每次缩容1个pod
        periodSeconds: 60
```

---

## 可观测性与监控

### 监控指标

**系统级指标**：
```python
# Prometheus + Grafana
from prometheus_client import Counter, Histogram, Gauge

# GPU使用率
gpu_utilization = Gauge('gpu_utilization_percent',
                        'GPU utilization',
                        ['gpu_id'])

# 推理延迟
inference_latency = Histogram('inference_latency_seconds',
                              'Inference latency')

# 吞吐量
inference_count = Counter('inference_total',
                          'Total inferences')

# 记录指标
with inference_latency.time():
    output = model(input)
inference_count.inc()
```

**模型性能监控**：
```python
# 监控模型drift
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

report = Report(metrics=[
    DataDriftPreset(),
])

report.run(
    reference_data=train_data,
    current_data=production_data
)

if report.as_dict()['metrics'][0]['result']['dataset_drift']:
    alert("Model drift detected!")
    trigger_retraining()
```

---

**本文档总结了AI Infrastructure的核心概念和最佳实践。**

**来源**：整合自Splunk、RudderStack、Nexla等权威技术博客

**最后更新**：2026-05-29
