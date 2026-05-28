# MLOps 工具完全指南

本文档详细介绍59个AI基础设施工具的实际使用方法和最佳实践。

## 目录

- [分布式训练工具](#分布式训练工具)
- [模型服务部署](#模型服务部署)
- [MLOps平台](#mlops平台)
- [数据管理工具](#数据管理工具)
- [优化工具](#优化工具)
- [基础设施即代码](#基础设施即代码)
- [云平台服务](#云平台服务)

---

## 分布式训练工具

### 1. Horovod - 分布式深度学习框架

**简介**：Uber开发的分布式训练框架，支持TensorFlow、Keras、PyTorch

**核心特性**：
- Ring-AllReduce算法（高效梯度同步）
- 自动GPU发现
- 简单的API（最小代码改动）
- 支持混合精度训练

**快速上手**：

**安装**：
```bash
# 使用pip安装
pip install horovod

# 或使用conda（推荐，包含MPI）
conda install -c conda-forge horovod
```

**PyTorch示例**：
```python
import torch
import horovod.torch as hvd

# 1. 初始化Horovod
hvd.init()

# 2. 固定GPU
torch.cuda.set_device(hvd.local_rank())

# 3. 创建模型
model = MyModel().cuda()

# 4. 包装optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
optimizer = hvd.DistributedOptimizer(
    optimizer,
    named_parameters=model.named_parameters()
)

# 5. 广播初始参数（确保所有worker同步）
hvd.broadcast_parameters(model.state_dict(), root_rank=0)
hvd.broadcast_optimizer_state(optimizer, root_rank=0)

# 6. 训练循环（代码几乎不变）
for epoch in range(epochs):
    for batch in dataloader:
        optimizer.zero_grad()
        output = model(batch)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()  # Horovod自动同步梯度

# 7. 只在rank 0保存模型
if hvd.rank() == 0:
    torch.save(model.state_dict(), 'model.pth')
```

**运行**：
```bash
# 单机4 GPU
horovodrun -np 4 -H localhost:4 python train.py

# 多机（2台机器，各4 GPU）
horovodrun -np 8 -H server1:4,server2:4 python train.py

# 使用MPI（更灵活）
mpirun -np 8 \
  -bind-to none -map-by slot \
  -x NCCL_DEBUG=INFO \
  python train.py
```

**性能优化技巧**：
```python
# 1. 梯度压缩（减少通信量）
optimizer = hvd.DistributedOptimizer(
    optimizer,
    named_parameters=model.named_parameters(),
    compression=hvd.Compression.fp16  # FP16压缩
)

# 2. 梯度累积（等效更大batch size）
optimizer.zero_grad()
for i in range(accumulation_steps):
    output = model(batch[i])
    loss = criterion(output, labels[i]) / accumulation_steps
    loss.backward()
optimizer.step()

# 3. 动态loss scaling（混合精度）
scaler = torch.cuda.amp.GradScaler()
with torch.cuda.amp.autocast():
    output = model(input)
    loss = criterion(output, target)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**实际案例 - 训练ResNet-50**：
```python
# 完整示例
import horovod.torch as hvd
from torchvision import datasets, transforms, models

hvd.init()
torch.cuda.set_device(hvd.local_rank())

# 数据加载（每个worker处理部分数据）
train_dataset = datasets.ImageNet(
    'data',
    transform=transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
)

train_sampler = torch.utils.data.distributed.DistributedSampler(
    train_dataset,
    num_replicas=hvd.size(),
    rank=hvd.rank()
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=256 // hvd.size(),  # 全局batch=256，分配到各GPU
    sampler=train_sampler
)

# 模型
model = models.resnet50().cuda()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1 * hvd.size())
optimizer = hvd.DistributedOptimizer(optimizer, named_parameters=model.named_parameters())

hvd.broadcast_parameters(model.state_dict(), root_rank=0)

# 训练
for epoch in range(90):
    train_sampler.set_epoch(epoch)  # 确保每个epoch打乱不同
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()

        if batch_idx % 100 == 0 and hvd.rank() == 0:
            print(f'Epoch {epoch}, Loss: {loss.item()}')

# 效果：
# 单GPU：3天训练完成
# 8 GPU（Horovod）：10小时训练完成
# 加速比：~7.2x（理想8x，有通信开销）
```

---

### 2. Ray - 通用分布式计算框架

**简介**：UC Berkeley开发，不只是分布式训练，还支持强化学习、超参数调优、数据处理

**核心概念**：

```python
import ray

# 初始化Ray集群
ray.init()

# 1. Remote Functions（分布式函数）
@ray.remote
def heavy_computation(x):
    # 这个函数会在远程worker执行
    import time
    time.sleep(1)
    return x * x

# 并行执行
results = ray.get([heavy_computation.remote(i) for i in range(10)])
# 10个任务并行执行，只需1秒（而不是10秒）

# 2. Actors（有状态的分布式类）
@ray.remote
class Counter:
    def __init__(self):
        self.value = 0

    def increment(self):
        self.value += 1
        return self.value

# 创建actor
counter = Counter.remote()

# 调用方法
ray.get(counter.increment.remote())  # 返回1
ray.get(counter.increment.remote())  # 返回2
```

**分布式训练（Ray Train）**：

```python
from ray import train
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer

def train_func(config):
    # 每个worker执行的训练函数
    model = create_model()
    optimizer = torch.optim.Adam(model.parameters())

    # Ray自动处理分布式
    model = train.torch.prepare_model(model)
    dataloader = train.torch.prepare_data_loader(dataloader)

    for epoch in range(config["epochs"]):
        for batch in dataloader:
            output = model(batch)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            # 报告指标
            train.report({"loss": loss.item()})

# 配置训练
trainer = TorchTrainer(
    train_func,
    train_loop_config={"epochs": 10},
    scaling_config=ScalingConfig(
        num_workers=4,  # 4个GPU
        use_gpu=True
    )
)

# 执行
result = trainer.fit()
```

**超参数调优（Ray Tune）**：

```python
from ray import tune
from ray.tune.schedulers import ASHAScheduler

def train_model(config):
    model = create_model(
        lr=config["lr"],
        batch_size=config["batch_size"],
        hidden_size=config["hidden_size"]
    )
    # 训练并返回指标
    accuracy = train_and_evaluate(model)
    return {"accuracy": accuracy}

# 定义搜索空间
search_space = {
    "lr": tune.loguniform(1e-5, 1e-1),
    "batch_size": tune.choice([32, 64, 128, 256]),
    "hidden_size": tune.choice([128, 256, 512])
}

# 早停调度器
scheduler = ASHAScheduler(
    max_t=100,  # 最大epoch
    grace_period=10,  # 至少训练10 epoch
    reduction_factor=2
)

# 运行调优
analysis = tune.run(
    train_model,
    config=search_space,
    num_samples=20,  # 尝试20组参数
    scheduler=scheduler,
    resources_per_trial={"gpu": 1}
)

# 获取最佳配置
best_config = analysis.best_config
print(f"Best config: {best_config}")
print(f"Best accuracy: {analysis.best_result['accuracy']}")
```

**实际应用 - 强化学习**：

Ray原本就是为强化学习设计的：

```python
from ray.rllib import algorithms

# 创建PPO训练器
algo = algorithms.PPO(
    env="CartPole-v1",
    config={
        "num_workers": 8,  # 8个并行环境
        "num_gpus": 1,
        "framework": "torch",
    }
)

# 训练
for i in range(100):
    result = algo.train()
    print(f"Episode {i}: reward={result['episode_reward_mean']}")

# 保存模型
algo.save("/tmp/ppo_cartpole")
```

---

## 模型服务部署

### 3. TensorFlow Serving

**架构**：
```
Client (HTTP/gRPC)
     ↓
TF Serving (C++)
     ↓
Model (SavedModel格式)
```

**导出模型**：
```python
# TensorFlow 2.x
model = create_model()
model.fit(x_train, y_train)

# 保存为SavedModel
model.save('models/my_model/1')  # 版本号1

# 目录结构：
# models/my_model/
# └── 1/
#     ├── saved_model.pb
#     ├── variables/
#     │   ├── variables.data
#     │   └── variables.index
#     └── assets/
```

**Docker部署**：
```bash
# 拉取TF Serving镜像
docker pull tensorflow/serving

# 启动服务
docker run -p 8501:8501 \
  --mount type=bind,source=$(pwd)/models,target=/models \
  -e MODEL_NAME=my_model \
  -t tensorflow/serving

# 健康检查
curl http://localhost:8501/v1/models/my_model
```

**调用API**：
```python
import requests
import json
import numpy as np

# REST API
data = {
    "signature_name": "serving_default",
    "instances": [[1.0, 2.0, 3.0, 4.0]]
}

response = requests.post(
    'http://localhost:8501/v1/models/my_model:predict',
    json=data
)

predictions = response.json()['predictions']

# gRPC（更快）
from tensorflow_serving.apis import predict_pb2
from tensorflow_serving.apis import prediction_service_pb2_grpc
import grpc

channel = grpc.insecure_channel('localhost:8500')
stub = prediction_service_pb2_grpc.PredictionServiceStub(channel)

request = predict_pb2.PredictRequest()
request.model_spec.name = 'my_model'
request.model_spec.signature_name = 'serving_default'

# 设置输入
request.inputs['input'].CopyFrom(
    tf.make_tensor_proto([1.0, 2.0, 3.0, 4.0])
)

# 调用
result = stub.Predict(request, 10.0)  # 10秒超时
```

**版本管理**：
```bash
# 多版本部署
models/my_model/
├── 1/  # 旧版本
├── 2/  # 当前版本
└── 3/  # 新版本（金丝雀发布）

# 配置文件
echo '
model_config_list {
  config {
    name: "my_model"
    base_path: "/models/my_model"
    model_platform: "tensorflow"
    model_version_policy {
      specific {
        versions: 2  # 只serve版本2
      }
    }
  }
}
' > models.config

# 启动时指定配置
docker run -p 8501:8501 \
  --mount type=bind,source=$(pwd)/models,target=/models \
  --mount type=bind,source=$(pwd)/models.config,target=/config/models.config \
  -t tensorflow/serving \
  --model_config_file=/config/models.config
```

**性能优化**：
```bash
# 批处理配置
echo '
max_batch_size { value: 128 }
batch_timeout_micros { value: 1000 }
max_enqueued_batches { value: 100 }
num_batch_threads { value: 8 }
' > batching.config

# 启动时启用
docker run ... \
  --mount type=bind,source=$(pwd)/batching.config,target=/config/batching.config \
  -t tensorflow/serving \
  --enable_batching=true \
  --batching_parameters_file=/config/batching.config
```

---

### 4. TorchServe

**打包模型**：

```bash
# 1. 准备模型文件
# model.py - 模型定义
# model.pth - 训练好的权重

# 2. 编写handler（可选，使用默认或自定义）
# custom_handler.py

# 3. 打包成.mar文件
torch-model-archiver \
  --model-name resnet50 \
  --version 1.0 \
  --model-file model.py \
  --serialized-file resnet50.pth \
  --handler image_classifier \
  --extra-files index_to_name.json \
  --export-path model_store
```

**自定义Handler**：
```python
# custom_handler.py
from ts.torch_handler.base_handler import BaseHandler
import torch
from torchvision import transforms

class CustomHandler(BaseHandler):
    def __init__(self):
        super().__init__()
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess(self, requests):
        """预处理输入"""
        images = []
        for req in requests:
            image = req.get("data") or req.get("body")
            # 解码图片
            from PIL import Image
            import io
            img = Image.open(io.BytesIO(image))
            # 转换
            img_tensor = self.transform(img)
            images.append(img_tensor)

        return torch.stack(images)

    def inference(self, data):
        """推理"""
        with torch.no_grad():
            return self.model(data)

    def postprocess(self, inference_output):
        """后处理"""
        probabilities = torch.nn.functional.softmax(inference_output, dim=1)
        top5_prob, top5_catid = torch.topk(probabilities, 5)

        results = []
        for i in range(len(top5_catid)):
            result = {
                'predictions': [
                    {
                        'class': self.mapping[str(top5_catid[i][j].item())],
                        'probability': top5_prob[i][j].item()
                    }
                    for j in range(5)
                ]
            }
            results.append(result)

        return results
```

**启动服务**：
```bash
# 安装
pip install torchserve torch-model-archiver

# 启动
torchserve --start \
  --ncs \  # no config snapshot
  --model-store model_store \
  --models resnet50=resnet50.mar

# 注册额外模型（运行时）
curl -X POST "http://localhost:8081/models?url=resnet50.mar&initial_workers=4"

# 调整worker数量
curl -X PUT "http://localhost:8081/models/resnet50?min_worker=2&max_worker=8"
```

**批处理推理**：
```python
# 在handler中实现批处理
class BatchingHandler(BaseHandler):
    def handle(self, data, context):
        """
        data: list of requests
        context: request context
        """
        # TorchServe自动批处理
        batch_size = len(data)

        # 预处理所有请求
        processed = [self.preprocess(req) for req in data]
        input_batch = torch.stack(processed)

        # 批量推理
        output_batch = self.inference(input_batch)

        # 后处理
        results = [self.postprocess(out) for out in output_batch]

        return results
```

**Kubernetes部署**：
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: torchserve
spec:
  replicas: 3
  selector:
    matchLabels:
      app: torchserve
  template:
    metadata:
      labels:
        app: torchserve
    spec:
      containers:
      - name: torchserve
        image: pytorch/torchserve:latest
        ports:
        - containerPort: 8080  # 推理端口
        - containerPort: 8081  # 管理端口
        resources:
          limits:
            nvidia.com/gpu: 1
          requests:
            memory: "4Gi"
            cpu: "2"
        volumeMounts:
        - name: model-store
          mountPath: /models
      volumes:
      - name: model-store
        persistentVolumeClaim:
          claimName: model-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: torchserve
spec:
  selector:
    app: torchserve
  ports:
  - name: inference
    port: 8080
    targetPort: 8080
  - name: management
    port: 8081
    targetPort: 8081
  type: LoadBalancer
```

---

## MLOps平台

### 5. MLflow - 端到端ML生命周期管理

**四大组件**：

**1. Tracking（实验追踪）**

```python
import mlflow
import mlflow.pytorch

# 设置实验
mlflow.set_experiment("mnist_experiments")

# 开始run
with mlflow.start_run(run_name="resnet_v1"):
    # 记录参数
    mlflow.log_param("learning_rate", 0.001)
    mlflow.log_param("batch_size", 128)
    mlflow.log_param("optimizer", "Adam")

    # 训练模型
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader)
        val_acc = validate(model, val_loader)

        # 记录指标
        mlflow.log_metric("train_loss", train_loss, step=epoch)
        mlflow.log_metric("val_accuracy", val_acc, step=epoch)

    # 记录模型
    mlflow.pytorch.log_model(model, "model")

    # 记录artifact
    mlflow.log_artifact("confusion_matrix.png")

# 查看实验
# mlflow ui
# 访问 http://localhost:5000
```

**2. Projects（可复现的运行）**

```yaml
# MLproject文件
name: mnist_training

conda_env: conda.yaml

entry_points:
  main:
    parameters:
      learning_rate: {type: float, default: 0.001}
      epochs: {type: int, default: 10}
    command: "python train.py --lr {learning_rate} --epochs {epochs}"
```

```yaml
# conda.yaml
name: mnist_env
channels:
  - defaults
dependencies:
  - python=3.9
  - pip
  - pip:
    - torch==2.0.0
    - mlflow==2.3.0
```

**运行项目**：
```bash
# 本地运行
mlflow run . -P learning_rate=0.01 -P epochs=20

# 从Git运行
mlflow run https://github.com/user/repo.git -P learning_rate=0.01

# 在远程运行（Kubernetes）
mlflow run . --backend kubernetes \
  --backend-config kubernetes_config.json
```

**3. Models（模型管理）**

```python
# 注册模型
mlflow.register_model(
    model_uri="runs:/<run_id>/model",
    name="mnist_classifier"
)

# 版本管理
from mlflow.tracking import MlflowClient
client = MlflowClient()

# 转换到production
client.transition_model_version_stage(
    name="mnist_classifier",
    version=3,
    stage="Production"
)

# 加载production模型
model_uri = "models:/mnist_classifier/Production"
model = mlflow.pytorch.load_model(model_uri)

# 推理
predictions = model(input_data)
```

**4. Model Registry（模型仓库）**

```
模型生命周期：
None → Staging → Production → Archived

工作流：
1. 训练 → 自动注册到None
2. 评估 → 转移到Staging
3. A/B测试 → 转移到Production
4. 新版本上线 → 旧版本Archived
```

**实际案例 - CI/CD集成**：

```python
# train.py
import mlflow

# 训练并记录
with mlflow.start_run() as run:
    model = train_model()
    accuracy = evaluate(model)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.pytorch.log_model(model, "model")

    # 如果超过阈值，自动注册
    if accuracy > 0.95:
        model_uri = f"runs:/{run.info.run_id}/model"
        mlflow.register_model(model_uri, "production_model")

# deploy.py（CI/CD pipeline调用）
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 获取最新的staging模型
latest_versions = client.get_latest_versions(
    "production_model",
    stages=["Staging"]
)

if latest_versions:
    version = latest_versions[0].version

    # 部署前测试
    if integration_test_pass(version):
        # 转到production
        client.transition_model_version_stage(
            name="production_model",
            version=version,
            stage="Production"
        )
        # 触发部署
        deploy_to_k8s(version)
```

---

### 6. Kubeflow - Kubernetes ML工作流

**架构**：
```
Kubeflow Pipelines
├── Pipeline（DAG定义）
├── Experiment（实验组）
├── Run（单次执行）
└── Component（可复用步骤）
```

**定义Pipeline**：

```python
import kfp
from kfp import dsl

# 定义组件
@dsl.component
def preprocess_data(input_path: str, output_path: str):
    import pandas as pd
    data = pd.read_csv(input_path)
    # 预处理...
    data.to_csv(output_path, index=False)

@dsl.component(base_image='pytorch/pytorch:latest')
def train_model(
    data_path: str,
    model_path: str,
    epochs: int = 10
):
    import torch
    # 加载数据
    dataset = load_dataset(data_path)
    # 训练
    model = train(dataset, epochs=epochs)
    # 保存
    torch.save(model.state_dict(), model_path)

@dsl.component
def evaluate_model(model_path: str, test_data_path: str) -> float:
    model = load_model(model_path)
    accuracy = evaluate(model, test_data_path)
    return accuracy

# 定义Pipeline
@dsl.pipeline(
    name='MNIST Training Pipeline',
    description='End-to-end MNIST training'
)
def mnist_pipeline(
    raw_data_path: str = 's3://bucket/data.csv',
    epochs: int = 10
):
    # Step 1: 预处理
    preprocess_task = preprocess_data(
        input_path=raw_data_path,
        output_path='/data/processed.csv'
    )

    # Step 2: 训练
    train_task = train_model(
        data_path=preprocess_task.outputs['output_path'],
        model_path='/models/model.pth',
        epochs=epochs
    )

    # Step 3: 评估
    eval_task = evaluate_model(
        model_path=train_task.outputs['model_path'],
        test_data_path='/data/test.csv'
    )

    # 条件执行
    with dsl.Condition(eval_task.output > 0.95):
        deploy_task = deploy_model(
            model_path=train_task.outputs['model_path']
        )

# 编译并运行
kfp.compiler.Compiler().compile(
    pipeline_func=mnist_pipeline,
    package_path='mnist_pipeline.yaml'
)

# 提交到Kubeflow
client = kfp.Client(host='http://kubeflow.example.com')
run = client.create_run_from_pipeline_func(
    mnist_pipeline,
    arguments={'epochs': 20}
)
```

**GPU资源管理**：

```python
# 为组件分配GPU
@dsl.component(
    base_image='pytorch/pytorch:latest'
)
def train_on_gpu(data_path: str):
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MyModel().to(device)
    # 训练...

# 在pipeline中指定GPU
train_task = train_on_gpu(data_path='/data')
train_task.set_gpu_limit(1)  # 1个GPU
train_task.set_memory_limit('16G')
train_task.set_cpu_limit('4')
```

---

## 数据管理工具

### 7. DVC (Data Version Control)

**Git for Data**：

```bash
# 安装
pip install dvc

# 初始化
git init
dvc init

# 追踪大文件
dvc add data/train.csv
# 生成data/train.csv.dvc（元数据）
# 实际文件移到.dvc/cache

# 提交到Git
git add data/train.csv.dvc data/.gitignore
git commit -m "Add training data"

# 配置远程存储
dvc remote add -d myremote s3://mybucket/dvc-storage
dvc push  # 上传到S3

# 其他人获取数据
git clone repo
dvc pull  # 从S3下载数据
```

**Pipeline管理**：

```yaml
# dvc.yaml
stages:
  prepare:
    cmd: python prepare.py
    deps:
      - data/raw.csv
    outs:
      - data/prepared.csv

  train:
    cmd: python train.py
    deps:
      - data/prepared.csv
      - train.py
    params:
      - train.learning_rate
      - train.epochs
    outs:
      - model.pkl
    metrics:
      - metrics.json:
          cache: false

  evaluate:
    cmd: python evaluate.py
    deps:
      - model.pkl
      - data/test.csv
    metrics:
      - eval_metrics.json:
          cache: false
```

**运行Pipeline**：
```bash
# 运行整个pipeline
dvc repro

# 只运行特定stage
dvc repro train

# 对比实验
dvc params diff
dvc metrics diff
```

**实验追踪**：

```bash
# 运行实验
dvc exp run -n "experiment1" -S train.learning_rate=0.001

# 对比实验
dvc exp show

# 应用最佳实验
dvc exp apply experiment1
dvc push
```

---

## 优化工具

### 8. NVIDIA TensorRT

**模型优化流程**：

```
PyTorch/TensorFlow模型
    ↓
ONNX格式
    ↓
TensorRT优化
    ↓
优化后的引擎（.plan文件）
    ↓
推理（快2-10倍）
```

**PyTorch → ONNX → TensorRT**：

```python
import torch
import torch.onnx

# 1. 导出ONNX
model = torch.load('model.pth')
model.eval()

dummy_input = torch.randn(1, 3, 224, 224).cuda()
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    }
)

# 2. 使用TensorRT优化
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

# 解析ONNX
with open("model.onnx", 'rb') as model_file:
    parser.parse(model_file.read())

# 配置优化
config = builder.create_builder_config()
config.max_workspace_size = 1 << 30  # 1GB
config.set_flag(trt.BuilderFlag.FP16)  # 启用FP16

# 构建引擎
engine = builder.build_engine(network, config)

# 保存引擎
with open("model.plan", "wb") as f:
    f.write(engine.serialize())

# 3. 推理
import pycuda.autoinit
import pycuda.driver as cuda

# 分配内存
input_shape = (1, 3, 224, 224)
output_shape = (1, 1000)

h_input = cuda.pagelocked_empty(np.prod(input_shape), dtype=np.float32)
h_output = cuda.pagelocked_empty(np.prod(output_shape), dtype=np.float32)
d_input = cuda.mem_alloc(h_input.nbytes)
d_output = cuda.mem_alloc(h_output.nbytes)

# 创建stream
stream = cuda.Stream()

# 创建context
context = engine.create_execution_context()

# 推理
def infer(image):
    np.copyto(h_input, image.ravel())
    cuda.memcpy_htod_async(d_input, h_input, stream)
    context.execute_async_v2(
        bindings=[int(d_input), int(d_output)],
        stream_handle=stream.handle
    )
    cuda.memcpy_dtoh_async(h_output, d_output, stream)
    stream.synchronize()
    return h_output

# 性能对比
# PyTorch FP32：10ms/image
# TensorRT FP32：3ms/image (3.3x faster)
# TensorRT FP16：1.5ms/image (6.7x faster)
```

---

本文档基于awesome-ai-infrastructure项目整理

**最后更新**：2026-05-29
