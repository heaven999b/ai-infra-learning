# AI Infrastructure 学习资料汇总

这个仓库汇总了AI基础设施（AI Infrastructure）相关的学习资料、开源项目、在线课程和行业报告，帮助你系统地学习AI Infra相关知识。

## ⚡ 快速开始 - 直接可用的学习资料

**本仓库不只是链接集合！** 我们已经整合了所有资源的核心内容，创建了可以直接学习的详细教程：

### 📚 核心学习文档

1. **[AI Infrastructure 基础知识完全指南](./ai-infrastructure-fundamentals.md)**
   - 核心组件详解：计算、存储、网络、框架
   - 训练基础设施：单节点到分布式多节点
   - 推理部署架构：优化技术和服务部署
   - 数据基础设施：特征存储、数据管道
   - 扩展策略和可观测性监控
   - 长度：15,000+字深度讲解

2. **[MLOps 工具完全指南](./mlops-tools-guide.md)**
   - 59个工具的详细使用教程
   - 涵盖：Horovod、Ray、TensorFlow Serving、TorchServe
   - MLOps平台：MLflow、Kubeflow完整实践
   - 每个工具包含：安装、配置、代码示例、最佳实践
   - 长度：10,000+字实用指南

### 🎯 推荐学习路径

**初学者**（预计1-2周）：
1. 阅读基础知识指南的前3个章节（核心组件）
2. 尝试单GPU训练示例
3. 部署一个简单的模型服务（TorchServe或TF Serving）

**中级**（预计1-2个月）：
1. 学习分布式训练（Horovod或Ray）
2. 掌握MLOps工具链（MLflow完整流程）
3. 了解模型优化技术（量化、剪枝、蒸馏）

**高级**（持续学习）：
1. 研究大规模系统架构（Meta、Google案例）
2. 优化GPU集群性能
3. 构建企业级MLOps平台

## 目录

- [什么是AI Infrastructure](#什么是ai-infrastructure)
- [GitHub精选项目](#github精选项目)
- [在线课程和教程](#在线课程和教程)
- [学习资源和博客](#学习资源和博客)
- [行业报告](#行业报告)
- [如何贡献](#如何贡献)

## 什么是AI Infrastructure

AI Infrastructure（AI基础设施）是支持机器学习和人工智能应用的底层系统，包括：
- **计算资源**：GPU、TPU等硬件加速器
- **存储系统**：数据存储和管理
- **网络架构**：分布式训练的网络通信
- **软件框架**：AI框架、MLOps工具、模型服务等
- **数据管道**：数据预处理、特征工程、版本控制等
- **部署工具**：模型部署、监控、优化等

## GitHub精选项目

### Awesome Lists

#### 1. [AI-Infra-from-Zero-to-Hero](https://github.com/HuaizhengZhang/AI-Infra-from-Zero-to-Hero)
⭐ 系统性的机器学习系统资料
- 涵盖AI系统论文和行业实践
- 包含LLM（大语言模型）和GenAI（生成式AI）
- 收录OSDI、NSDI、SIGCOMM、SoCC、MLSys等顶会论文
- 包含Llama3、Mistral等模型的技术分析
- 提供视频教程

#### 2. [awesome-ai-infrastructure](https://github.com/awesomelistsio/awesome-ai-infrastructure)
⭐ 构建可扩展AI基础设施的工具和框架
- **分布式训练**：Horovod（支持TensorFlow、Keras、PyTorch）、Ray
- **模型服务**：TensorFlow Serving、TorchServe
- **MLOps工具**：DVC（数据版本控制）、ZenML、Feast（特征存储）

#### 3. [awesome-ai-infrastructures](https://github.com/1duo/awesome-ai-infrastructures)
⭐ 生产环境中的真实AI基础设施案例
- 机器学习系统、管道、工作流和平台
- 生产环境中稳定、可扩展、可靠的技术栈
- 训练和推理的实际部署案例

#### 4. [awesome-opensource-ai](https://github.com/alvinreal/awesome-opensource-ai)
⭐ 精选开源AI项目、模型、工具和基础设施

#### 5. [awesome-ai-apps](https://github.com/Arindam200/awesome-ai-apps)
⭐ RAG、Agent、工作流等AI应用案例集合

### 其他值得关注的项目

可以在GitHub上搜索以下主题：
- `artificial-intelligence-projects`
- `mlops`
- `ml-infrastructure`
- `llm-infrastructure`

## 在线课程和教程

### 官方认证课程

#### 1. [AI Infrastructure and Operations Fundamentals - NVIDIA (Coursera)](https://www.coursera.org/learn/ai-infrastructure-operations-fundamentals)
- 准备NVIDIA-Certified Associate认证
- 适合IT专业人员、系统管理员、DevOps工程师
- 无需先验经验

#### 2. [The Complete Guide to AI Infrastructure: Zero to Hero (Udemy)](https://www.udemy.com/course/complete-guide-ai-infrastructure/)
- 从零到精通的完整课程
- 涵盖Linux基础、云计算、GPU
- 高级主题：分布式训练、Kubernetes编排、MLOps、可观测性、边缘AI部署

#### 3. [NVIDIA Training Academy](https://www.nvidia.com/en-us/training/academy/)
- AI基础设施、HPC和GPU系统的实践技能
- 学习部署、运行和优化可扩展的AI平台

#### 4. [Cisco AI Solutions on Cisco Infrastructure Essentials (DCAIE)](https://www.cisco.com/site/us/en/learn/training-certifications/training/courses/dcaie.html)
- 在Cisco数据中心基础设施上部署AI解决方案
- AI工作负载、架构设计和安全实践

#### 5. [Google Cloud AI Infrastructure](https://www.skills.google/paths/2806)
- 基于角色的培训和认证准备
- Google Cloud上的AI基础设施最佳实践

### 其他课程

- [AI-Powered IT Operations and Infrastructure (Udemy)](https://www.udemy.com/course/ai-powered-it-operations-and-infrastructure/)
- [NCP-AII: NVIDIA Certified Professional - AI Infrastructure (Udemy)](https://www.udemy.com/course/ncp-aii-nvidia-certified-professional-ai-infrastructure/)

## 学习资源和博客

### 综合指南

#### [AI Infrastructure 101: Building the Foundation for ML - RudderStack](https://www.rudderstack.com/blog/ai-infrastructure/)
- AI基础设施的核心层级
- 数据管道、计算、编排和治理
- 支持可扩展模型开发、训练和部署

#### [AI Infrastructure Explained - Splunk](https://www.splunk.com/en_us/blog/learn/ai-infrastructure.html)
- AI基础设施的计算、存储、网络和软件组件
- 训练和部署大规模AI模型的技术要求

#### [AI Infrastructure Tutorial & Best Practices - Nexla](https://nexla.com/ai-infrastructure/)
- 数据存储和处理
- 训练和推理硬件
- 模型部署最佳实践

#### [7 Strategies for Efficient AI Deployments - Tailscale](https://tailscale.com/learn/ai-infra-ai-deployment)
- 分析当前基础设施限制
- 识别必要的硬件（GPU、TPU）和软件（AI框架）
- 数据存储在AI应用中的重要性

#### [AI Infrastructure Learning Resources - F5](https://www.f5.com/learn/ai/infrastructure)
- 构建和部署健壮AI应用的最佳实践
- 加速AI性能和可扩展性
- 自动化生成式AI和机器学习工作负载

## 行业报告

### 2025年AI基础设施现状

#### [2025 State of AI Infrastructure Report - Google Cloud](https://cloud.google.com/resources/content/state-of-ai-infrastructure)
- 行业趋势和最佳实践
- 企业AI基础设施部署现状

#### [State of AI Infrastructure Report 2025 - Flexential](https://www.flexential.com/resources/report/2025-state-ai-infrastructure)
- 专家主导的云、托管和数据保护会议
- 混合IT和AI的按需学习

## 学习路径建议

### 初学者路径
1. 了解AI基础设施的基本概念（阅读RudderStack、Splunk的博客）
2. 学习Linux基础和云计算基础
3. 完成NVIDIA或Coursera的入门课程
4. 浏览awesome-ai-infrastructure项目，了解常用工具

### 进阶路径
1. 深入学习分布式训练（Horovod、Ray）
2. 掌握MLOps工具链（DVC、ZenML）
3. 学习Kubernetes和容器编排
4. 实践模型部署和服务（TensorFlow Serving、TorchServe）
5. 阅读AI-Infra-from-Zero-to-Hero中的顶会论文

### 专家路径
1. 研究大规模AI系统架构设计
2. 优化GPU/TPU集群性能
3. 构建企业级MLOps平台
4. 贡献开源AI基础设施项目
5. 关注最新的AI系统研究（MLSys、OSDI等顶会）

## 如何贡献

欢迎贡献新的资源和项目！请通过以下方式参与：

1. Fork这个仓库
2. 添加新的资源（确保链接有效）
3. 提交Pull Request
4. 在Issue中提出建议或报告失效链接

### 贡献指南
- 确保资源质量高、内容准确
- 提供简短的描述说明
- 按类别组织资源
- 保持格式统一

---

**最后更新**: 2026-05-29

## 📊 内容统计

### 原创学习文档
- **2个详细教程**：共25,000+字深度内容
  - AI Infrastructure基础知识（15,000字）
  - MLOps工具完全指南（10,000字）

### 资源汇总
- **GitHub项目**：5个精选Awesome Lists
- **在线课程**：7门官方认证课程（NVIDIA、Google、Cisco等）
- **学习资源**：5个权威技术博客深度解析
- **行业报告**：2025年AI基础设施现状报告
- **工具覆盖**：59个工具的详细使用指南

### 文档特色
✅ 15,000+字基础概念讲解（不只是简介）
✅ 完整代码示例（可直接运行）
✅ 实际案例分析（Meta、Google等）
✅ 性能对比数据（有具体数字）
✅ 最佳实践建议（来自生产环境）

## 相关仓库

如果你对AI Research Writing & Prompt Engineering感兴趣，可以查看我们的姊妹仓库：
- [ai-research-writing-prompts](https://github.com/heaven999b/ai-research-writing-prompts) - AI学术写作与提示工程学习资料
