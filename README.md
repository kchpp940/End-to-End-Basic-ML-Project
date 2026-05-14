# End-to-End Machine Learning Project

## 项目产物命名规范

训练完成后，`artifacts/` 目录下会生成以下文件：
- `model.pkl` - 训练好的模型文件
- `preprocessor.pkl` - 数据预处理器（用于特征编码和标准化）
- `train.csv` - 训练数据集
- `test.csv` - 测试数据集
- `data.csv` - 原始数据集副本

注意：`preprocessor.pkl` 命名必须保持一致，训练阶段保存和预测阶段加载均使用此文件名。

Data Pipeline: 
• Structured modular data pipeline using separate Python scripts for ingestion, 
validation, transformation, and storage. 
• YAML-based config management and artifact tracking with DVC. 
Model Architecture & Training: 
• Modular training loop built from scratch using scikit-learn. 
• Encapsulated models as services using OOP principles for reusability. 
Deployment/Serving Setup: 
• End-to-end pipeline containerized via Docker. 
• Integrated CI/CD workflow using GitHub Actions (automated build, test, push stages). 
• API exposure via FastAPI for production readiness. 
Monitoring/Alerting: 
• Unit test coverage for all modules. 
• GitHub Actions test logs + Docker layer caching + ML pipeline logging. 
• Ready for Prometheus/Grafana integration for runtime monitoring.
