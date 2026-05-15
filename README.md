# End-to-End Machine Learning Project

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

---

## 模型训练配置

配置文件：[`config/model_config.yaml`](config/model_config.yaml)

### 常用操作

**1. 禁用/启用模型**
```yaml
models:
  Random Forest:
    enabled: false   # 设为 false 跳过训练
    class: sklearn.ensemble.RandomForestRegressor
    params:
      n_estimators: [8, 16, 32, 64, 128, 256]
```

**2. 调整参数网格**
```yaml
  XGBRegressor:
    enabled: true
    class: xgboost.XGBRegressor
    params:
      learning_rate: [0.1, 0.05]      # 自定义搜索范围
      n_estimators: [32, 64, 128]
```

**3. 使用自定义配置文件**
```bash
python src/components/data_ingestion.py --config path/to/your_config.yaml
```

> 至少启用一个模型，否则训练直接失败。所有配置错误会在训练开始前给出明确提示。
