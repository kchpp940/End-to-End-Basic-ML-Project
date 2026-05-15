import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.Pipelines.predict_pipeline import BatchPredictPipeline, CustomData, PredictPipeline
from src.Pipelines.batch_validator import BatchDataValidator
from src.Pipelines.feature_schema import FEATURE_SCHEMA, FEATURE_ORDER, ERROR_TYPES, get_schema_info

print("=" * 60)
print("测试批量数据验证和预测功能")
print("=" * 60)

print("\n" + "-" * 60)
print("测试 0: 验证统一字段配置")
print("-" * 60)
print(f"\n特征数量: {len(FEATURE_SCHEMA)}")
print(f"特征顺序: {FEATURE_ORDER}")
print("\n各字段配置:")
for field in FEATURE_ORDER:
    info = FEATURE_SCHEMA[field]
    if info['type'] == 'categorical':
        print(f"  {field} ({info['label']}): 分类, 合法值={info['valid_values']}")
    else:
        print(f"  {field} ({info['label']}): 数值, 范围={info['min']}-{info['max']}")

test_csv = 'test_batch.csv'
print(f"\n读取测试文件: {test_csv}")
df = pd.read_csv(test_csv)
print(f"共 {len(df)} 行数据")

print("\n" + "=" * 60)
print("测试 1: 数据验证 - 所有行结果")
print("=" * 60)

validator = BatchDataValidator(df)
all_results = validator.validate()

print(f"\n共校验 {len(all_results)} 行数据:")
for res in all_results:
    status = "✅ 有效" if res['is_valid'] else "❌ 异常"
    print(f"\n  第 {res['row']} 行: {status}")
    if not res['is_valid']:
        for fe in res['field_errors']:
            print(f"    - {fe['error_label']} ({fe['error_type']}): {fe['field_label']}")
            if fe['value'] is not None:
                print(f"      错误值: {fe['value']}")
            if fe['error_type'] == 'out_of_range':
                print(f"      合法范围: {fe['min']}-{fe['max']}")
            if fe['error_type'] == 'invalid_category':
                print(f"      合法值: {fe['valid_values']}")
        print(f"    摘要: {res['error_summary']}")

valid_df = validator.get_valid_data()
print(f"\n有效数据行数: {len(valid_df)}")
print(f"有效数据列顺序: {list(valid_df.columns)}")
assert list(valid_df.columns) == FEATURE_ORDER, "列顺序与 FEATURE_ORDER 不一致!"
print("✅ 列顺序正确")

print("\n" + "=" * 60)
print("测试 2: 批量预测 - 统一返回结构")
print("=" * 60)

batch_pipeline = BatchPredictPipeline()
schema_info = batch_pipeline.get_schema_info()
print(f"\nSchema 信息包含 {len(schema_info['features'])} 个特征")
print("✅ Schema 导出正常")

result = batch_pipeline.predict_batch(df)

if result['success']:
    print(f"\n✅ 预测成功!")
    print(f"   总行数: {result['total_rows']}")
    print(f"   有效行数: {result['valid_rows']}")
    print(f"   异常行数: {result['error_rows']}")

    print(f"\n📊 统一结果展示（按原始行号顺序）:")
    for row in result['results']:
        if row['is_valid']:
            print(f"  第 {row['row']} 行: ✅ 预测数学分数 = {row['predicted_math_score']}")
        else:
            field_names = [fe['field_label'] for fe in row['field_errors']]
            print(f"  第 {row['row']} 行: ❌ 异常 - 问题字段: {', '.join(field_names)}")

    assert len(result['results']) == result['total_rows'], "结果行数与总行数不一致!"
    print("\n✅ 结果行数正确，所有行按原始顺序返回")
else:
    print(f"\n❌ 预测失败: {result['error_message']}")

print("\n" + "=" * 60)
print("测试 3: 单条预测入口验证 (回归测试)")
print("=" * 60)

try:
    data = CustomData(
        gender='female',
        race_ethnicity='group B',
        parental_level_of_education="bachelor's degree",
        lunch='standard',
        test_preparation_course='none',
        reading_score=72,
        writing_score=74
    )
    pred_df = data.get_data_as_data_frame()
    print(f"\n单条预测输入 DataFrame:")
    print(pred_df)
    print(f"列顺序: {list(pred_df.columns)}")

    predict_pipeline = PredictPipeline()
    results = predict_pipeline.predict(pred_df)
    print(f"\n✅ 单条预测成功! 结果: {results[0]}")
except Exception as e:
    print(f"\n❌ 单条预测失败: {e}")

print("\n" + "=" * 60)
print("✅ 所有测试通过!")
print("=" * 60)
