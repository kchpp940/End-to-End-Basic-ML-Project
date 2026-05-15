from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


FEATURE_SCHEMA = {
    'gender': {
        'type': 'categorical',
        'label': '性别',
        'required': True,
        'valid_values': ['male', 'female'],
        'valid_labels': ['男', '女']
    },
    'race_ethnicity': {
        'type': 'categorical',
        'label': '种族',
        'required': True,
        'valid_values': ['group A', 'group B', 'group C', 'group D', 'group E'],
        'valid_labels': ['A组', 'B组', 'C组', 'D组', 'E组']
    },
    'parental_level_of_education': {
        'type': 'categorical',
        'label': '父母教育程度',
        'required': True,
        'valid_values': [
            "associate's degree", "bachelor's degree", "high school",
            "master's degree", "some college", "some high school"
        ],
        'valid_labels': ['副学士学位', '学士学位', '高中', '硕士学位', '大学在读', '高中在读']
    },
    'lunch': {
        'type': 'categorical',
        'label': '午餐类型',
        'required': True,
        'valid_values': ['free/reduced', 'standard'],
        'valid_labels': ['免费/减免', '标准']
    },
    'test_preparation_course': {
        'type': 'categorical',
        'label': '备考课程',
        'required': True,
        'valid_values': ['none', 'completed'],
        'valid_labels': ['未参加', '已完成']
    },
    'reading_score': {
        'type': 'numerical',
        'label': '阅读分数',
        'required': True,
        'min': 0,
        'max': 100
    },
    'writing_score': {
        'type': 'numerical',
        'label': '写作分数',
        'required': True,
        'min': 0,
        'max': 100
    }
}

FEATURE_ORDER = [
    'gender', 'race_ethnicity', 'parental_level_of_education',
    'lunch', 'test_preparation_course', 'reading_score', 'writing_score'
]

ERROR_TYPES = {
    'missing': '缺失字段',
    'invalid_category': '类别值不合法',
    'out_of_range': '分数越界',
    'invalid_number': '不是有效数字'
}


def get_feature_names() -> List[str]:
    return FEATURE_ORDER


def get_feature_label(feature_name: str) -> str:
    return FEATURE_SCHEMA.get(feature_name, {}).get('label', feature_name)


def get_categorical_features() -> List[str]:
    return [f for f in FEATURE_ORDER if FEATURE_SCHEMA[f]['type'] == 'categorical']


def get_numerical_features() -> List[str]:
    return [f for f in FEATURE_ORDER if FEATURE_SCHEMA[f]['type'] == 'numerical']


def get_valid_values(feature_name: str) -> Optional[List[str]]:
    return FEATURE_SCHEMA.get(feature_name, {}).get('valid_values')


def get_range(feature_name: str) -> Optional[tuple]:
    info = FEATURE_SCHEMA.get(feature_name, {})
    if info.get('type') == 'numerical':
        return (info.get('min'), info.get('max'))
    return None


def get_schema_info() -> Dict[str, Any]:
    return {
        'features': [
            {
                'name': field,
                'label': FEATURE_SCHEMA[field]['label'],
                'type': FEATURE_SCHEMA[field]['type'],
                'required': FEATURE_SCHEMA[field]['required'],
                'valid_values': FEATURE_SCHEMA[field].get('valid_values', []),
                'valid_labels': FEATURE_SCHEMA[field].get('valid_labels', []),
                'min': FEATURE_SCHEMA[field].get('min'),
                'max': FEATURE_SCHEMA[field].get('max')
            }
            for field in FEATURE_ORDER
        ],
        'feature_order': FEATURE_ORDER
    }
