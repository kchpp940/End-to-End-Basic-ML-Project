import pandas as pd
from typing import List, Dict, Any, Tuple
from src.Pipelines.feature_schema import (
    FEATURE_SCHEMA, FEATURE_ORDER, ERROR_TYPES
)


class BatchDataValidator:
    def __init__(self, df: pd.DataFrame, schema: Dict = FEATURE_SCHEMA, order: List[str] = FEATURE_ORDER):
        self.df = df
        self.schema = schema
        self.order = order
        self.all_results: List[Dict[str, Any]] = []

    def _check_missing(self, row: pd.Series, field: str) -> bool:
        val = row.get(field)
        return pd.isna(val) or str(val).strip() == ''

    def _check_category(self, row: pd.Series, field: str) -> str | None:
        val = row.get(field)
        if self._check_missing(row, field):
            return None
        val_str = str(val).strip().lower()
        valid_lower = [v.lower() for v in self.schema[field]['valid_values']]
        if val_str not in valid_lower:
            return str(val)
        return None

    def _check_numerical(self, row: pd.Series, field: str) -> Tuple[str | None, Any]:
        val = row.get(field)
        if self._check_missing(row, field):
            return None, None
        try:
            num = float(val)
            min_val = self.schema[field]['min']
            max_val = self.schema[field]['max']
            if num < min_val or num > max_val:
                return 'out_of_range', num
            return None, num
        except (ValueError, TypeError):
            return 'invalid_number', str(val)

    def _build_field_error(self, field: str, error_type: str, value: Any = None) -> Dict[str, Any]:
        field_info = self.schema[field]
        error = {
            'field': field,
            'field_label': field_info['label'],
            'error_type': error_type,
            'error_label': ERROR_TYPES[error_type],
            'value': value,
            'message': f"{field_info['label']} {ERROR_TYPES[error_type]}"
        }
        if value is not None:
            error['message'] += f": {value}"
        if error_type == 'out_of_range':
            error['min'] = field_info['min']
            error['max'] = field_info['max']
            error['message'] += f" (范围: {field_info['min']}-{field_info['max']})"
        if error_type == 'invalid_category':
            error['valid_values'] = field_info['valid_values']
        return error

    def validate(self) -> List[Dict[str, Any]]:
        self.all_results = []
        for idx, row in self.df.iterrows():
            row_num = idx + 2
            row_errors = []
            row_data = row.to_dict()

            for field in self.order:
                field_info = self.schema[field]

                if self._check_missing(row, field):
                    row_errors.append(self._build_field_error(field, 'missing'))
                    continue

                if field_info['type'] == 'categorical':
                    invalid_val = self._check_category(row, field)
                    if invalid_val is not None:
                        row_errors.append(self._build_field_error(field, 'invalid_category', invalid_val))

                elif field_info['type'] == 'numerical':
                    err_type, val = self._check_numerical(row, field)
                    if err_type is not None:
                        row_errors.append(self._build_field_error(field, err_type, val))

            row_result = {
                'row': row_num,
                'data': row_data,
                'is_valid': len(row_errors) == 0,
                'field_errors': row_errors,
                'error_summary': '; '.join([e['message'] for e in row_errors]) if row_errors else None
            }
            self.all_results.append(row_result)

        return self.all_results

    def get_valid_data(self) -> pd.DataFrame:
        valid_indices = [idx for idx, res in enumerate(self.all_results) if res['is_valid']]
        valid_df = self.df.loc[valid_indices].copy()
        return valid_df[self.order]

    def get_errors(self) -> List[Dict[str, Any]]:
        return [res for res in self.all_results if not res['is_valid']]

    def get_validation_result(self) -> Dict[str, Any]:
        error_count = sum(1 for res in self.all_results if not res['is_valid'])
        return {
            'total_rows': len(self.df),
            'valid_rows': len(self.df) - error_count,
            'error_rows': error_count,
            'all_results': self.all_results,
            'valid_data': self.get_valid_data()
        }
