import sys
from dataclasses import dataclass
from typing import Optional, Dict, Any

from src.exceptions import CustomException
from src.Pipelines.predict_pipeline import CustomData, PredictPipeline
from src.services.form_config import FormConfig, STUDENT_PERFORMANCE_FORM


@dataclass
class PredictionResult:
    success: bool
    value: Optional[float] = None
    error_message: Optional[str] = None


class PredictionService:
    def __init__(self, form_config: FormConfig = STUDENT_PERFORMANCE_FORM):
        self.form_config = form_config
        self.predict_pipeline = PredictPipeline()

    def predict_from_form(self, form_data: Dict[str, Any]) -> PredictionResult:
        try:
            validation_error = self._validate_form(form_data)
            if validation_error:
                return PredictionResult(success=False, error_message=validation_error)

            model_data, conversion_error = self._convert_form_to_model(form_data)
            if conversion_error:
                return PredictionResult(success=False, error_message=conversion_error)

            custom_data = CustomData(**model_data)

            pred_df = custom_data.get_data_as_data_frame()
            print(pred_df)
            print("Before Prediction")
            print("Mid Prediction")

            results = self.predict_pipeline.predict(pred_df)
            print("after Prediction")

            return PredictionResult(success=True, value=results[0])

        except CustomException as e:
            return PredictionResult(
                success=False,
                error_message=f"Prediction service error: {str(e)}"
            )
        except Exception as e:
            return PredictionResult(
                success=False,
                error_message=f"Unexpected error during prediction: {str(e)}"
            )

    def _validate_form(self, form_data: Dict[str, Any]) -> Optional[str]:
        missing_fields = []
        for field in self.form_config.get_required_fields():
            value = form_data.get(field.form_name)
            if value is None or str(value).strip() == '':
                missing_fields.append(field.label)

        if missing_fields:
            return f"Please fill in the following required fields: {', '.join(missing_fields)}"

        return None

    def _convert_form_to_model(self, form_data: Dict[str, Any]) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        model_data = {}
        error_fields = []
        out_of_range_fields = []

        for field in self.form_config.fields:
            raw_value = form_data.get(field.form_name)

            if field.type_converter:
                try:
                    converted_value = field.type_converter(raw_value)
                except (ValueError, TypeError):
                    error_fields.append(field.label)
                    continue

                if field.validation:
                    min_val = field.validation.get('min')
                    max_val = field.validation.get('max')
                    if (min_val is not None and converted_value < min_val) or \
                       (max_val is not None and converted_value > max_val):
                        out_of_range_fields.append(field.label)
                        continue

                model_data[field.model_name] = converted_value
            else:
                model_data[field.model_name] = raw_value

        if error_fields:
            return None, f"{', '.join(error_fields)} must be valid numbers"

        if out_of_range_fields:
            return None, f"{', '.join(out_of_range_fields)} must be between 0 and 100"

        return model_data, None
