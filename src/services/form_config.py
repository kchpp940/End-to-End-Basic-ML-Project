from dataclasses import dataclass, field
from typing import Dict, Optional, Callable, Any


@dataclass
class FormField:
    form_name: str
    model_name: str
    label: str
    required: bool = True
    type_converter: Optional[Callable[[Any], Any]] = None
    validation: Optional[Dict[str, Any]] = None


@dataclass
class FormConfig:
    fields: list[FormField]

    def get_required_fields(self) -> list[FormField]:
        return [f for f in self.fields if f.required]

    def get_form_field_names(self) -> list[str]:
        return [f.form_name for f in self.fields]

    def get_field_by_form_name(self, form_name: str) -> Optional[FormField]:
        for f in self.fields:
            if f.form_name == form_name:
                return f
        return None


STUDENT_PERFORMANCE_FORM = FormConfig(
    fields=[
        FormField(
            form_name='gender',
            model_name='gender',
            label='Gender',
        ),
        FormField(
            form_name='ethnicity',
            model_name='race_ethnicity',
            label='Race or Ethnicity',
        ),
        FormField(
            form_name='parental_level_of_education',
            model_name='parental_level_of_education',
            label='Parental Level of Education',
        ),
        FormField(
            form_name='lunch',
            model_name='lunch',
            label='Lunch Type',
        ),
        FormField(
            form_name='test_preparation_course',
            model_name='test_preparation_course',
            label='Test preparation Course',
        ),
        FormField(
            form_name='reading_score',
            model_name='writing_score',
            label='Writing Score',
            type_converter=float,
            validation={'min': 0, 'max': 100},
        ),
        FormField(
            form_name='writing_score',
            model_name='reading_score',
            label='Reading Score',
            type_converter=float,
            validation={'min': 0, 'max': 100},
        ),
    ]
)
