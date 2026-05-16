#!/usr/bin/env python3
import sys
import os
import importlib
import ast
import traceback
from dataclasses import dataclass, field
from typing import List, Optional


ERROR_CATEGORIES = {
    "dependencies": "依赖问题",
    "module_import": "模块导入失败",
    "training_entry": "训练入口不可调用",
    "flask_app": "Flask 应用不可导入",
    "artifacts_path": "产物路径问题",
}


@dataclass
class CheckResult:
    name: str
    category: str
    passed: bool
    message: str
    details: Optional[str] = None


@dataclass
class CISuite:
    results: List[CheckResult] = field(default_factory=list)
    project_root: str = field(default_factory=lambda: os.path.dirname(os.path.abspath(__file__)))

    def add(self, result: CheckResult):
        self.results.append(result)
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.category}: {result.name}")
        if result.message:
            print(f"       {result.message}")
        if result.details and not result.passed:
            for line in result.details.split("\n"):
                print(f"       {line}")
        print()

    def summary(self) -> int:
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        failed = total - passed

        print("=" * 70)
        print(f"CI Summary: {passed}/{total} checks passed")
        if failed > 0:
            print(f"Failed checks by category:")
            for key, label in ERROR_CATEGORIES.items():
                cat_failed = [r for r in self.results if not r.passed and r.category == key]
                if cat_failed:
                    print(f"\n  【{label}】")
                    for r in cat_failed:
                        print(f"    - {r.name}: {r.message}")
        print("=" * 70)

        return 0 if failed == 0 else 1

    def run(self):
        os.chdir(self.project_root)
        self._check_python_version()
        self._check_dependencies_installed()
        self._check_python_syntax()
        self._check_module_imports()
        self._check_training_entry_callable()
        self._check_flask_app_importable()
        self._check_artifact_path_conventions()
        return self.summary()

    def _check_python_version(self):
        try:
            version = sys.version_info
            if version.major >= 3 and version.minor >= 8:
                self.add(CheckResult(
                    name="Python version",
                    category="Environment",
                    passed=True,
                    message=f"Python {version.major}.{version.minor}.{version.micro}"
                ))
            else:
                self.add(CheckResult(
                    name="Python version",
                    category="Environment",
                    passed=False,
                    message=f"Python 3.8+ required, found {version.major}.{version.minor}"
                ))
        except Exception as e:
            self.add(CheckResult(
                name="Python version",
                category="Environment",
                passed=False,
                message=str(e),
                details=traceback.format_exc()
            ))

    def _check_dependencies_installed(self):
        required_packages = [
            "pandas", "numpy", "seaborn", "sklearn", "catboost",
            "xgboost", "flask"
        ]
        
        for pkg in required_packages:
            try:
                importlib.import_module(pkg)
                self.add(CheckResult(
                    name=f"Dependency: {pkg}",
                    category="dependencies",
                    passed=True,
                    message=f"{pkg} installed"
                ))
            except ImportError as e:
                self.add(CheckResult(
                    name=f"Dependency: {pkg}",
                    category="dependencies",
                    passed=False,
                    message=f"Missing required package: {pkg}",
                    details=str(e)
                ))
            except Exception as e:
                self.add(CheckResult(
                    name=f"Dependency: {pkg}",
                    category="dependencies",
                    passed=False,
                    message=f"Error importing {pkg}",
                    details=traceback.format_exc()
                ))

    def _check_python_syntax(self):
        src_dir = os.path.join(self.project_root, "src")
        py_files = []
        for root, _, files in os.walk(src_dir):
            for f in files:
                if f.endswith(".py"):
                    py_files.append(os.path.join(root, f))
        if os.path.exists(os.path.join(self.project_root, "app.py")):
            py_files.append(os.path.join(self.project_root, "app.py"))

        for filepath in py_files:
            rel_path = os.path.relpath(filepath, self.project_root)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    source = f.read()
                ast.parse(source, filename=filepath)
                self.add(CheckResult(
                    name=rel_path,
                    category="Syntax",
                    passed=True,
                    message="Syntax OK"
                ))
            except SyntaxError as e:
                self.add(CheckResult(
                    name=rel_path,
                    category="Syntax",
                    passed=False,
                    message=f"Syntax error at line {e.lineno}",
                    details=str(e)
                ))
            except Exception as e:
                self.add(CheckResult(
                    name=rel_path,
                    category="Syntax",
                    passed=False,
                    message="Error reading file",
                    details=str(e)
                ))

    def _check_module_imports(self):
        key_modules = [
            "src",
            "src.exceptions",
            "src.logger",
            "src.utils",
            "src.components",
            "src.components.data_ingestion",
            "src.components.data_transformation",
            "src.components.model_trainer",
            "src.Pipelines",
            "src.Pipelines.predict_pipeline",
        ]

        for module_name in key_modules:
            try:
                importlib.import_module(module_name)
                self.add(CheckResult(
                    name=f"Import: {module_name}",
                    category="module_import",
                    passed=True,
                    message="Import successful"
                ))
            except ImportError as e:
                self.add(CheckResult(
                    name=f"Import: {module_name}",
                    category="module_import",
                    passed=False,
                    message=f"Failed to import {module_name}",
                    details=str(e)
                ))
            except Exception as e:
                self.add(CheckResult(
                    name=f"Import: {module_name}",
                    category="module_import",
                    passed=False,
                    message=f"Error importing {module_name}",
                    details=traceback.format_exc()
                ))

    def _check_training_entry_callable(self):
        try:
            data_ingestion_module = importlib.import_module("src.components.data_ingestion")
        except Exception as e:
            self.add(CheckResult(
                name="Training entry: data_ingestion module import",
                category="module_import",
                passed=False,
                message="Cannot import data_ingestion module",
                details=str(e)
            ))
            return

        try:
            DataIngestion = getattr(data_ingestion_module, "DataIngestion")
        except AttributeError as e:
            self.add(CheckResult(
                name="Training entry: DataIngestion class",
                category="training_entry",
                passed=False,
                message="DataIngestion class not found in module",
                details=str(e)
            ))
            return

        try:
            obj = DataIngestion()
        except Exception as e:
            self.add(CheckResult(
                name="Training entry: DataIngestion instantiation",
                category="training_entry",
                passed=False,
                message="Cannot instantiate DataIngestion class",
                details=traceback.format_exc()
            ))
            return

        try:
            method = getattr(obj, "initiate_data_ingestion")
        except AttributeError as e:
            self.add(CheckResult(
                name="Training entry: initiate_data_ingestion method",
                category="training_entry",
                passed=False,
                message="initiate_data_ingestion method not found on instance",
                details=str(e)
            ))
            return

        if callable(method):
            self.add(CheckResult(
                name="Training entry: DataIngestion instantiation",
                category="training_entry",
                passed=True,
                message="DataIngestion class instantiated successfully"
            ))
            self.add(CheckResult(
                name="Training entry: initiate_data_ingestion callable",
                category="training_entry",
                passed=True,
                message="initiate_data_ingestion is callable"
            ))
        else:
            self.add(CheckResult(
                name="Training entry: initiate_data_ingestion callable",
                category="training_entry",
                passed=False,
                message="initiate_data_ingestion is not callable"
            ))

        try:
            data_transformation_module = importlib.import_module("src.components.data_transformation")
            DataTransformation = getattr(data_transformation_module, "DataTransformation")
            dt_obj = DataTransformation()
            dt_method = getattr(dt_obj, "initiate_data_transformation")
            if callable(dt_method):
                self.add(CheckResult(
                    name="Training entry: DataTransformation callable",
                    category="training_entry",
                    passed=True,
                    message="DataTransformation and initiate_data_transformation are callable"
                ))
            else:
                self.add(CheckResult(
                    name="Training entry: DataTransformation callable",
                    category="training_entry",
                    passed=False,
                    message="initiate_data_transformation is not callable"
                ))
        except Exception as e:
            self.add(CheckResult(
                name="Training entry: DataTransformation callable",
                category="training_entry",
                passed=False,
                message="DataTransformation chain not callable",
                details=str(e)
            ))

        try:
            model_trainer_module = importlib.import_module("src.components.model_trainer")
            ModelTrainer = getattr(model_trainer_module, "ModelTrainer")
            mt_obj = ModelTrainer()
            mt_method = getattr(mt_obj, "initiate_model_trainer")
            if callable(mt_method):
                self.add(CheckResult(
                    name="Training entry: ModelTrainer callable",
                    category="training_entry",
                    passed=True,
                    message="ModelTrainer and initiate_model_trainer are callable"
                ))
            else:
                self.add(CheckResult(
                    name="Training entry: ModelTrainer callable",
                    category="training_entry",
                    passed=False,
                    message="initiate_model_trainer is not callable"
                ))
        except Exception as e:
            self.add(CheckResult(
                name="Training entry: ModelTrainer callable",
                category="training_entry",
                passed=False,
                message="ModelTrainer chain not callable",
                details=str(e)
            ))

    def _check_flask_app_importable(self):
        try:
            importlib.import_module("app")
            self.add(CheckResult(
                name="Flask app: module import",
                category="flask_app",
                passed=True,
                message="app.py imports successfully"
            ))
        except Exception as e:
            self.add(CheckResult(
                name="Flask app: module import",
                category="flask_app",
                passed=False,
                message="Cannot import app.py",
                details=str(e)
            ))
            return

        try:
            if "app" in sys.modules:
                app_module = sys.modules["app"]
            else:
                app_module = importlib.import_module("app")
            app = getattr(app_module, "app")
            if hasattr(app, "route") and callable(getattr(app, "run", None)):
                self.add(CheckResult(
                    name="Flask app: app instance",
                    category="flask_app",
                    passed=True,
                    message="Flask app instance is valid and has route/run"
                ))
            else:
                self.add(CheckResult(
                    name="Flask app: app instance",
                    category="flask_app",
                    passed=False,
                    message="app object is not a valid Flask instance"
                ))
        except Exception as e:
            self.add(CheckResult(
                name="Flask app: app instance",
                category="flask_app",
                passed=False,
                message="Cannot get valid Flask app instance",
                details=str(e)
            ))

    def _validate_path_from_config(self, module_name, config_class_name, attr_name):
        try:
            module = importlib.import_module(module_name)
            config_class = getattr(module, config_class_name)
            config_instance = config_class()
            path_value = getattr(config_instance, attr_name, None)
            
            if path_value is None:
                self.add(CheckResult(
                    name=f"Path: {module_name}.{config_class_name}.{attr_name}",
                    category="artifacts_path",
                    passed=False,
                    message=f"{attr_name} not found in {config_class_name}"
                ))
                return

            abs_path = os.path.abspath(path_value)
            dir_name = os.path.dirname(abs_path)
            base_name = os.path.basename(abs_path)
            
            if dir_name and (base_name == "artifacts" or "." in base_name):
                self.add(CheckResult(
                    name=f"Path: {module_name}.{config_class_name}.{attr_name}",
                    category="artifacts_path",
                    passed=True,
                    message=f"Path resolves to: {abs_path}"
                ))
            else:
                self.add(CheckResult(
                    name=f"Path: {module_name}.{config_class_name}.{attr_name}",
                    category="artifacts_path",
                    passed=False,
                    message=f"Invalid path format: {path_value}"
                ))
        except Exception as e:
            self.add(CheckResult(
                name=f"Path: {module_name}.{config_class_name}.{attr_name}",
                category="artifacts_path",
                passed=False,
                message=f"Cannot resolve path",
                details=str(e)
            ))

    def _check_artifact_path_conventions(self):
        config_paths = [
            ("src.components.data_ingestion", "DataIngestionConfig", "train_data_path"),
            ("src.components.data_ingestion", "DataIngestionConfig", "test_data_path"),
            ("src.components.data_ingestion", "DataIngestionConfig", "raw_data_path"),
            ("src.components.data_transformation", "DataTransformationConfig", "preprocessor_obj_file_path"),
            ("src.components.model_trainer", "ModelTrainerConfig", "trained_model_file_path"),
        ]

        for module_name, config_class, attr_name in config_paths:
            self._validate_path_from_config(module_name, config_class, attr_name)


if __name__ == "__main__":
    suite = CISuite()
    sys.exit(suite.run())
