import os
import sys
import yaml
import importlib
from typing import Dict, Any, List

from src.logger import logging


class ModelConfigError(ValueError):
    pass


class ModelConfigLoader:
    REQUIRED_MODEL_FIELDS = ["enabled", "class"]

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config",
                "model_config.yaml"
            )
        self.config_path = config_path
        self.config = self._load_and_validate_config()
        self._validate_all_models()

    def _load_and_validate_config(self) -> Dict[str, Any]:
        if not os.path.exists(self.config_path):
            raise ModelConfigError(f"Config file not found: {self.config_path}")

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ModelConfigError(f"Invalid YAML format in {self.config_path}: {e}")
        except Exception as e:
            raise ModelConfigError(f"Failed to read config file {self.config_path}: {e}")

        if not isinstance(config, dict):
            raise ModelConfigError("Config file must be a YAML object (dictionary) at top level")

        if "models" not in config:
            raise ModelConfigError("Config file is missing required 'models' section")

        if not isinstance(config["models"], dict):
            raise ModelConfigError("'models' section must be a dictionary mapping model names to their configurations")

        logging.info(f"Loaded model config from {self.config_path}")
        return config

    def _validate_all_models(self) -> None:
        models_config = self.config["models"]
        errors: List[str] = []
        enabled_count = 0

        for model_name, model_cfg in models_config.items():
            if not isinstance(model_cfg, dict):
                errors.append(f"Model '{model_name}': configuration must be a dictionary, got {type(model_cfg).__name__}")
                continue

            for field in self.REQUIRED_MODEL_FIELDS:
                if field not in model_cfg:
                    errors.append(f"Model '{model_name}': missing required field '{field}'")

            if "enabled" in model_cfg:
                if not isinstance(model_cfg["enabled"], bool):
                    errors.append(f"Model '{model_name}': 'enabled' must be a boolean (true/false), got {type(model_cfg['enabled']).__name__}")
                elif model_cfg["enabled"]:
                    enabled_count += 1

            if "class" in model_cfg:
                class_path = model_cfg["class"]
                if not isinstance(class_path, str) or "." not in class_path:
                    errors.append(
                        f"Model '{model_name}': 'class' must be a fully qualified Python path "
                        "(e.g., 'sklearn.ensemble.RandomForestRegressor')"
                    )
                else:
                    try:
                        self._import_class(class_path)
                    except Exception as e:
                        errors.append(f"Model '{model_name}': cannot import class '{class_path}': {e}")

            if "params" in model_cfg and not isinstance(model_cfg["params"], dict):
                errors.append(f"Model '{model_name}': 'params' must be a dictionary, got {type(model_cfg['params']).__name__}")

            if "init_params" in model_cfg and not isinstance(model_cfg["init_params"], dict):
                errors.append(f"Model '{model_name}': 'init_params' must be a dictionary, got {type(model_cfg['init_params']).__name__}")

        if errors:
            error_msg = "\n".join(f"  - {err}" for err in errors)
            raise ModelConfigError(
                f"Configuration validation failed with {len(errors)} error(s):\n{error_msg}"
            )

        if enabled_count == 0:
            raise ModelConfigError(
                "All models are disabled. Please enable at least one model in the configuration by setting 'enabled: true'"
            )

        logging.info(
            f"Configuration validated: {enabled_count} model(s) enabled, "
            f"{len(models_config) - enabled_count} model(s) disabled"
        )

    def _import_class(self, class_path: str):
        try:
            module_path, class_name = class_path.rsplit(".", 1)
            module = importlib.import_module(module_path)
            return getattr(module, class_name)
        except ImportError as e:
            raise ModelConfigError(f"Module not found: {module_path} ({e})")
        except AttributeError:
            raise ModelConfigError(f"Class '{class_name}' not found in module '{module_path}'")
        except Exception as e:
            raise ModelConfigError(f"Failed to import class: {e}")

    def get_enabled_models(self) -> Dict[str, Any]:
        models = {}
        models_config = self.config.get("models", {})

        for model_name, model_cfg in models_config.items():
            if not model_cfg.get("enabled", False):
                continue

            model_class = self._import_class(model_cfg["class"])
            init_params = model_cfg.get("init_params", {})
            models[model_name] = model_class(**init_params)
            logging.info(f"Loaded enabled model: {model_name}")

        return models

    def get_params_grid(self) -> Dict[str, Dict[str, Any]]:
        params = {}
        models_config = self.config.get("models", {})

        for model_name, model_cfg in models_config.items():
            if not model_cfg.get("enabled", False):
                continue
            params[model_name] = model_cfg.get("params", {})

        return params

    def get_training_config(self) -> Dict[str, Any]:
        training_cfg = self.config.get("training", {})
        return {
            "cv_folds": training_cfg.get("cv_folds", 3),
            "min_score_threshold": training_cfg.get("min_score_threshold", 0.6)
        }
