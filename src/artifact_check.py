import os
import sys
import time
import argparse
from dataclasses import dataclass, field
from typing import List, Optional

from src.logger import logging


ARTIFACTS_DIR = "artifacts"
DATA_DIR = "data"

RAW_DATA_FILE = os.path.join(DATA_DIR, "stud.csv")
TRAIN_DATA_FILE = os.path.join(ARTIFACTS_DIR, "train.csv")
TEST_DATA_FILE = os.path.join(ARTIFACTS_DIR, "test.csv")
MODEL_FILE = os.path.join(ARTIFACTS_DIR, "model.pkl")
PREPROCESSOR_FILE = os.path.join(ARTIFACTS_DIR, "preprocessor.pkl")

TRAIN_REQUIRED_FILES = [RAW_DATA_FILE]
POST_TRAIN_REQUIRED_FILES = [TRAIN_DATA_FILE, TEST_DATA_FILE, MODEL_FILE, PREPROCESSOR_FILE]
PREDICT_REQUIRED_FILES = [MODEL_FILE, PREPROCESSOR_FILE]

FILE_DESCRIPTIONS = {
    RAW_DATA_FILE: "原始数据文件",
    TRAIN_DATA_FILE: "训练数据集",
    TEST_DATA_FILE: "测试数据集",
    MODEL_FILE: "模型文件",
    PREPROCESSOR_FILE: "预处理器文件",
}


@dataclass
class CheckResult:
    success: bool
    errors: List[str] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.success

    def raise_if_failed(self) -> None:
        if not self.success:
            error_msg = "产物检查失败:\n" + "\n".join(f"  - {e}" for e in self.errors)
            logging.error(error_msg)
            raise RuntimeError(error_msg)


def _check_file_exists(file_path: str, desc: str) -> tuple[bool, str]:
    if not os.path.exists(file_path):
        return False, f"{desc} 不存在: {file_path}"
    if not os.path.isfile(file_path):
        return False, f"{desc} 不是文件: {file_path}"
    return True, f"{desc} 存在: {file_path}"


def _check_file_freshness(file_path: str, desc: str, baseline_time: float) -> Optional[str]:
    if not os.path.exists(file_path):
        return None
    file_mtime = os.path.getmtime(file_path)
    if file_mtime < baseline_time:
        return f"{desc} 未在训练后刷新: {file_path} (修改时间早于训练开始时间)"
    return None


def pre_training_check() -> CheckResult:
    logging.info("=" * 60)
    logging.info("执行训练前产物检查")
    logging.info("=" * 60)

    errors: List[str] = []
    messages: List[str] = []

    for file_path in TRAIN_REQUIRED_FILES:
        desc = FILE_DESCRIPTIONS[file_path]
        exists, msg = _check_file_exists(file_path, desc)
        if exists:
            messages.append(msg)
            logging.info(msg)
        else:
            errors.append(msg)

    if errors:
        result = CheckResult(success=False, errors=errors, messages=messages)
    else:
        result = CheckResult(success=True, messages=messages)
        logging.info("训练前检查通过，所有必要文件已就绪")

    logging.info("=" * 60)
    return result


def post_training_check(baseline_time: Optional[float] = None) -> CheckResult:
    logging.info("=" * 60)
    logging.info("执行训练后产物检查")
    logging.info("=" * 60)

    errors: List[str] = []
    messages: List[str] = []

    for file_path in POST_TRAIN_REQUIRED_FILES:
        desc = FILE_DESCRIPTIONS[file_path]
        exists, msg = _check_file_exists(file_path, desc)
        if exists:
            messages.append(msg)
            logging.info(msg)
        else:
            errors.append(msg)

    if baseline_time is not None:
        for file_path in POST_TRAIN_REQUIRED_FILES:
            desc = FILE_DESCRIPTIONS[file_path]
            freshness_error = _check_file_freshness(file_path, desc, baseline_time)
            if freshness_error:
                errors.append(freshness_error)
                logging.error(freshness_error)

    if errors:
        result = CheckResult(success=False, errors=errors, messages=messages)
    else:
        result = CheckResult(success=True, messages=messages)
        logging.info("训练后检查通过，所有产物文件已正确生成")

    logging.info("=" * 60)
    return result


def pre_prediction_check() -> CheckResult:
    logging.info("=" * 60)
    logging.info("执行预测前产物检查")
    logging.info("=" * 60)

    errors: List[str] = []
    messages: List[str] = []

    for file_path in PREDICT_REQUIRED_FILES:
        desc = FILE_DESCRIPTIONS[file_path]
        exists, msg = _check_file_exists(file_path, desc)
        if exists:
            messages.append(msg)
            logging.info(msg)
        else:
            errors.append(msg)

    if errors:
        result = CheckResult(success=False, errors=errors, messages=messages)
    else:
        result = CheckResult(success=True, messages=messages)
        logging.info("预测前检查通过，所有必要文件已就绪")

    logging.info("=" * 60)
    return result


def get_training_baseline_time() -> float:
    return time.time()


def _format_result_for_cli(result: CheckResult, stage_name: str) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append(f"检查阶段: {stage_name}")
    lines.append("=" * 60)

    if result.messages:
        lines.append("✓ 已存在的文件:")
        for msg in result.messages:
            lines.append(f"    {msg}")

    if result.errors:
        lines.append("")
        lines.append("✗ 发现问题:")
        for err in result.errors:
            if "不存在" in err:
                lines.append(f"    [缺失] {err}")
            elif "未在训练后刷新" in err:
                lines.append(f"    [过期] {err}")
            else:
                lines.append(f"    [错误] {err}")
        lines.append("")
        lines.append(f"总计: {len(result.errors)} 个问题需要修复")
    else:
        lines.append("")
        lines.append("✓ 所有检查通过")

    lines.append("=" * 60)
    return "\n".join(lines)


def run_stage_check(stage: str, baseline_time: Optional[float] = None) -> CheckResult:
    if stage == "pre-train":
        result = pre_training_check()
    elif stage == "post-train":
        result = post_training_check(baseline_time=baseline_time)
    elif stage == "pre-predict":
        result = pre_prediction_check()
    else:
        raise ValueError(f"未知的检查阶段: {stage}. 可选值: pre-train, post-train, pre-predict")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="统一本地产物检查入口 - 检查数据文件和训练产物是否完整",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.artifact_check --stage pre-train    # 训练前检查
  python -m src.artifact_check --stage post-train   # 训练后检查
  python -m src.artifact_check --stage pre-predict  # 预测前检查

检查内容:
  pre-train:    data/stud.csv
  post-train:   artifacts/train.csv, artifacts/test.csv, artifacts/model.pkl, artifacts/preprocessor.pkl
  pre-predict:  artifacts/model.pkl, artifacts/preprocessor.pkl
        """
    )
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["pre-train", "post-train", "pre-predict"],
        help="要执行的检查阶段"
    )
    parser.add_argument(
        "--baseline",
        type=float,
        default=None,
        help="训练开始时间戳（用于 post-train 阶段检查文件是否刷新）"
    )

    args = parser.parse_args()

    try:
        result = run_stage_check(args.stage, baseline_time=args.baseline)
        print(_format_result_for_cli(result, args.stage))
        sys.exit(0 if result.success else 1)
    except Exception as e:
        print(f"错误: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
