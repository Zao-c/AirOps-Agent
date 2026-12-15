"""Point-in-time validity for the trained model and its empirical intervals."""
from collections.abc import Mapping

import pandas as pd

from .features import local_hour


class ModelMetadataError(RuntimeError):
    """Model or calibration metadata is missing or inconsistent."""


def replay_available_from(metadata: Mapping) -> pd.Timestamp:
    """The first eligible hour is the exclusive calibration-label boundary.

    Existing training artifacts store this as testing_start. This is a
    simulated historical availability boundary, not the wall-clock build time.
    """
    try:
        training_end = pd.Timestamp(metadata["validation_start"])
        calibration_end = pd.Timestamp(metadata["testing_start"])
        if pd.isna(training_end) or pd.isna(calibration_end):
            raise ValueError("missing timestamp")
        if training_end != training_end.floor("h") or calibration_end != calibration_end.floor("h"):
            raise ValueError("non-hourly timestamp")
        training_end = local_hour(training_end)
        calibration_end = local_hour(calibration_end)
        if training_end >= calibration_end:
            raise ValueError("invalid split order")
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ModelMetadataError("模型时间元信息缺失或无效，请重新训练模型。") from error
    return calibration_end
