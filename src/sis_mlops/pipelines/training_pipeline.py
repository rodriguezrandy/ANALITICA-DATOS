"""Composición de pipelines.

training   = ingest → validate → [eda] → preprocess → features → [optimize] → train → evaluate → [register]
inference  = [ingest → validate → preprocess] → predict
monitoring = [ingest → validate → preprocess → features] → monitor (→ reentrenar si corresponde)
"""

from __future__ import annotations

from sis_mlops.pipelines.steps import (
    EdaStep,
    EvaluateStep,
    FeaturesStep,
    IngestStep,
    MonitorStep,
    OptimizeStep,
    Pipeline,
    PipelineStep,
    PredictStep,
    PreprocessStep,
    RegisterStep,
    TrainStep,
    ValidateStep,
)


def build_training_pipeline(eda: bool = False, optimize: bool = False, register: bool = True) -> Pipeline:
    steps: list[PipelineStep] = [IngestStep(), ValidateStep()]
    if eda:
        steps.append(_Eda())
    steps += [PreprocessStep(), FeaturesStep()]
    if optimize:
        steps.append(OptimizeStep())
    steps += [TrainStep(), EvaluateStep()]
    if register:
        steps.append(RegisterStep())
    return Pipeline(steps)


class _Eda(PreprocessStep):
    """EDA sobre la serie ya preprocesada: se ejecuta preprocesando primero y luego explorando."""

    name = "eda"

    def run(self, ctx) -> None:  # type: ignore[no-untyped-def]
        PreprocessStep.run(self, ctx)
        EdaStep().run(ctx)


def build_inference_pipeline(refresh_data: bool = False) -> Pipeline:
    steps: list[PipelineStep] = []
    if refresh_data:
        steps += [IngestStep(), ValidateStep(), PreprocessStep()]
    steps.append(PredictStep())
    return Pipeline(steps)


def build_monitoring_pipeline(refresh_data: bool = False) -> Pipeline:
    steps: list[PipelineStep] = []
    if refresh_data:
        steps += [IngestStep(), ValidateStep(), PreprocessStep(), FeaturesStep()]
    steps.append(MonitorStep())
    return Pipeline(steps)
