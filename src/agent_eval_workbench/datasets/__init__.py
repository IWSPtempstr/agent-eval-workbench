"""Tau2 dataset models, loader, domain environments, reward, and calibration exports."""

from agent_eval_workbench.datasets.calibration_set import (
    CalibrationDatasetBuilder,
    CalibrationSample,
    ExpectedVerdict,
    SplitName,
)
from agent_eval_workbench.datasets.tau2 import (
    BenchmarkRewardEvaluation,
    BenchmarkRewardPolicy,
    DatasetMetadata,
    ReferenceAction,
    RewardBasis,
    SuiteType,
    Tau2Dataset,
    Tau2DatasetLoader,
    Tau2Task,
)
from agent_eval_workbench.datasets.tau2_airline import Tau2AirlineEnv
from agent_eval_workbench.datasets.tau2_retail import (
    MUTATING_TOOLS,
    Tau2RetailEnv,
    ToolExecutionResult,
)
from agent_eval_workbench.datasets.tau2_telecom import Tau2TelecomEnv
from agent_eval_workbench.datasets.who_and_when import (
    SUBSET_LABELS,
    SUBSET_ORDER,
    WhoAndWhenDataset,
    WhoAndWhenGroundTruth,
    WhoAndWhenLoader,
    WhoAndWhenSample,
    WhoAndWhenSubset,
    assert_no_ground_truth_leak,
    normalize_subset,
)

_LAZY_EXPORTS: dict[str, str] = {
    **{
        name: "agent_eval_workbench.datasets.behavior_catalog"
        for name in (
            "CATALOG_KEYWORDS",
            "CATALOG_SPECS",
            "get_catalog_spec",
            "list_catalog_specs",
            "match_catalog_spec",
        )
    },
    **{
        name: "agent_eval_workbench.datasets.decision_point"
        for name in (
            "AnchorTrialFeedback",
            "AnchorTrialFeedbackResult",
            "BehaviorMiner",
            "BudgetExceededError",
            "BudgetOvershootError",
            "CorpusTrace",
            "MiningBudgetLedger",
            "SourceMutationError",
            "assert_output_path_safe",
            "build_prefix_messages",
            "derive_input_source",
            "estimate_upper_bound_usd",
            "extract_corpus_traces",
            "make_cassette_store_responder",
            "map_input_source",
            "probe_corpus_schema",
            "snapshot_input_paths",
            "verify_input_snapshots",
        )
    },
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    "AnchorTrialFeedback",
    "AnchorTrialFeedbackResult",
    "BehaviorMiner",
    "BenchmarkRewardEvaluation",
    "BenchmarkRewardPolicy",
    "BudgetExceededError",
    "BudgetOvershootError",
    "CATALOG_KEYWORDS",
    "CATALOG_SPECS",
    "CalibrationDatasetBuilder",
    "CalibrationSample",
    "CorpusTrace",
    "DatasetMetadata",
    "ExpectedVerdict",
    "MUTATING_TOOLS",
    "MiningBudgetLedger",
    "ReferenceAction",
    "RewardBasis",
    "SUBSET_LABELS",
    "SUBSET_ORDER",
    "SourceMutationError",
    "SplitName",
    "SuiteType",
    "Tau2AirlineEnv",
    "Tau2Dataset",
    "Tau2DatasetLoader",
    "Tau2RetailEnv",
    "Tau2TelecomEnv",
    "Tau2Task",
    "ToolExecutionResult",
    "WhoAndWhenDataset",
    "WhoAndWhenGroundTruth",
    "WhoAndWhenLoader",
    "WhoAndWhenSample",
    "WhoAndWhenSubset",
    "assert_no_ground_truth_leak",
    "assert_output_path_safe",
    "build_prefix_messages",
    "derive_input_source",
    "estimate_upper_bound_usd",
    "extract_corpus_traces",
    "get_catalog_spec",
    "list_catalog_specs",
    "make_cassette_store_responder",
    "map_input_source",
    "match_catalog_spec",
    "normalize_subset",
    "probe_corpus_schema",
    "snapshot_input_paths",
    "verify_input_snapshots",
]
