# Project HoloBrain
#
# Copyright (c) 2024-2025 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import importlib
import json
import logging
import os
import threading
from typing import Callable

from dataset_specs_loader import (
    load_dataset_specs,
    load_module_from_ref as _load_module_from_ref,
)

logger = logging.getLogger(__name__)

_REGISTRY_LOCK = threading.Lock()
REGISTERED = False

TRAIN_DATASET_BUILD_FUNCS: dict[str, Callable] = {}
VALIDATION_DATASET_BUILD_FUNCS: dict[str, Callable] = {}
PROCESSOR_BUILD_FUNCS: dict[str, Callable] = {}
RESOLVED_DATA_PATHS: dict[str, dict[str, list[str]]] = {}


def dump_resolved_data_paths(path: str) -> None:
    """Write the data paths of every built dataset as JSON."""
    if not RESOLVED_DATA_PATHS:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(RESOLVED_DATA_PATHS, f, indent=4, ensure_ascii=False)


def _register_func(
    registry: dict[str, Callable], data_type: str, prefix: str = ""
):
    if not data_type:
        raise ValueError("`data_type` must be provided when registering.")

    def decorator(func: Callable):
        registry[f"{prefix}{data_type}"] = func
        return func

    return decorator


def train_dataset_register(data_type: str, *, prefix: str = ""):
    return _register_func(
        TRAIN_DATASET_BUILD_FUNCS, data_type=data_type, prefix=prefix
    )


def validation_dataset_register(data_type: str, *, prefix: str = ""):
    return _register_func(
        VALIDATION_DATASET_BUILD_FUNCS, data_type=data_type, prefix=prefix
    )


def processor_register(data_type: str):
    return _register_func(PROCESSOR_BUILD_FUNCS, data_type=data_type)


def apply_dataset_register():
    global REGISTERED
    if REGISTERED:
        return
    with _REGISTRY_LOCK:
        if REGISTERED:
            return
        importlib.import_module("data_configs")
        REGISTERED = True


def _load_dataset_specs_from_config(
    config: dict,
    config_key: str,
    attr_name: str,
    required: bool = False,
):
    module_ref = config.get(config_key)
    if module_ref is None:
        if required:
            raise KeyError(f"`{config_key}` must be provided.")
        return None
    if not isinstance(module_ref, str):
        raise TypeError(
            f"`{config_key}` must be a module reference string or None."
        )

    spec_module = _load_module_from_ref(module_ref)
    if not hasattr(spec_module, attr_name):
        raise AttributeError(f"{config_key} module must define `{attr_name}`.")
    return getattr(spec_module, attr_name)


def _load_dataset_specs_from_module_ref(
    module_ref: str,
    attr_name: str,
    required: bool = False,
):
    return load_dataset_specs(module_ref, attr_name, required)


def _resolve_data_paths(data_paths):
    return data_paths() if callable(data_paths) else data_paths


def _record_data_paths(mode: str, dataset_name: str, data_paths) -> None:
    if isinstance(data_paths, str):
        data_paths = [data_paths]
    RESOLVED_DATA_PATHS.setdefault(mode, {})[dataset_name] = list(data_paths)


def _finalize_dataset_sample_weights(
    config: dict,
    dataset_names: list[str],
    dataset_sample_weights: dict | None,
):
    if dataset_sample_weights is None or len(dataset_sample_weights) == 0:
        return
    missing = [
        name for name in dataset_names if name not in dataset_sample_weights
    ]
    if missing:
        logger.warning(
            "dataset_sample_weights is missing keys for the following "
            "datasets: %s. Available keys: %s",
            missing,
            list(dataset_sample_weights.keys()),
        )
        raise KeyError(f"dataset_sample_weights missing keys: {missing}")
    config["dataset_sample_weights"] = [
        dataset_sample_weights[name] for name in dataset_names
    ]


def _merge_dataset_batch_sizes(
    dataset_specs: str,
    training_datasets: list[dict],
    config_batch_sizes: dict | None,
) -> dict:
    """Per-dataset batch sizes: the specs' baseline, config on top.

    Empty is the normal answer -- a dataset only carries a `batch_size`
    when the run's shared one does not fit it -- and an empty result is
    what makes the sampler batch everything at `config['batch_size']`.
    Unlike the weights this needs no enabling flag: nothing is
    overridden unless something says so.
    """
    if config_batch_sizes is not None and not isinstance(
        config_batch_sizes, dict
    ):
        raise TypeError(
            "config['dataset_batch_sizes'] must be a dict keyed by dataset "
            f"name, got {type(config_batch_sizes).__name__}."
        )
    config_batch_sizes = config_batch_sizes or {}
    unknown = set(config_batch_sizes) - {
        spec["dataset_name"] for spec in training_datasets
    }
    if unknown:
        logger.warning(
            "dataset_batch_sizes names datasets that no spec in %s declares, "
            "so they have no effect: %s",
            dataset_specs,
            sorted(unknown),
        )

    merged = {}
    for spec in training_datasets:
        dataset_name = spec["dataset_name"]
        # config / --kwargs wins over the spec, so a run can retune a
        # size without editing the dataset_specs module every other job
        # shares.
        batch_size = config_batch_sizes.get(
            dataset_name, spec.get("batch_size")
        )
        if batch_size is not None:
            merged[dataset_name] = batch_size
    return merged


def _finalize_dataset_batch_sizes(
    config: dict,
    datasets: list,
    dataset_names: list[str],
    dataset_batch_sizes: dict,
):
    """Translate name-keyed batch sizes into the flag keys the sampler uses.

    The result lands under its own config key, so the name-keyed input
    the run was given stays readable and a second build is not fed its
    own output.
    """
    if not dataset_batch_sizes:
        return

    flag_batch_sizes: dict[int, int] = {}
    flag_owners: dict[int, str] = {}
    for i, (dataset_name, dataset) in enumerate(
        zip(dataset_names, datasets, strict=True)
    ):
        if dataset_name not in dataset_batch_sizes:
            continue
        flag = getattr(dataset, "flag", None)
        if flag is None:
            flag = i
        batch_size = dataset_batch_sizes[dataset_name]
        # Datasets sharing a flag land in the same batch, so they cannot
        # disagree on its size.
        if flag_batch_sizes.get(flag, batch_size) != batch_size:
            raise ValueError(
                f"Datasets {flag_owners[flag]} and {dataset_name} share flag "
                f"{flag} but ask for batch sizes {flag_batch_sizes[flag]} and "
                f"{batch_size}."
            )
        flag_batch_sizes[flag] = batch_size
        flag_owners[flag] = dataset_name
    config["dataset_batch_sizes_by_flag"] = flag_batch_sizes


def _warn_unknown_dataset_names(config, config_key, specs):
    """Warn about names in a filter list that match no spec.

    `_build_typed_datasets` filters by name and skips silently, so a typo
    there just trains on fewer datasets than intended.
    """
    names = config.get(config_key)
    if not names:
        return
    unknown = set(names) - {spec["dataset_name"] for spec in specs}
    if unknown:
        logger.warning(
            "%s names datasets that no spec in %s declares, so they are "
            "skipped: %s",
            config_key,
            config["dataset_specs"],
            sorted(unknown),
        )


def _selected_specs(config: dict, dataset_specs: list[dict], mode: str):
    """Yield the specs `mode` selects, as (dataset_type, spec) pairs.

    `dataset_type` is popped from the returned copy, which is what the
    registered build funcs are called with.
    """
    selected_key = f"{mode}_datasets"
    for dataset_spec in dataset_specs:
        if not isinstance(dataset_spec, dict):
            raise TypeError("Dataset specs must be dict instances.")

        dataset_spec = dataset_spec.copy()
        dataset_type = dataset_spec.pop("dataset_type")
        if (selected_key in config) and (
            dataset_spec["dataset_name"] not in config[selected_key]
        ):
            continue
        yield dataset_type, dataset_spec


def _build_typed_datasets(
    config: dict,
    dataset_specs: list[dict],
    registry: dict[str, Callable],
    mode: str,
    lazy_init: bool = False,
):
    datasets = {}
    dataset_names = []
    for dataset_type, dataset_spec in _selected_specs(
        config, dataset_specs, mode
    ):
        dataset_name = dataset_spec["dataset_name"]
        # Read by build_validation_metrics; the dataset builders would
        # choke on it as an unexpected keyword argument.
        dataset_spec.pop("metric", None)
        dataset_spec.pop("metric_kwargs", None)
        if "data_paths" in dataset_spec:
            dataset_spec["data_paths"] = _resolve_data_paths(
                dataset_spec["data_paths"]
            )
            _record_data_paths(mode, dataset_name, dataset_spec["data_paths"])
        build_func = registry.get(dataset_type)
        if build_func is None:
            raise KeyError(
                f"Dataset type `{dataset_type}` has not been registered."
            )
        datasets[dataset_name] = build_func(
            config,
            mode=mode,
            lazy_init=lazy_init,
            **dataset_spec,
        )
        if not hasattr(datasets[dataset_name], "dataset_name"):
            datasets[dataset_name].dataset_name = dataset_name
        dataset_names.append(dataset_name)
    return datasets, dataset_names


def build_training_dataset(config, lazy_init=False):
    from holobrain.dataset.dataset_wrapper import ConcatDatasetWithFlag

    apply_dataset_register()
    training_datasets = _load_dataset_specs_from_module_ref(
        config["dataset_specs"],
        attr_name="training_datasets",
        required=True,
    )

    # `sample_weight` rides along on every spec; this flag decides whether
    # it is honoured. With it off, weights are stripped and sampling stays
    # uniform. With it on, a dataset weighted <= 0 is dropped rather than
    # built and then never sampled.
    use_sample_weights = config.get("use_dataset_sample_weights", False)
    _warn_unknown_dataset_names(config, "training_datasets", training_datasets)
    # Popped either way, so that with the flag off the config-level weights
    # are dropped rather than quietly reaching the sampler and making "off"
    # mean weighted sampling anyway.
    config_weights = config.pop("dataset_sample_weights", {})
    if not isinstance(config_weights, dict):
        # _finalize_dataset_sample_weights writes a list back to this key,
        # so a non-dict here means this config was already used to build a
        # training dataset once.
        raise TypeError(
            "config['dataset_sample_weights'] must be a dict, got "
            f"{type(config_weights).__name__}. Pass a fresh config to "
            "build_training_dataset."
        )
    if config_weights and not use_sample_weights:
        logger.warning(
            "Ignoring dataset_sample_weights for %s: sampling is uniform "
            "unless use_dataset_sample_weights is true.",
            sorted(config_weights),
        )
    if use_sample_weights:
        unknown = set(config_weights) - {
            spec["dataset_name"] for spec in training_datasets
        }
        if unknown:
            logger.warning(
                "dataset_sample_weights names datasets that no spec in %s "
                "declares, so they have no effect: %s",
                config["dataset_specs"],
                sorted(unknown),
            )

    # `batch_size` rides along on a spec the same way, and needs no flag:
    # the specs leave it off unless a dataset needs its own size, so the
    # empty case already means "one batch size for the run".
    dataset_batch_sizes = _merge_dataset_batch_sizes(
        config["dataset_specs"],
        training_datasets,
        config.get("dataset_batch_sizes"),
    )

    dataset_sample_weights = {}
    normalized_specs = []
    for dataset_spec in training_datasets:
        dataset_spec = dataset_spec.copy()
        dataset_name = dataset_spec["dataset_name"]
        sample_weight = dataset_spec.pop("sample_weight", None)
        if use_sample_weights:
            # config / --kwargs wins over the spec, so a run can retune
            # weights, or drop a dataset with a 0, without editing the
            # dataset_specs module every other job shares.
            sample_weight = config_weights.get(dataset_name, sample_weight)
            if sample_weight is not None:
                if sample_weight <= 0:
                    logger.info(
                        "Skip dataset %s: sample weight is %s.",
                        dataset_name,
                        sample_weight,
                    )
                    continue
                dataset_sample_weights[dataset_name] = sample_weight
        # Read above, and dropped here so it cannot reach the dataset
        # builder as an unexpected keyword argument.
        dataset_spec.pop("batch_size", None)
        normalized_specs.append(dataset_spec)

    if not normalized_specs:
        raise ValueError(
            "Every training dataset was dropped by a sample weight <= 0."
        )
    if use_sample_weights and not dataset_sample_weights:
        # Otherwise this silently trains uniformly, which is the opposite
        # of what the flag asked for. Note that a *partial* miss already
        # raises in _finalize_dataset_sample_weights.
        raise ValueError(
            "use_dataset_sample_weights is true but no dataset has a "
            f"weight: neither config['dataset_sample_weights'] nor the "
            f"specs in {config['dataset_specs']} provide one."
        )

    datasets, dataset_names = _build_typed_datasets(
        config,
        normalized_specs,
        TRAIN_DATASET_BUILD_FUNCS,
        mode="training",
        lazy_init=lazy_init,
    )
    if not dataset_names:
        raise ValueError(
            "No training dataset was built. config['training_datasets'] "
            f"is {config.get('training_datasets')}, which matches no spec "
            f"in {config['dataset_specs']}."
        )
    _finalize_dataset_sample_weights(
        config,
        dataset_names,
        dataset_sample_weights,
    )
    ordered_datasets = [datasets[name] for name in dataset_names]
    _finalize_dataset_batch_sizes(
        config,
        ordered_datasets,
        dataset_names,
        dataset_batch_sizes,
    )
    return ConcatDatasetWithFlag(datasets=ordered_datasets)


def _validation_specs(config):
    apply_dataset_register()
    validation_datasets = _load_dataset_specs_from_module_ref(
        config["dataset_specs"],
        attr_name="validation_datasets",
    )
    if not validation_datasets:
        return None
    _warn_unknown_dataset_names(
        config, "validation_datasets", validation_datasets
    )
    return validation_datasets


def build_validation_datasets(config, lazy_init=False):
    """Build one dataset per validation spec, keyed by dataset name.

    Returns None when no validation_datasets are configured.
    """
    validation_datasets = _validation_specs(config)
    if validation_datasets is None:
        return None

    datasets, dataset_names = _build_typed_datasets(
        config,
        validation_datasets,
        VALIDATION_DATASET_BUILD_FUNCS,
        mode="validation",
        lazy_init=lazy_init,
    )
    return {name: datasets[name] for name in dataset_names}


def _metric_classes():
    """The metric each `metric` spec value names.

    Imported lazily: `dataset_factory` is also imported with only `configs`
    on the path, where the `holobrain` package cannot be found.
    """
    from holobrain.metrics.action import ActionMetric

    return {
        "action": ActionMetric,
    }


def _metric_kwargs(config, metric_type, dataset_name):
    """The constructor arguments a metric type takes from the config."""
    if metric_type == "action":
        pred_steps = config.get("pred_steps", 64)
        return dict(
            eval_horizons=[pred_steps // 4, pred_steps // 2, pred_steps]
        )
    return {}


def build_validation_metrics(config, *, action_metric_override=None):
    """Build one metric per validation spec, keyed by dataset name.

    Heterogeneous datasets share neither a batch nor a joint layout, so each
    gets its own metric instance. A spec picks its metric with
    `metric="<type>"` and defaults to the action metric. Reads the specs
    without building any dataset, so the keys and their order match
    `build_validation_datasets`.

    ``action_metric_override`` optionally replaces the action constructor
    with a callable receiving the merged per-spec metric kwargs and
    returning a fresh metric instance. Other metric types keep their
    spec-selected constructors.

    Each returned metric carries its spec's metric type as
    ``metric_type`` logging metadata, which the trainer uses to qualify
    tracker tags.
    """
    validation_datasets = _validation_specs(config)
    if validation_datasets is None:
        return None

    metric_classes = _metric_classes()
    if action_metric_override is not None:
        metric_classes["action"] = action_metric_override
    metrics = {}
    for _, dataset_spec in _selected_specs(
        config, validation_datasets, mode="validation"
    ):
        metric_type = dataset_spec.get("metric", "action")
        if metric_type not in metric_classes:
            raise KeyError(
                f"Dataset `{dataset_spec['dataset_name']}` asks for metric "
                f"`{metric_type}`, which is not one of "
                f"{sorted(metric_classes)}."
            )
        metric_class = metric_classes[metric_type]
        dataset_name = dataset_spec["dataset_name"]
        metric_kwargs = {
            **_metric_kwargs(config, metric_type, dataset_name),
            **dataset_spec.get("metric_kwargs", {}),
        }
        metric = metric_class(**metric_kwargs)
        metric.metric_type = metric_type
        metrics[dataset_name] = metric
    return metrics


def build_processors(config):
    apply_dataset_register()
    deploy_datasets = _load_dataset_specs_from_config(
        config,
        config_key="deploy_specs",
        attr_name="deploy_datasets",
    )
    if not deploy_datasets:
        return {}

    processors = {}
    for dataset_spec in deploy_datasets:
        dataset_spec = dataset_spec.copy()
        dataset_type = dataset_spec.pop("dataset_type")
        dataset_name = dataset_spec["dataset_name"]
        build_func = PROCESSOR_BUILD_FUNCS.get(dataset_type)
        if build_func is None:
            raise KeyError(
                f"Dataset type `{dataset_type}` has not been registered."
            )
        processors[dataset_name] = build_func(config, **dataset_spec)
    return processors
