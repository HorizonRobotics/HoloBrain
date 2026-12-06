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

"""Load dataset lists from one module/file or comma-separated references."""

import importlib
import importlib.util
from pathlib import Path
from types import ModuleType


def load_module_from_ref(module_ref: str) -> ModuleType:
    """Import a module name or execute a Python specs file."""
    module_path = Path(module_ref)
    if module_ref.endswith(".py") or module_path.is_file():
        if not module_path.is_absolute():
            module_path = module_path.resolve()
        spec = importlib.util.spec_from_file_location(
            module_path.stem, module_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load dataset specs: {module_ref}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(module_ref)


def load_dataset_specs(
    module_refs: str,
    attr_name: str,
    required: bool = False,
):
    """Combine lists in reference order, rejecting overlapping dataset names.

    A single reference retains its original attribute value. Missing optional
    attributes contribute no datasets; absent lists across all refs yield None.
    """
    if not isinstance(module_refs, str):
        raise TypeError("`dataset_specs` must be a module reference string.")
    refs = [ref.strip() for ref in module_refs.split(",")]
    if any(not ref for ref in refs):
        raise ValueError("`dataset_specs` contains an empty module reference.")
    combined = None
    sources = {}
    for ref in refs:
        module = load_module_from_ref(ref)
        if not hasattr(module, attr_name):
            if required:
                raise AttributeError(
                    f"Dataset specs module {ref!r} must define `{attr_name}`."
                )
            continue
        specs = getattr(module, attr_name)
        if len(refs) == 1:
            return specs
        if specs is None:
            continue
        if combined is None:
            combined = []
        for spec in specs:
            name = spec["dataset_name"]
            if name in sources:
                raise ValueError(
                    f"Duplicate dataset {name!r} in `{attr_name}` from "
                    f"{sources[name]!r} and {ref!r}. Select disjoint specs."
                )
            sources[name] = ref
            combined.append(spec)
    return combined
