# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

# Extracted unchanged dataclasses from KernelBlaster agents/database.py.
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass
class StateProfile:
    """Qualitative state profile with primary and secondary characteristics."""
    state_name: str
    primary_bottleneck: str  # memory_bound, compute_bound, latency_bound, hybrid_bound
    secondary_characteristics: List[str]
    performance_signature: str
    context_description: str
    relative_patterns: Dict[str, str]  # Qualitative patterns instead of numerical values


@dataclass
class OptimizationEntry:
    technique: str
    predicted_improvement: Optional[float] = None
    description: str = ""
    category: str = ""  # memory, compute, latency, etc.
    actual_improvement: Optional[float] = None
    confidence_score: float = 0.5
    last_updated: Optional[str] = None
    usage_count: int = 0
    # Speedup tracking fields
    predicted_speedup: float = 1.0  # Expected speedup (ratio)
    actual_speedup: Optional[float] = None  # Most recent speedup measurement
    initial_elapsed_cycles: Optional[int] = None  # Baseline elapsed cycles
