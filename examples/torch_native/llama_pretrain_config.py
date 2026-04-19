# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value is None else int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if value is None else float(value)


data_config = dict(
    seqlen=_env_int("MAGI_EXAMPLE_SEQLEN", 2048),
    batch_size=_env_int("MAGI_EXAMPLE_BATCH_SIZE", 8),
)

train_config = dict(
    train_iters=_env_int("MAGI_EXAMPLE_TRAIN_ITERS", 10),
    optimizer_config=dict(
        learning_rate=_env_float("MAGI_EXAMPLE_LR", 1e-3),
        weight_decay=_env_float("MAGI_EXAMPLE_WEIGHT_DECAY", 1e-2),
        max_clip_grad_norm=_env_float("MAGI_EXAMPLE_MAX_CLIP_GRAD_NORM", 1.0),
        grad_rescale_factor=_env_float("MAGI_EXAMPLE_GRAD_RESCALE_FACTOR", 1e2),
    ),
)

parallel_config = dict(
    context_parallel_size=_env_int("MAGI_EXAMPLE_CP_SIZE", 2),
    context_parallel_backend=os.environ.get(
        "MAGI_EXAMPLE_CP_BACKEND", "magi_attention"
    ),
)
