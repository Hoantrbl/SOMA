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
# limitations under the License.


def __getattr__(name):
    if name in {"SOMA", "SOMAConfig"}:
        from .soma import SOMA, SOMAConfig

        return {"SOMA": SOMA, "SOMAConfig": SOMAConfig}[name]
    if name == "SOMAInfer":
        from .soma_infer import SOMAInfer

        return SOMAInfer
    if name == "Gr00tPolicy":
        from .policy import Gr00tPolicy

        return Gr00tPolicy
    if name == "GR00T_N1_5":
        from .gr00t_n1 import GR00T_N1_5

        return GR00T_N1_5
    raise AttributeError(name)
