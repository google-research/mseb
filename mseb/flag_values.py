# Copyright 2026 The MSEB Authors.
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

"""Helpers for reading absl flags from code that may run without `absl.app`."""

from typing import TypeVar, cast

from absl import flags

_T = TypeVar("_T")


def value_or_default(
    flag: flags.FlagHolder[_T], flag_values: flags.FlagValues = flags.FLAGS
) -> _T:
  """Returns the flag's current value, even if flags have not been parsed.

  MSEB library code reads flags such as `--dataset_basepath` lazily. Binaries
  parse flags in `absl.app.run`, but notebooks import MSEB without parsing
  flags, where `flag.value` raises `UnparsedFlagAccessError`. In that case this
  reads the value stored on the `Flag` entry instead, which is the default
  unless it was assigned programmatically (e.g. `FLAGS.dataset_basepath = ...`).

  Args:
    flag: The flag to read.
    flag_values: The `FlagValues` that `flag` is registered in.

  Returns:
    The parsed or assigned flag value, otherwise its default.
  """
  try:
    return flag.value
  except flags.UnparsedFlagAccessError:
    return cast(_T, flag_values[flag.name].value)
