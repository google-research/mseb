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

from absl import flags
from absl.testing import absltest
from mseb import flag_values


class FlagValuesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.fv = flags.FlagValues()
    self.flag = flags.DEFINE_string(
        "test_flag", "default", "Test flag.", flag_values=self.fv
    )
    self.none_flag = flags.DEFINE_string(
        "none_flag", None, "Test flag.", flag_values=self.fv
    )

  def test_returns_parsed_value(self):
    self.fv(["test", "--test_flag=parsed"])
    self.assertEqual(flag_values.value_or_default(self.flag, self.fv), "parsed")

  def test_returns_default_when_unparsed(self):
    with self.assertRaises(flags.UnparsedFlagAccessError):
      _ = self.flag.value
    self.assertEqual(
        flag_values.value_or_default(self.flag, self.fv), "default"
    )
    self.assertIsNone(flag_values.value_or_default(self.none_flag, self.fv))

  def test_returns_assigned_value_when_unparsed(self):
    self.fv.test_flag = "assigned"
    with self.assertRaises(flags.UnparsedFlagAccessError):
      _ = self.flag.value
    self.assertEqual(
        flag_values.value_or_default(self.flag, self.fv), "assigned"
    )


if __name__ == "__main__":
  absltest.main()
