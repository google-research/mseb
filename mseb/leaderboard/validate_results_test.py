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

"""Tests for MSEB leaderboard submission validation CLI."""

from __future__ import annotations

import json
import math
import os
import pathlib
import sys
from unittest import mock

from absl import app
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized

_LEADERBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
if _LEADERBOARD_DIR not in sys.path:
  sys.path.append(_LEADERBOARD_DIR)

# Resolved via sys.path / BUILD imports=["."] to avoid mseb/leaderboard.py
# package shadowing when running outside Blaze.
# pylint: disable=g-import-not-at-top
import validate_results  # pyrefly: ignore[missing-import]
# pylint: enable=g-import-not-at-top


def _make_record(
    slug: str = 'test-asr-v1',
    *,
    task_name: str = 'SVQEnUsSpeechTranscription',
    task_type: str = 'SpeechTranscription',
    main_score: str = 'WER',
    scores: list[dict[str, object]] | None = None,
) -> dict[str, object]:
  default_scores: list[dict[str, object]] = [
      {'metric': 'WER', 'value': 0.12, 'min': 0.0, 'max': float('inf')},
      {'metric': 'NoResultRate', 'value': 0.0},
  ]
  return {
      'name': slug,
      'sub_task_name': 'speech_transcription',
      'task_metadata': {
          'name': task_name,
          'type': task_type,
          'main_score': main_score,
      },
      'scores': default_scores if scores is None else scores,
  }


def _make_model_json_payload(
    slug: str = 'test-asr-v1', **overrides: object
) -> dict[str, object]:
  payload: dict[str, object] = {
      'name': slug,
      'url': f'https://example.com/{slug}',
      'org': 'ExampleOrg',
      'model_type': 'ASR',
      'open_weights': False,
      'architecture': 'Example Audio Transformer',
      'params': '—',
  }
  payload.update(overrides)
  return payload


def _write_model_submission(
    results_dir: pathlib.Path,
    slug: str,
    *,
    sub_config: str | None = None,
    filename: str = 'SVQEnUsSpeechTranscription.jsonl',
    record: dict[str, object] | None = None,
    include_model_json: bool = True,
    model_json_payload: object | None = None,
) -> pathlib.Path:
  top_dir = results_dir / slug
  top_dir.mkdir(parents=True, exist_ok=True)
  if include_model_json:
    payload = (
        model_json_payload
        if model_json_payload is not None
        else _make_model_json_payload(slug)
    )
    (top_dir / 'model.json').write_text(json.dumps(payload), encoding='utf-8')
  target_dir = top_dir / sub_config if sub_config else top_dir
  target_dir.mkdir(parents=True, exist_ok=True)
  rec = (
      record
      if record is not None
      else _make_record(slug, task_name=filename.removesuffix('.jsonl'))
  )
  (target_dir / filename).write_text(json.dumps(rec) + '\n', encoding='utf-8')
  return target_dir


class ValidateResultsTest(parameterized.TestCase):

  def test_valid_submission_passes_and_formats_report(self):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_model_submission(results_dir, 'test-asr-v1')

    result = validate_results.validate_submission(
        results_dir, model='test-asr-v1/'
    )
    self.assertEmpty(result.errors)
    self.assertEmpty(result.warnings)
    self.assertEqual(result.models_checked, ('test-asr-v1',))
    self.assertIn('test-asr-v1', result.overall_table)
    self.assertLen(result.task_averages, 1)
    self.assertEqual(result.task_averages[0].task_key, 'transcription')

    report = validate_results.format_report(result)
    self.assertIn('Overall Leaderboard Row(s)', report)
    self.assertIn('Task [transcription]', report)

  def test_decision_model_type_submission_passes(self):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_model_submission(
        results_dir,
        'gemini-decision-1',
        model_json_payload=_make_model_json_payload(
            'gemini-decision-1', model_type='Decision'
        ),
    )

    result = validate_results.validate_submission(
        results_dir, model='gemini-decision-1'
    )
    self.assertEmpty(result.errors)
    self.assertEmpty(result.warnings)
    self.assertIn('Decision', result.overall_table)

  @parameterized.named_parameters(
      ('debug_filename', 'SVQEnUsSpeechTranscriptionDebug.jsonl', None),
      ('compact_filename', 'SVQEnUsSpeechTranscriptionCompact.jsonl', None),
      ('lowercase_debug_filename', 'svq_debug.jsonl', None),
      (
          'renamed_file_with_debug_metadata',
          'SVQEnUsSpeechTranscription.jsonl',
          'SVQEnUsSpeechTranscriptionDebug',
      ),
      (
          'renamed_file_with_compact_metadata',
          'SVQEnUsSpeechTranscription.jsonl',
          'SVQEnUsSpeechTranscriptionCompact',
      ),
  )
  def test_rejects_debug_and_compact_unless_allowed(
      self, filename: str, task_name_override: str | None
  ):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    rec = _make_record(
        'debug-model',
        task_name=task_name_override or filename.removesuffix('.jsonl'),
    )
    _write_model_submission(
        results_dir, 'debug-model', filename=filename, record=rec
    )

    result = validate_results.validate_submission(
        results_dir, model='debug-model'
    )
    self.assertIn('Debug/Compact', '\n'.join(result.errors))

    allowed = validate_results.validate_submission(
        results_dir, model='debug-model', allow_non_full=True
    )
    self.assertEmpty(allowed.errors)

  @parameterized.named_parameters(
      ('no_result_rate', 'NoResultRate'),
      ('missing_result_rate', 'MissingResultRate'),
      ('invalid_result_rate', 'InvalidResultRate'),
  )
  def test_nonzero_error_rate_fails_by_default_and_warns_non_strict(
      self, metric: str
  ):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    rec = _make_record(
        'partial-model',
        scores=[
            {'metric': 'WER', 'value': 0.12},
            {'metric': metric, 'value': 0.05},
        ],
    )
    _write_model_submission(results_dir, 'partial-model', record=rec)

    strict = validate_results.validate_submission(
        results_dir, model='partial-model'
    )
    self.assertIn(metric, '\n'.join(strict.errors))

    non_strict = validate_results.validate_submission(
        results_dir, model='partial-model', strict_error_rates=False
    )
    self.assertEmpty(non_strict.errors)
    self.assertIn(metric, '\n'.join(non_strict.warnings))

  @parameterized.named_parameters(
      ('nan_rate', math.nan),
      ('negative_rate', -0.1),
      ('over_one_rate', 1.2),
      ('bool_false', False),
      ('bool_true', True),
      ('string_rate', '0.5'),
      ('none_rate', None),
  )
  def test_invalid_error_rate_values_always_fail(self, bad_value: object):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    rec = _make_record(
        'bad-rate-model',
        scores=[
            {'metric': 'WER', 'value': 0.12},
            {'metric': 'NoResultRate', 'value': bad_value},
        ],
    )
    _write_model_submission(results_dir, 'bad-rate-model', record=rec)

    result = validate_results.validate_submission(
        results_dir, model='bad-rate-model', strict_error_rates=False
    )
    self.assertIn('NoResultRate', '\n'.join(result.errors))

  @parameterized.named_parameters(
      ('empty_object', {}),
      (
          'missing_scores',
          {
              'name': 'm',
              'sub_task_name': 's',
              'task_metadata': {
                  'name': 'T',
                  'type': 'SpeechTranscription',
                  'main_score': 'WER',
              },
          },
      ),
      (
          'nan_primary_score',
          _make_record('m', scores=[{'metric': 'WER', 'value': math.nan}]),
      ),
      (
          'missing_primary_metric',
          _make_record('m', scores=[{'metric': 'CER', 'value': 0.1}]),
      ),
  )
  def test_schema_invalid_records_fail(self, bad_record: dict[str, object]):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_model_submission(results_dir, 'broken-schema', record=bad_record)

    result = validate_results.validate_submission(
        results_dir, model='broken-schema'
    )
    self.assertNotEmpty(result.errors)

  def test_whitespace_main_score_emits_single_error(self):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_model_submission(
        results_dir,
        'ws-main-score',
        record=_make_record('ws-main-score', main_score='   '),
    )
    result = validate_results.validate_submission(
        results_dir, model='ws-main-score'
    )
    self.assertLen(result.errors, 1)
    self.assertIn('task_metadata.main_score', result.errors[0])

  def test_empty_malformed_and_deeply_nested_jsonl_report_errors(self):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    model_dir = _write_model_submission(results_dir, 'bad-jsonl')
    (model_dir / 'SVQEnUsSpeechTranscription.jsonl').write_text(
        '\n   \n', encoding='utf-8'
    )
    empty_res = validate_results.validate_submission(
        results_dir, model='bad-jsonl'
    )
    self.assertIn('Empty JSONL file', '\n'.join(empty_res.errors))

    (model_dir / 'SVQEnUsSpeechTranscription.jsonl').write_text(
        '{not valid json}\n', encoding='utf-8'
    )
    bad_json_res = validate_results.validate_submission(
        results_dir, model='bad-jsonl'
    )
    self.assertIn('Invalid JSON', '\n'.join(bad_json_res.errors))

    with mock.patch.object(
        json, 'loads', side_effect=RecursionError('maximum recursion depth')
    ):
      nested_errors, _ = validate_results._validate_jsonl_lines(
          ['{"a": 1}\n'],
          'nested.jsonl',
          allow_non_full=False,
          strict_error_rates=True,
      )
    self.assertIn('Invalid JSON', '\n'.join(nested_errors))

  @parameterized.named_parameters(
      ('missing_file', False, None),
      ('non_object', True, ['not', 'an', 'object']),
      ('blank_name', True, _make_model_json_payload('m', name='  ')),
      (
          'missing_scheme',
          True,
          _make_model_json_payload('m', url='huggingface.co/org/m'),
      ),
      (
          'url_with_space',
          True,
          _make_model_json_payload('m', url='https://example.com/a b'),
      ),
      (
          'malformed_ipv6',
          True,
          _make_model_json_payload('m', url='https://[::1'),
      ),
      (
          'hostless_netloc',
          True,
          _make_model_json_payload('m', url='https://:80/path'),
      ),
      (
          'embedded_userinfo',
          True,
          _make_model_json_payload('m', url='https://user:pass@example.com/m'),
      ),
      (
          'markdown_breakout',
          True,
          _make_model_json_payload('m', url='https://example.com/m)injected'),
      ),
      (
          'html_angle',
          True,
          _make_model_json_payload('m', url='https://example.com/<script>'),
      ),
      (
          'control_char',
          True,
          _make_model_json_payload('m', url='https://example.com/\x01'),
      ),
      ('blank_org', True, _make_model_json_payload('m', org='  ')),
      ('blank_model_type', True, _make_model_json_payload('m', model_type='')),
      (
          'invalid_model_type',
          True,
          _make_model_json_payload('m', model_type='UnknownType'),
      ),
      (
          'string_open_weights',
          True,
          _make_model_json_payload('m', open_weights='true'),
      ),
      (
          'missing_open_weights',
          True,
          {
              k: v
              for k, v in _make_model_json_payload('m').items()
              if k != 'open_weights'
          },
      ),
      (
          'blank_architecture',
          True,
          _make_model_json_payload('m', architecture='  '),
      ),
      ('blank_params', True, _make_model_json_payload('m', params='')),
      (
          'org_markdown_injection',
          True,
          _make_model_json_payload('m', org='[Evil](https://evil.example)'),
      ),
      (
          'architecture_html_injection',
          True,
          _make_model_json_payload('m', architecture='Model <script>'),
      ),
      (
          'params_newline_injection',
          True,
          _make_model_json_payload('m', params='7B\n<img src=x>'),
      ),
  )
  def test_invalid_model_json_reports_error(
      self, include_model_json: bool, payload: object | None
  ):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_model_submission(
        results_dir,
        'bad-meta-model',
        include_model_json=include_model_json,
        model_json_payload=payload,
    )

    result = validate_results.validate_submission(
        results_dir, model='bad-meta-model'
    )
    self.assertIn('model.json', '\n'.join(result.errors))

  def test_non_utf8_files_return_errors_instead_of_crashing(self):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    model_dir = results_dir / 'binary-model'
    model_dir.mkdir(parents=True)
    (model_dir / 'model.json').write_bytes(b'\xff\xfe')
    (model_dir / 'SVQEnUsSpeechTranscription.jsonl').write_bytes(b'\x80\x81')

    result = validate_results.validate_submission(
        results_dir, model='binary-model'
    )
    self.assertGreaterEqual(len(result.errors), 2)

  def test_asr_subconfig_inherits_parent_model_json_and_validates_override(
      self,
  ):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    sub_dir = _write_model_submission(
        results_dir, 'cascade-model', sub_config='asr=whisper'
    )

    by_top = validate_results.validate_submission(
        results_dir, model='cascade-model'
    )
    self.assertEmpty(by_top.errors)
    self.assertLen(by_top.task_averages, 1)
    self.assertEqual(
        by_top.task_averages[0].entry_id, 'cascade-model/asr=whisper'
    )

    by_sub = validate_results.validate_submission(
        results_dir, model='cascade-model/asr=whisper/'
    )
    self.assertEmpty(by_sub.errors)
    self.assertEqual(by_sub.models_checked, ('cascade-model/asr=whisper',))

    (sub_dir / 'model.json').write_text('{bad json', encoding='utf-8')
    broken_override = validate_results.validate_submission(
        results_dir, model='cascade-model'
    )
    self.assertIn('model.json', '\n'.join(broken_override.errors))

  @parameterized.named_parameters(
      ('parent_traversal', '../escape'),
      ('absolute_path', '/tmp/escape'),
      ('hidden_dir', '.hidden'),
      ('too_deep', 'first/second/third'),
  )
  def test_rejects_invalid_model_slugs(self, bad_slug: str):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    result = validate_results.validate_submission(results_dir, model=bad_slug)
    self.assertNotEmpty(result.errors)

  def test_rejects_symlinks_and_cyclic_directories(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    results_dir = root / 'results'
    outside_dir = root / 'outside'
    results_dir.mkdir()
    outside_dir.mkdir()
    (outside_dir / 'secret.jsonl').write_text(
        json.dumps(_make_record('outside')) + '\n', encoding='utf-8'
    )

    with mock.patch.object(
        validate_results.aggregator, 'build_leaderboard_tables'
    ) as mock_build:
      # Top-level symlinked model directory rejected in both modes without
      # invoking leaderboard aggregation.
      (results_dir / 'linked-model').symlink_to(outside_dir)
      targeted_link = validate_results.validate_submission(
          results_dir, model='linked-model'
      )
      self.assertIn('Symlink', '\n'.join(targeted_link.errors))
      self.assertEmpty(targeted_link.task_averages)

      all_link = validate_results.validate_submission(results_dir, model='')
      self.assertIn('Symlink', '\n'.join(all_link.errors))
      self.assertEmpty(all_link.task_averages)

      # Even targeting a clean sibling model aborts before aggregation when
      # another symlink exists under results_dir.
      clean_dir = _write_model_submission(results_dir, 'clean-model')
      sibling_res = validate_results.validate_submission(
          results_dir, model='clean-model'
      )
      self.assertIn('linked-model', '\n'.join(sibling_res.errors))
      self.assertEmpty(sibling_res.task_averages)

      # Dual cyclic subdirectory symlinks + symlinked JSONL terminate
      # immediately and never reach build_leaderboard_tables.
      (results_dir / 'linked-model').unlink()
      (clean_dir / 'loop1').symlink_to(clean_dir)
      (clean_dir / 'loop2').symlink_to(clean_dir)
      (clean_dir / 'linked.jsonl').symlink_to(outside_dir / 'secret.jsonl')
      res = validate_results.validate_submission(
          results_dir, model='clean-model'
      )
      joined = '\n'.join(res.errors)
      self.assertIn('loop1', joined)
      self.assertIn('loop2', joined)
      self.assertIn('linked.jsonl', joined)
      self.assertEmpty(res.task_averages)
      mock_build.assert_not_called()

  def test_all_models_mode_skips_placeholder_while_targeted_mode_errors(self):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_model_submission(results_dir, 'real-model')
    placeholder = results_dir / 'placeholder-model'
    placeholder.mkdir()
    (placeholder / 'model.json').write_text(
        json.dumps(
            _make_model_json_payload('placeholder', url='https://example.com/p')
        ),
        encoding='utf-8',
    )

    all_res = validate_results.validate_submission(results_dir, model='')
    self.assertEmpty(all_res.errors)
    self.assertIn('placeholder', '\n'.join(all_res.warnings))

    targeted_res = validate_results.validate_submission(
        results_dir, model='placeholder-model'
    )
    self.assertIn('No .jsonl result files', '\n'.join(targeted_res.errors))

  def test_format_report_caps_warnings(self):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    many_warnings = validate_results.ValidationResult(
        results_dir=results_dir,
        models_checked=('real-model',),
        errors=(),
        warnings=tuple(f'warn {i}' for i in range(5)),
        overall_table='',
        task_averages=(),
    )
    report = validate_results.format_report(many_warnings, max_warnings=2)
    self.assertIn('warn 0', report)
    self.assertIn('warn 1', report)
    self.assertIn('3 more warning(s) omitted', report)

  def test_missing_model_and_results_dir_report_errors(self):
    temp_root = pathlib.Path(self.create_tempdir().full_path)
    missing_dir = validate_results.validate_submission(
        temp_root / 'nonexistent', model='any'
    )
    self.assertIn('does not exist', '\n'.join(missing_dir.errors))

    missing_model = validate_results.validate_submission(
        temp_root, model='does-not-exist'
    )
    self.assertLen(missing_model.errors, 1)
    self.assertIn('does not exist', missing_model.errors[0])

  def test_resolve_results_dir_prefers_custom_then_env_then_space_then_repo(
      self,
  ):
    temp_root = pathlib.Path(self.create_tempdir().full_path)
    custom = temp_root / 'custom'
    env_dir = temp_root / 'env'
    self.assertEqual(
        validate_results.resolve_results_dir(str(custom)), custom.resolve()
    )
    with mock.patch.dict(os.environ, {'MSEB_RESULTS_DIR': str(env_dir)}):
      self.assertEqual(
          validate_results.resolve_results_dir(), env_dir.resolve()
      )

    fake_repo = temp_root / 'repo'
    fake_lb = fake_repo / 'leaderboard'
    repo_results = fake_repo / 'results'
    space_results = fake_lb / 'results'
    fake_lb.mkdir(parents=True)
    repo_results.mkdir()
    fake_file = fake_lb / 'validate_results.py'
    with mock.patch.dict(os.environ, {}, clear=True):
      with mock.patch.object(validate_results, '__file__', str(fake_file)):
        self.assertEqual(
            validate_results.resolve_results_dir(), repo_results.resolve()
        )
        space_results.mkdir()
        self.assertEqual(
            validate_results.resolve_results_dir(), space_results.resolve()
        )

  def test_main_exit_codes_and_usage_error(self):
    results_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_model_submission(results_dir, 'cli-ok')
    with flagsaver.flagsaver(
        results_dir=str(results_dir), model='cli-ok'
    ):
      validate_results.main(['validate_results'])

    with flagsaver.flagsaver(
        results_dir=str(results_dir), model='missing-model'
    ):
      with self.assertRaises(SystemExit) as ctx:
        validate_results.main(['validate_results'])
      self.assertEqual(ctx.exception.code, 1)

    with self.assertRaises(app.UsageError):
      validate_results.main(['validate_results', 'extra-arg'])


if __name__ == '__main__':
  absltest.main()
