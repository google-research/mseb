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

import base64
import dataclasses
import io
import math
import os
import pathlib
import pickle
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import litellm
from litellm.types.utils import Embedding
from litellm.types.utils import EmbeddingResponse
from mseb import types
from mseb import utils
from mseb.encoders import encoder_registry
from mseb.encoders import prompt as prompt_lib
from mseb.encoders.registration import litellm as _  # pylint: disable=unused-import
import numpy as np
import pytest
from scipy.io import wavfile

encoder_lib = pytest.importorskip('mseb.encoders.litellm_embedding_encoder')


def _make_response(
    vector: list[float], model: str = 'test_model'
) -> EmbeddingResponse:
  return EmbeddingResponse(
      data=[Embedding(embedding=vector, index=0, object='embedding')],
      model=model,
      object='list',
  )


def _decode_wav_data_uri(data_uri: str) -> tuple[int, np.ndarray]:
  prefix = 'data:audio/wav;base64,'
  assert data_uri.startswith(prefix)
  raw_bytes = base64.b64decode(data_uri[len(prefix) :])
  return wavfile.read(io.BytesIO(raw_bytes))


def _make_sound(duration_sec: float, sample_rate: int = 16000) -> types.Sound:
  num_samples = int(duration_sec * sample_rate)
  t = np.linspace(
      0.0, duration_sec, num_samples, endpoint=False, dtype=np.float32
  )
  waveform = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
  return types.Sound(
      # jaxtyping Array annotation does not accept np.ndarray in pyrefly.
      waveform=waveform,  # pyrefly: ignore[bad-argument-type]
      context=types.SoundContextParams(
          id=f'sound_{duration_sec}s',
          sample_rate=sample_rate,
          length=num_samples,
          waveform_start_second=0.0,
          waveform_end_second=duration_sec,
      ),
  )


class _DummyTask:

  def __init__(self, name: str, subtype: str):
    self.metadata = types.TaskMetadata(
        name=name,
        description='dummy',
        reference='https://example.com',
        type=name,
        category='speech',
        main_score='Accuracy',
        revision='1.0.0',
        dataset=types.Dataset(path='https://example.com', revision='1'),
        scores=[
            types.Score(
                metric='Accuracy',
                description='Overall accuracy',
                value=0.0,
                min=0.0,
                max=1.0,
            )
        ],
        eval_splits=['test'],
        eval_langs=['en-US'],
        domains=['speech'],
        task_subtypes=[subtype],
    )


class LiteLLMEmbeddingEncoderTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, 'testdata'
    )
    with open(os.path.join(testdata_path, 'roses-are.wav'), 'rb') as f:
      wav_bytes = f.read()
      samples, sample_rate = utils.wav_bytes_to_waveform(wav_bytes)
    self.test_sound = types.Sound(
        waveform=samples,  # pyrefly: ignore[bad-argument-type]
        context=types.SoundContextParams(
            id='test',
            sample_rate=sample_rate,
            length=len(samples),
            waveform_start_second=0.0,
            waveform_end_second=len(samples) / sample_rate,
        ),
    )
    self.mock_embedding = self.enter_context(
        mock.patch.object(litellm, 'embedding', autospec=True)
    )

  def test_encode_sound_sends_audio_alone_ignoring_text_prompt(self):
    self.mock_embedding.side_effect = [
        _make_response([0.1, 0.2, 0.3]),
        _make_response([0.4, 0.5, 0.6]),
    ]
    embedding_encoder = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_api_key',
        prompt=prompt_lib.DefaultPrompt('Query instruction: {text}'),
        embedding_dim=3,
    )
    embedding_encoder.setup()

    outputs = embedding_encoder.encode([self.test_sound] * 2)

    self.assertLen(outputs, 2)
    self.assertEqual(self.mock_embedding.call_count, 2)
    for call in self.mock_embedding.call_args_list:
      sent_inputs = call.kwargs['input']
      self.assertLen(sent_inputs, 1)
      self.assertStartsWith(sent_inputs[0], 'data:audio/wav;base64,')

    output0, output1 = outputs
    assert isinstance(output0, types.SoundEmbedding)
    assert isinstance(output1, types.SoundEmbedding)
    self.assertEqual(output0.embedding.shape, (1, 3))
    self.assertSequenceAlmostEqual(
        output0.embedding[0].tolist(), [0.1, 0.2, 0.3], places=6
    )
    self.assertSequenceAlmostEqual(
        output1.embedding[0].tolist(), [0.4, 0.5, 0.6], places=6
    )
    self.assertEqual(output0.timestamps.shape, (1, 2))
    self.assertEqual(output0.timestamps[0, 0], 0.0)
    self.assertAlmostEqual(output0.timestamps[0, 1], 3.0763125, places=6)  # pyrefly: ignore[no-matching-overload]

  def test_forwards_embedding_purpose_region_dimensions_and_bearer_env(self):
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'AWS_BEARER_TOKEN_BEDROCK': 'env_bedrock_token',
                'AWS_REGION_NAME': 'us-east-1',
            },
            clear=False,
        )
    )
    self.mock_embedding.return_value = _make_response(
        [0.5, -0.5, 0.5, -0.5],
        model='bedrock/amazon.nova-2-multimodal-embeddings-v1:0',
    )
    embedding_encoder = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='bedrock/amazon.nova-2-multimodal-embeddings-v1:0',
        dimensions=4,
        embedding_purpose='CLASSIFICATION',
        extra_params={'customParam': 'val'},
    )
    embedding_encoder.setup()

    text_item = types.Text(
        text='hello world', context=types.TextContextParams(id='t1')
    )
    outputs = embedding_encoder.encode([text_item])

    self.assertLen(outputs, 1)
    self.assertEqual(embedding_encoder.embedding_dim, 4)
    self.mock_embedding.assert_called_once()
    call_kwargs = self.mock_embedding.call_args.kwargs
    self.assertEqual(call_kwargs['api_key'], 'env_bedrock_token')
    self.assertEqual(call_kwargs['aws_region_name'], 'us-east-1')
    self.assertEqual(call_kwargs['embeddingPurpose'], 'CLASSIFICATION')
    self.assertEqual(call_kwargs['dimensions'], 4)
    self.assertEqual(call_kwargs['customParam'], 'val')
    self.assertEqual(call_kwargs['input'], ['hello world'])

  def test_embedding_dim_alone_does_not_forward_dimensions_to_api(self):
    self.mock_embedding.return_value = _make_response([0.1, 0.2, 0.3, 0.4])
    embedding_encoder = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='openai/text-embedding-ada-002',
        api_key='test_key',
        embedding_dim=4,
    )
    embedding_encoder.setup()

    text_item = types.Text(
        text='hello world', context=types.TextContextParams(id='t1')
    )
    outputs = embedding_encoder.encode([text_item])

    self.assertLen(outputs, 1)
    self.assertEqual(embedding_encoder.embedding_dim, 4)
    self.mock_embedding.assert_called_once()
    self.assertNotIn('dimensions', self.mock_embedding.call_args.kwargs)

  def test_chunks_long_audio_pads_short_tail_and_pools(self):
    # 60.3 s -> three chunks with max=30s, min=1s: 30.0s, 30.0s, and 0.3s
    # (padded to 1.0s on the wire, weighted by unpadded 0.3s in pooling).
    long_sound = _make_sound(duration_sec=60.3, sample_rate=1000)
    self.mock_embedding.side_effect = [
        _make_response([1.0, 0.0, 0.0]),
        _make_response([1.0, 0.0, 0.0]),
        _make_response([0.0, 1.0, 0.0]),
    ]
    embedding_encoder = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='bedrock/amazon.nova-2-multimodal-embeddings-v1:0',
        api_key='test_key',
        embedding_dim=3,
        min_audio_length_sec=1.0,
        max_audio_length_sec=30.0,
    )
    embedding_encoder.setup()

    outputs = embedding_encoder.encode([long_sound])

    self.assertLen(outputs, 1)
    self.assertEqual(self.mock_embedding.call_count, 3)
    sent_durations = []
    for call in self.mock_embedding.call_args_list:
      sr, wav_arr = _decode_wav_data_uri(call.kwargs['input'][0])
      sent_durations.append(wav_arr.shape[0] / sr)
    self.assertSequenceAlmostEqual(sent_durations, [30.0, 30.0, 1.0], places=4)

    # Unpadded sample weights: 30000, 30000, 300 -> [60000, 300, 0], L2-normed.
    norm = math.hypot(60000.0, 300.0)
    expected = [60000.0 / norm, 300.0 / norm, 0.0]
    out = outputs[0]
    assert isinstance(out, types.SoundEmbedding)
    self.assertSequenceAlmostEqual(
        out.embedding[0].tolist(), expected, places=5
    )
    self.assertAlmostEqual(float(out.timestamps[0, 1]), 60.3, places=4)
    self.assertEqual(
        embedding_encoder.stats,
        encoder_lib.CallStats(
            total_calls=3,
            retried_calls=0,
            failed_calls=0,
            failed_items=0,
            chunked_items=1,
        ),
    )

  def test_retries_stop_on_success_and_count_failed_calls(self):
    self.mock_embedding.side_effect = [
        _make_response([1.0, 0.0]),
        RuntimeError('transient throttle'),
        _make_response([0.0, 1.0]),
        RuntimeError('permanent error 1'),
        RuntimeError('permanent error 2'),
    ]
    embedding_encoder = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
        max_num_retry=2,
        wait_time=0.0,
    )
    embedding_encoder.setup()

    texts = [
        types.Text(text=f'item_{i}', context=types.TextContextParams(id=f'{i}'))
        for i in range(3)
    ]
    outputs = embedding_encoder.encode(texts)

    self.assertLen(outputs, 3)
    self.assertEqual(self.mock_embedding.call_count, 5)
    for out, expected in zip(
        outputs, ([1.0, 0.0], [0.0, 1.0], [0.0, 0.0]), strict=True
    ):
      assert isinstance(out, types.TextEmbedding)
      self.assertSequenceAlmostEqual(
          out.embedding[0].tolist(), expected, places=6
      )
    self.assertEqual(
        embedding_encoder.stats,
        encoder_lib.CallStats(
            total_calls=3,
            retried_calls=2,
            failed_calls=1,
            failed_items=1,
            chunked_items=0,
        ),
    )

  def test_fail_on_error_raises_after_retries(self):
    self.mock_embedding.side_effect = RuntimeError('Bedrock 429')
    embedding_encoder = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
        max_num_retry=2,
        wait_time=0.0,
        fail_on_error=True,
    )
    embedding_encoder.setup()

    with self.assertRaisesRegex(RuntimeError, 'Failed to get audio embedding'):
      embedding_encoder.encode([self.test_sound])
    self.assertEqual(embedding_encoder.stats.failed_calls, 1)
    self.assertEqual(embedding_encoder.stats.failed_items, 1)

  @parameterized.named_parameters(
      dict(
          testcase_name='classification_task',
          subtype='classification',
          expected_purpose='CLASSIFICATION',
      ),
      dict(
          testcase_name='clustering_task',
          subtype='clustering',
          expected_purpose='CLUSTERING',
      ),
      dict(
          testcase_name='unmapped_subtype_falls_back_to_default',
          subtype='retrieval',
          expected_purpose='GENERIC_RETRIEVAL',
      ),
  )
  def test_resolves_task_specific_purpose(
      self, subtype: str, expected_purpose: str
  ):
    self.mock_embedding.return_value = _make_response([0.1, 0.2])
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
        task_embedding_purposes={
            'classification': 'CLASSIFICATION',
            'clustering': 'CLUSTERING',
        },
        default_embedding_purpose='GENERIC_RETRIEVAL',
    )
    enc.set_task(_DummyTask(name='DummyTask', subtype=subtype))
    enc.setup()

    outputs = enc.encode([self.test_sound])

    self.assertLen(outputs, 1)
    self.assertEqual(
        self.mock_embedding.call_args.kwargs['embeddingPurpose'],
        expected_purpose,
    )

  def test_encoder_is_picklable_for_beam_runner(self):
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'AWS_BEARER_TOKEN_BEDROCK': 'secret_env_token',
                'AWS_REGION_NAME': 'us-east-1',
            },
            clear=True,
        )
    )
    self.mock_embedding.return_value = _make_response([0.1, 0.2, 0.3])
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='bedrock/amazon.nova-2-multimodal-embeddings-v1:0',
        embedding_dim=3,
    )
    # pylint: disable-next=g-unsafe-pickle-load
    restored = pickle.loads(pickle.dumps(enc))
    restored.setup()

    outputs = restored.encode([self.test_sound])

    self.assertLen(outputs, 1)
    self.assertEqual(restored.stats.total_calls, 1)
    # Post-setup pickling must strip env-derived credentials and reset setup.
    post_setup_payload = pickle.dumps(restored)
    self.assertNotIn(b'secret_env_token', post_setup_payload)
    # pylint: disable-next=g-unsafe-pickle-load
    restored_after_setup = pickle.loads(post_setup_payload)
    self.assertEqual(restored_after_setup.stats.total_calls, 1)
    self.assertIsNone(restored_after_setup._resolved_api_key)
    self.assertIsNone(restored_after_setup._resolved_region)
    self.assertIsNone(restored_after_setup.prompt_encode_fn)
    self.assertFalse(restored_after_setup._is_setup)

  def test_wrapped_encoders_remain_usable_after_post_setup_pickle(self):
    self.mock_embedding.return_value = _make_response([0.1, 0.2])
    collection = encoder_lib.LiteLLMEmbeddingOrLiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
    )
    collection.setup()
    collection.encode([self.test_sound])
    # pylint: disable-next=g-unsafe-pickle-load
    restored_collection = pickle.loads(pickle.dumps(collection))
    restored_collection.setup()
    self.assertLen(restored_collection.encode([self.test_sound]), 1)

    cascade = encoder_lib.LiteLLMEmbeddingTranscriptTruthEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
    )
    sound_with_text = dataclasses.replace(
        self.test_sound,
        context=dataclasses.replace(
            self.test_sound.context, text='spoken query'
        ),
    )
    cascade.setup()
    cascade.encode([sound_with_text])
    # pylint: disable-next=g-unsafe-pickle-load
    restored_cascade = pickle.loads(pickle.dumps(cascade))
    restored_cascade.setup()
    self.assertLen(restored_cascade.encode([sound_with_text]), 1)

  @parameterized.named_parameters(
      dict(
          testcase_name='prefixed_nova_model',
          model_name='bedrock/amazon.nova-2-multimodal-embeddings-v1:0',
          extra_params=None,
      ),
      dict(
          testcase_name='unprefixed_nova_model',
          model_name='amazon.nova-2-multimodal-embeddings-v1:0',
          extra_params=None,
      ),
      dict(
          testcase_name='custom_llm_provider_bedrock',
          model_name='custom-nova-endpoint',
          extra_params={'custom_llm_provider': 'bedrock'},
      ),
  )
  def test_nova_text_input_passes_explicit_text_param_for_uri_prefixes(
      self,
      model_name: str,
      extra_params: dict[str, str] | None,
  ):
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'AWS_BEARER_TOKEN_BEDROCK': 'env_bedrock_token',
                'AWS_REGION_NAME': 'us-east-1',
            },
            clear=True,
        )
    )
    self.mock_embedding.side_effect = [
        _make_response([0.1, 0.2]),
        _make_response([0.3, 0.4]),
    ]
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name=model_name,
        embedding_dim=2,
        extra_params=extra_params,
    )
    enc.setup()

    enc.encode([
        types.Text(
            text='s3://bucket/secret.txt',
            context=types.TextContextParams(id='t1'),
        ),
        types.Text(
            text='data:audio/wav;base64,AAAA',
            context=types.TextContextParams(id='t2'),
        ),
    ])

    self.assertEqual(
        self.mock_embedding.call_args_list[0].kwargs['text'],
        {'value': 's3://bucket/secret.txt', 'truncationMode': 'END'},
    )
    self.assertEqual(
        self.mock_embedding.call_args_list[1].kwargs['text'],
        {'value': 'data:audio/wav;base64,AAAA', 'truncationMode': 'END'},
    )
    self.assertEqual(
        self.mock_embedding.call_args_list[0].kwargs['api_key'],
        'env_bedrock_token',
    )
    self.assertEqual(
        self.mock_embedding.call_args_list[0].kwargs['aws_region_name'],
        'us-east-1',
    )

  def test_get_call_stats_deduplicates_shared_encoder_instances(self):
    self.mock_embedding.return_value = _make_response([0.1, 0.2])
    shared = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
    )
    collection = encoder_lib.encoder.CollectionEncoder(
        encoder_by_input_type={
            types.Sound: shared,
            types.Text: shared,
        }
    )
    collection.setup()
    collection.encode([self.test_sound])

    self.assertEqual(encoder_lib.get_call_stats(collection).total_calls, 1)

  def test_fail_on_error_raises_on_partial_chunk_failure(self):
    long_sound = _make_sound(duration_sec=60.3, sample_rate=1000)
    self.mock_embedding.side_effect = [
        _make_response([1.0, 0.0, 0.0]),
        RuntimeError('Bedrock 429 on chunk 2'),
        _make_response([0.0, 1.0, 0.0]),
    ]
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='bedrock/amazon.nova-2-multimodal-embeddings-v1:0',
        api_key='test_key',
        embedding_dim=3,
        min_audio_length_sec=1.0,
        max_audio_length_sec=30.0,
        max_num_retry=1,
        wait_time=0.0,
        fail_on_error=True,
    )
    enc.setup()

    with self.assertRaisesRegex(RuntimeError, 'Failed to get audio embedding'):
      enc.encode([long_sound])
    self.assertEqual(self.mock_embedding.call_count, 2)
    self.assertEqual(enc.stats.failed_calls, 1)
    self.assertEqual(enc.stats.failed_items, 1)

  def test_reset_stats_clears_all_counters(self):
    self.mock_embedding.return_value = _make_response([0.1, 0.2])
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
    )
    enc.setup()
    enc.encode([self.test_sound])
    self.assertEqual(enc.stats.total_calls, 1)

    enc.reset_stats()

    self.assertEqual(enc.stats, encoder_lib.CallStats())

  def test_pad_samples_with_silence_uses_dtype_appropriate_silence(self):
    pcm8 = np.array([10, 20], dtype=np.uint8)
    padded8 = encoder_lib._pad_samples_with_silence(pcm8, 4)
    self.assertEqual(padded8.tolist(), [10, 20, 128, 128])

    pcm16 = np.array([10, 20], dtype=np.int16)
    padded16 = encoder_lib._pad_samples_with_silence(pcm16, 4)
    self.assertEqual(padded16.tolist(), [10, 20, 0, 0])

  def test_invalid_audio_length_bounds_raise_value_error(self):
    wav_bytes = utils.sound_to_wav_bytes(self.test_sound)
    with self.assertRaisesRegex(ValueError, 'max_audio_length_sec'):
      encoder_lib._split_and_pad_wav_bytes(wav_bytes, max_length_sec=0.0)
    with self.assertRaisesRegex(ValueError, 'min_audio_length_sec'):
      encoder_lib._split_and_pad_wav_bytes(wav_bytes, min_length_sec=-1.0)

  def test_extra_params_rejects_reserved_keys(self):
    with self.assertRaisesRegex(ValueError, 'reserved key'):
      encoder_lib.LiteLLMEmbeddingEncoder(
          model_name='test_model',
          api_key='test_key',
          embedding_dim=2,
          extra_params={'api_key': 'override'},
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='conflicting_dim_and_dimensions',
          embedding_dim=1024,
          dimensions=3072,
          expected_regex='must match dimensions',
      ),
      dict(
          testcase_name='zero_embedding_dim',
          embedding_dim=0,
          dimensions=None,
          expected_regex='must be positive',
      ),
      dict(
          testcase_name='negative_dimensions',
          embedding_dim=None,
          dimensions=-8,
          expected_regex='must be positive',
      ),
  )
  def test_invalid_embedding_dim_or_dimensions_raises_value_error(
      self,
      embedding_dim: int | None,
      dimensions: int | None,
      expected_regex: str,
  ):
    with self.assertRaisesRegex(ValueError, expected_regex):
      encoder_lib.LiteLLMEmbeddingEncoder(
          model_name='test_model',
          api_key='test_key',
          embedding_dim=embedding_dim,
          dimensions=dimensions,
      )

  def test_empty_response_is_retried_until_non_empty(self):
    empty_response = EmbeddingResponse(
        data=[], model='test_model', object='list'
    )
    self.mock_embedding.side_effect = [
        empty_response,
        _make_response([0.5, 0.5]),
    ]
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
        max_num_retry=2,
        wait_time=0.0,
    )
    enc.setup()

    outputs = enc.encode([
        types.Text(text='hello', context=types.TextContextParams(id='t1')),
    ])

    self.assertLen(outputs, 1)
    assert isinstance(outputs[0], types.TextEmbedding)
    self.assertSequenceAlmostEqual(
        outputs[0].embedding[0].tolist(), [0.5, 0.5], places=6
    )
    self.assertEqual(self.mock_embedding.call_count, 2)
    self.assertEqual(enc.stats.retried_calls, 1)
    self.assertEqual(enc.stats.failed_calls, 0)

  @parameterized.named_parameters(
      dict(testcase_name='missing_key', bad_item={'index': 0}),
      dict(testcase_name='none_embedding', bad_item={'embedding': None}),
      dict(testcase_name='empty_embedding', bad_item={'embedding': []}),
  )
  def test_malformed_or_empty_embedding_is_retried_and_falls_back(
      self, bad_item: dict[str, object]
  ):

    @dataclasses.dataclass(frozen=True)
    class _FakeResponse:
      data: list[dict[str, object]]

    bad_response = _FakeResponse(data=[bad_item])
    self.mock_embedding.side_effect = [bad_response, bad_response]
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
        max_num_retry=2,
        wait_time=0.0,
        fail_on_error=False,
    )
    enc.setup()

    outputs = enc.encode([
        types.Text(text='hello', context=types.TextContextParams(id='t1')),
    ])

    self.assertLen(outputs, 1)
    assert isinstance(outputs[0], types.TextEmbedding)
    self.assertEqual(outputs[0].embedding.tolist(), [[0.0, 0.0]])
    self.assertEqual(self.mock_embedding.call_count, 2)
    self.assertEqual(enc.stats.retried_calls, 1)
    self.assertEqual(enc.stats.failed_calls, 1)
    self.assertEqual(enc.stats.failed_items, 1)

  def test_bedrock_allows_ambient_aws_sigv4_credentials(self):
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'AWS_ACCESS_KEY_ID': 'AKIAEXAMPLE',
                'AWS_SECRET_ACCESS_KEY': 'secret_example',
                'AWS_REGION': 'us-east-1',
            },
            clear=True,
        )
    )
    self.mock_embedding.return_value = _make_response([0.1, 0.2])
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='bedrock/amazon.nova-2-multimodal-embeddings-v1:0',
        embedding_dim=2,
    )
    enc.setup()

    outputs = enc.encode([
        types.Text(text='hello', context=types.TextContextParams(id='t1')),
    ])

    self.assertLen(outputs, 1)
    self.assertIsNone(self.mock_embedding.call_args.kwargs['api_key'])
    self.assertEqual(
        self.mock_embedding.call_args.kwargs['aws_region_name'], 'us-east-1'
    )

  def test_non_aws_model_ignores_ambient_aws_region_env_vars(self):
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'AWS_REGION_NAME': 'us-east-1',
                'AWS_REGION': 'us-west-2',
            },
            clear=True,
        )
    )
    self.mock_embedding.return_value = _make_response([0.1, 0.2])
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='voyage/voyage-3',
        api_key='voyage_key',
        embedding_dim=2,
    )
    enc.setup()

    enc.encode([
        types.Text(text='hello', context=types.TextContextParams(id='t1')),
    ])

    self.assertNotIn('aws_region_name', self.mock_embedding.call_args.kwargs)

  def test_resolves_purpose_per_example_context_task_name(self):
    class _ClsTask:
      metadata = _DummyTask(
          name='ClsTask', subtype='classification'
      ).metadata

    class _ClusterTask:
      metadata = _DummyTask(
          name='ClusterTask', subtype='clustering'
      ).metadata

    task_map = {'ClsTask': _ClsTask, 'ClusterTask': _ClusterTask}
    self.enter_context(
        mock.patch.object(
            encoder_lib.tasks,
            'get_task_by_name',
            side_effect=lambda name: task_map[name],
        )
    )
    self.mock_embedding.side_effect = [
        _make_response([0.1, 0.2]),
        _make_response([0.3, 0.4]),
    ]
    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
        task_embedding_purposes={
            'classification': 'CLASSIFICATION',
            'clustering': 'CLUSTERING',
        },
        default_embedding_purpose='GENERIC_RETRIEVAL',
    )
    enc.setup()

    sound_cls = dataclasses.replace(
        self.test_sound,
        context=dataclasses.replace(
            self.test_sound.context, id='s1', task_name='ClsTask'
        ),
    )
    sound_cluster = dataclasses.replace(
        self.test_sound,
        context=dataclasses.replace(
            self.test_sound.context, id='s2', task_name='ClusterTask'
        ),
    )
    outputs = enc.encode([sound_cls, sound_cluster])

    self.assertLen(outputs, 2)
    purposes = [
        call.kwargs['embeddingPurpose']
        for call in self.mock_embedding.call_args_list
    ]
    self.assertEqual(purposes, ['CLASSIFICATION', 'CLUSTERING'])

  def test_resolves_purpose_from_multi_string_task_flag(self):
    class _ClsTask:
      metadata = _DummyTask(
          name='ClsTask', subtype='classification'
      ).metadata

    self.enter_context(
        mock.patch.object(
            encoder_lib.tasks,
            'get_task_by_name',
            return_value=_ClsTask,
        )
    )

    @dataclasses.dataclass(frozen=True)
    class _FakeFlag:
      value: list[str]

    class _FakeFlags:

      def is_parsed(self) -> bool:
        return True

      def __contains__(self, key: str) -> bool:
        return key == 'task'

      def __getitem__(self, key: str) -> _FakeFlag:
        if key != 'task':
          raise KeyError(key)
        return _FakeFlag(value=['ClsTask'])

    self.enter_context(
        mock.patch.object(encoder_lib.flags, 'FLAGS', _FakeFlags())
    )
    self.mock_embedding.return_value = _make_response([0.1, 0.2])

    enc = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_key',
        embedding_dim=2,
        task_embedding_purposes={'classification': 'CLASSIFICATION'},
        default_embedding_purpose='GENERIC_RETRIEVAL',
    )
    enc.setup()

    outputs = enc.encode([self.test_sound])

    self.assertLen(outputs, 1)
    self.assertEqual(
        self.mock_embedding.call_args.kwargs['embeddingPurpose'],
        'CLASSIFICATION',
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='litellm_embedding_explicit_doc_purpose',
          encoder_name='litellm_embedding',
          doc_purpose='GENERIC_INDEX',
          expected_sound_purpose='GENERIC_RETRIEVAL',
          expected_text_purpose='GENERIC_INDEX',
      ),
      dict(
          testcase_name='litellm_embedding_or_litellm_embedding_explicit_doc',
          encoder_name='litellm_embedding_or_litellm_embedding',
          doc_purpose='GENERIC_INDEX',
          expected_sound_purpose='GENERIC_RETRIEVAL',
          expected_text_purpose='GENERIC_INDEX',
      ),
      dict(
          testcase_name='transcript_truth_default_doc_fallback',
          encoder_name='litellm_embedding_transcript_truth',
          doc_purpose=None,
          expected_sound_purpose='GENERIC_RETRIEVAL',
          expected_text_purpose='GENERIC_RETRIEVAL',
      ),
      dict(
          testcase_name='transcript_truth_or_litellm_embedding_explicit_doc',
          encoder_name=(
              'litellm_embedding_transcript_truth_or_litellm_embedding'
          ),
          doc_purpose='GENERIC_INDEX',
          expected_sound_purpose='GENERIC_RETRIEVAL',
          expected_text_purpose='GENERIC_INDEX',
      ),
  )
  def test_transcript_truth_registrations_forward_embedding_purposes(
      self,
      encoder_name: str,
      doc_purpose: str | None,
      expected_sound_purpose: str,
      expected_text_purpose: str,
  ):
    flag_overrides = dict(
        prompt_name='empty_prompt',
        document_prompt_name='empty_prompt' if doc_purpose else '',
        litellm_embedding_api_key='test_key',
        litellm_embedding_dim=2,
        litellm_embedding_purpose='GENERIC_RETRIEVAL',
        litellm_document_embedding_purpose=doc_purpose,
    )
    self.enter_context(flagsaver.flagsaver(**flag_overrides))
    self.mock_embedding.side_effect = [
        _make_response([0.1, 0.2]),
        _make_response([0.3, 0.4]),
    ]
    enc = encoder_registry.get_encoder_metadata(encoder_name).load()
    enc.setup()

    sound_with_text = dataclasses.replace(
        self.test_sound,
        context=dataclasses.replace(
            self.test_sound.context, text='spoken query'
        ),
    )
    text_item = types.Text(
        text='Document [1] Title',
        context=types.TextContextParams(id='doc1'),
    )
    enc.encode([sound_with_text])
    enc.encode([text_item])

    self.assertEqual(self.mock_embedding.call_count, 2)
    self.assertEqual(
        self.mock_embedding.call_args_list[0].kwargs['embeddingPurpose'],
        expected_sound_purpose,
    )
    self.assertEqual(
        self.mock_embedding.call_args_list[0].kwargs['dimensions'], 2
    )
    self.assertEqual(
        self.mock_embedding.call_args_list[1].kwargs['embeddingPurpose'],
        expected_text_purpose,
    )
    self.assertEqual(
        self.mock_embedding.call_args_list[1].kwargs['dimensions'], 2
    )
    self.assertEqual(encoder_lib.get_call_stats(enc).total_calls, 2)

  def _response(self) -> EmbeddingResponse:
    return EmbeddingResponse(
        data=[
            Embedding(embedding=[0.1, 0.2, 0.3], index=0, object='embedding'),
        ],
        model='test_model',
        object='list',
    )

  def _encode_with_retries(self) -> types.SoundEmbedding:
    embedding_encoder = encoder_lib.LiteLLMEmbeddingEncoder(
        model_name='test_model',
        api_key='test_api_key',
        embedding_dim=3,
        max_num_retry=3,
        wait_time=0.0,
    )
    embedding_encoder.setup()
    output = embedding_encoder.encode([self.test_sound])[0]
    assert isinstance(output, types.SoundEmbedding)
    return output

  @mock.patch('litellm.embedding')
  def test_successful_request_is_not_repeated(self, mock_embedding):
    mock_embedding.return_value = self._response()
    output = self._encode_with_retries()
    self.assertSequenceAlmostEqual(
        output.embedding[0].tolist(), [0.1, 0.2, 0.3], places=6
    )
    self.assertEqual(mock_embedding.call_count, 1)

  @mock.patch('litellm.embedding')
  def test_failed_request_is_retried_until_it_succeeds(self, mock_embedding):
    mock_embedding.side_effect = [RuntimeError('unavailable'), self._response()]
    output = self._encode_with_retries()
    self.assertSequenceAlmostEqual(
        output.embedding[0].tolist(), [0.1, 0.2, 0.3], places=6
    )
    self.assertEqual(mock_embedding.call_count, 2)

  @mock.patch('litellm.embedding')
  def test_zero_embedding_after_all_attempts_failed(self, mock_embedding):
    mock_embedding.side_effect = RuntimeError('unavailable')
    output = self._encode_with_retries()
    self.assertEqual(output.embedding.tolist(), [[0.0, 0.0, 0.0]])
    self.assertEqual(mock_embedding.call_count, 3)

  @parameterized.named_parameters(
      dict(
          testcase_name='classification_task',
          subtype='classification',
          expected_purpose='CLASSIFICATION',
      ),
      dict(
          testcase_name='clustering_task',
          subtype='clustering',
          expected_purpose='CLUSTERING',
      ),
      dict(
          testcase_name='retrieval_task',
          subtype='retrieval',
          expected_purpose='GENERIC_RETRIEVAL',
      ),
  )
  def test_nova_mme_resolves_task_specific_purpose(
      self, subtype: str, expected_purpose: str
  ):
    self.enter_context(mock.patch.dict(os.environ, {}, clear=True))
    self.enter_context(
        flagsaver.flagsaver(litellm_embedding_api_key='nova_test_key')
    )
    self.mock_embedding.return_value = _make_response([0.1] * 1024)
    enc = encoder_registry.get_encoder_metadata('nova_mme_1024').load()
    assert isinstance(enc, encoder_lib.LiteLLMEmbeddingEncoder)
    enc.set_task(_DummyTask(name='DummyTask', subtype=subtype))
    enc.setup()

    outputs = enc.encode([self.test_sound])

    self.assertLen(outputs, 1)
    call_kwargs = self.mock_embedding.call_args.kwargs
    self.assertEqual(call_kwargs['embeddingPurpose'], expected_purpose)
    self.assertEqual(call_kwargs['dimensions'], 1024)
    self.assertEqual(call_kwargs['aws_region_name'], 'us-east-1')

  @parameterized.named_parameters(
      dict(
          testcase_name='default_region_and_dim',
          env_vars={},
          flag_region='',
          flag_dim=None,
          expected_region='us-east-1',
          expected_dim=3072,
      ),
      dict(
          testcase_name='aws_region_env_fallback',
          env_vars={'AWS_REGION': 'eu-west-1'},
          flag_region='',
          flag_dim=None,
          expected_region='eu-west-1',
          expected_dim=3072,
      ),
      dict(
          testcase_name='aws_region_name_overrides_aws_region',
          env_vars={
              'AWS_REGION': 'eu-west-1',
              'AWS_REGION_NAME': 'us-west-2',
          },
          flag_region='',
          flag_dim=None,
          expected_region='us-west-2',
          expected_dim=3072,
      ),
      dict(
          testcase_name='flag_overrides_env_and_dim',
          env_vars={'AWS_REGION_NAME': 'us-west-2'},
          flag_region='ap-northeast-1',
          flag_dim=256,
          expected_region='ap-northeast-1',
          expected_dim=256,
      ),
  )
  def test_nova_mme_resolves_region_and_dim_precedence(
      self,
      env_vars: dict[str, str],
      flag_region: str,
      flag_dim: int | None,
      expected_region: str,
      expected_dim: int,
  ):
    self.enter_context(mock.patch.dict(os.environ, env_vars, clear=True))
    self.enter_context(
        flagsaver.flagsaver(
            litellm_embedding_api_key='nova_test_key',
            litellm_aws_region_name=flag_region,
            litellm_embedding_dim=flag_dim,
        )
    )
    self.mock_embedding.return_value = _make_response([0.1] * expected_dim)
    enc = encoder_registry.get_encoder_metadata('nova_mme').load()
    enc.setup()

    outputs = enc.encode([self.test_sound])

    self.assertLen(outputs, 1)
    call_kwargs = self.mock_embedding.call_args.kwargs
    self.assertEqual(call_kwargs['aws_region_name'], expected_region)
    self.assertEqual(call_kwargs['dimensions'], expected_dim)

  def test_nova_mme_pair_uses_retrieval_for_sound_and_index_for_text(self):
    self.enter_context(
        flagsaver.flagsaver(litellm_embedding_api_key='nova_test_key')
    )
    self.mock_embedding.side_effect = [
        _make_response([0.2] * 1024),
        _make_response([0.3] * 1024),
    ]
    pair_enc = encoder_registry.get_encoder_metadata(
        'nova_mme_1024_or_nova_mme_1024'
    ).load()
    pair_enc.setup()

    sound_out = pair_enc.encode([self.test_sound])
    text_out = pair_enc.encode([
        types.Text(
            text=' Title [1] With Citation ',
            context=types.TextContextParams(id='doc1'),
        )
    ])

    self.assertLen(sound_out, 1)
    self.assertLen(text_out, 1)
    sound_kwargs = self.mock_embedding.call_args_list[0].kwargs
    text_kwargs = self.mock_embedding.call_args_list[1].kwargs
    self.assertEqual(sound_kwargs['embeddingPurpose'], 'GENERIC_RETRIEVAL')
    self.assertStartsWith(sound_kwargs['input'][0], 'data:audio/wav;base64,')
    self.assertEqual(text_kwargs['embeddingPurpose'], 'GENERIC_INDEX')
    self.assertEqual(text_kwargs['input'], [' title  with citation '])
    self.assertEqual(encoder_lib.get_call_stats(pair_enc).total_calls, 2)

if __name__ == '__main__':
  absltest.main()
