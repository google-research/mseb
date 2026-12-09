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

"""Shared test helpers for FLEURS Parquet and ArrayRecord fixtures."""

import io
import os
from typing import Any

import numpy as np
import pyarrow as pa
from pyarrow import parquet as pq
import soundfile


def wav_bytes(waveform: np.ndarray, sample_rate: int = 16000) -> bytes:
  """Encodes a float32 waveform to lossless 32-bit float WAV bytes."""
  buf = io.BytesIO()
  soundfile.write(buf, waveform, sample_rate, format='WAV', subtype='FLOAT')
  return buf.getvalue()


def make_parquet_row(
    uid: int,
    path: str | None,
    text: str,
    waveform: np.ndarray | None,
    *,
    sample_rate: int = 16000,
    gender: int | None = 1,
    lang_id: int = 19,
    language: str | None = 'English',
    audio_path: str | None = None,
    raw_audio_bytes: bytes | None = None,
    omit_audio_bytes: bool = False,
) -> dict[str, Any]:
  """Builds a synthetic FLEURS Parquet row dictionary."""
  if omit_audio_bytes:
    audio_bytes: bytes | None = None
    num_samples = 16000
  elif raw_audio_bytes is not None:
    audio_bytes = raw_audio_bytes
    num_samples = 16000
  elif waveform is not None:
    audio_bytes = wav_bytes(waveform, sample_rate=sample_rate)
    num_samples = waveform.shape[0]
  else:
    audio_bytes = b''
    num_samples = 16000
  return {
      'id': uid,
      'path': path,
      'num_samples': num_samples,
      'gender': gender,
      'lang_id': lang_id,
      'language': language,
      'transcription': text,
      'audio': {
          'bytes': audio_bytes,
          'path': path if audio_path is None else audio_path,
      },
  }


def write_parquet_shard(
    shard_path: str,
    rows: list[dict[str, Any]],
    row_group_size: int | None = None,
) -> None:
  """Writes synthetic FLEURS rows to a Parquet file."""
  os.makedirs(os.path.dirname(shard_path), exist_ok=True)
  schema = pa.schema([
      ('id', pa.int64()),
      ('path', pa.string()),
      ('num_samples', pa.int64()),
      ('gender', pa.int64()),
      ('lang_id', pa.int64()),
      ('language', pa.string()),
      ('transcription', pa.string()),
      (
          'audio',
          pa.struct([('bytes', pa.binary()), ('path', pa.string())]),
      ),
  ])
  table = pa.Table.from_pylist(rows, schema=schema)
  pq.write_table(table, shard_path, row_group_size=row_group_size)
