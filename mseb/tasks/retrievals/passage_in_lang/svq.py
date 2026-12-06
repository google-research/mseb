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

"""SVQ passage in-lang retrieval tasks."""

import functools
import os
from typing import Any, Iterable

from mseb import task as task_lib
from mseb import types
from mseb.datasets import simple_voice_questions as svq
from mseb.evaluators import retrieval_evaluator
from mseb.tasks import retrieval
from mseb.tasks.retrievals import utils


def _get_environment(sub_task: str) -> str:
  """Returns the environment for the given sub_task.

  Examples:
    'passage_retrieval_in_lang:clean' -> 'clean'
    'passage_retrieval_in_lang' -> '*'

  Args:
    sub_task: The sub_task name.

  Returns:
    The environment for the given sub_task.
  """
  sub_task_parts = sub_task.split(':')
  if len(sub_task_parts) == 1:
    return '*'
  elif len(sub_task_parts) == 2:
    return sub_task_parts[1]
  else:
    raise ValueError(f'Invalid sub_task: {sub_task}')


class SVQPassageInLangRetrieval(retrieval.RetrievalTask):
  """SVQ passage in-lang retrieval."""

  locale: str | None = None
  size: str | None = None

  @functools.cached_property
  def svq_dataset(self) -> svq.SimpleVoiceQuestionsDataset:
    return svq.SimpleVoiceQuestionsDataset()

  @property
  def index_dir(self) -> str:
    name = 'svq_passage_retrieval_in_lang'
    if self.size is not None:
      name += f'_{self.size}'
    return os.path.join(super().index_dir, name)

  @property
  def sub_tasks(self) -> list[str]:
    return [
        'passage_retrieval_in_lang',
        'passage_retrieval_in_lang:clean',
        'passage_retrieval_in_lang:media_noise',
        'passage_retrieval_in_lang:traffic_noise',
        'passage_retrieval_in_lang:background_speech',
    ]

  def _task_data(self, task_data_key: str, dtype: dict[str, Any] | None = None):
    df = self.svq_dataset.get_task_data(task_data_key, dtype=dtype)
    df = df[(df['retrievals/passage_in_lang'])]
    if self.size is not None:
      mask = df['passage_id_in_lang'].map(
          getattr(svq, f'is_member_of_{self.size}')
      )
      df = df[mask]
    return df

  def get_documents_source(self) -> svq.SimpleVoiceQuestionsDataset:
    return self.svq_dataset

  @classmethod
  def documents_generator(cls, svq_dataset: Any) -> Iterable[types.Text]:
    """Yields Text documents from the given SVQ dataset index."""
    df = svq_dataset.get_task_data(
        'passage_retrieval_in_lang_index',
        dtype={'id': str, 'title': str, 'context': str},
    )
    if cls.size is not None:
      mask = df['id'].map(getattr(svq, f'is_member_of_{cls.size}'))
      df = df[mask]
    for example in df.to_dict('records'):
      yield types.Text(
          text=example['context'],
          context=types.TextContextParams(
              id=example['id'],
              title=example['title'],
          ),
      )

  def multimodal_inputs(self) -> Iterable[types.Sound]:
    truncation = None
    backfill = None
    df = self._task_data(
        f'utts_{self.locale}_*',
        dtype={
            'locale': str,
            'utt_id': str,
            task_lib.TRANSCRIPT_KEY.value: str,
        },
    )
    for example in df.to_dict('records'):
      sound = self.svq_dataset.get_sound({'utt_id': example['utt_id']})
      sound.context.text = example[task_lib.TRANSCRIPT_KEY.value]
      if retrieval.RETRIEVED_ITEMS_KEY.value:
        if backfill is None:
          backfill_df = self._task_data(
              f'utts_{self.locale}_*', dtype={'utt_id': str}
          )
          backfill = utils.BackFillRetrievedItemTexts(
              self.documents(),
              utils.BackFillRetrievedItemTexts.get_empty_text_by_id([
                  x.get(retrieval.RETRIEVED_ITEMS_KEY.value)
                  for x in backfill_df.to_dict('records')
              ]),
          )
        context_text = backfill.backfill(
            example.get(retrieval.RETRIEVED_ITEMS_KEY.value)
        )
        if utils.MAX_CONTEXT_TOKENS.value and utils.TOKENIZER_NAME.value:
          if truncation is None:
            truncation = utils.ListPredictionTruncation(
                max_tokens=utils.MAX_CONTEXT_TOKENS.value,
                tokenizer_name=utils.TOKENIZER_NAME.value,
            )
          context_text = truncation.maybe_truncate(context_text)
        sound = types.SoundWithTitleAndContext(
            waveform=sound.waveform,
            context=sound.context,
            context_text=context_text,
        )
      yield sound

  def examples(
      self, sub_task: str
  ) -> Iterable[retrieval_evaluator.RetrievalReferenceId]:
    df = self._task_data(
        f'utts_{self.locale}_{_get_environment(sub_task)}',
        dtype={'locale': str, 'utt_id': str, 'passage_id_in_lang': str},
    )
    for example in df.to_dict('records'):
      yield retrieval_evaluator.RetrievalReferenceId(
          sound_id=example['utt_id'], reference_id=example['passage_id_in_lang']
      )


# Locale -> (ClassName suffix, eval_lang)
_SVQ_LOCALES = {
    'ar_eg': ('ArEg', 'ar-EG'),
    'ar_x_gulf': ('ArXGulf', 'ar-x-gulf'),
    'ar_x_levant': ('ArXLevant', 'ar-x-levant'),
    'ar_x_maghrebi': ('ArXMaghrebi', 'ar-x-maghrebi'),
    'bn_bd': ('BnBd', 'bn-BD'),
    'bn_in': ('BnIn', 'bn-IN'),
    'en_au': ('EnAu', 'en-AU'),
    'en_gb': ('EnGb', 'en-GB'),
    'en_in': ('EnIn', 'en-IN'),
    'en_ph': ('EnPh', 'en-PH'),
    'en_us': ('EnUs', 'en-US'),
    'fi_fi': ('FiFi', 'fi-FI'),
    'id_id': ('IdId', 'id-ID'),
    'ko_kr': ('KoKr', 'ko-KR'),
    'ru_ru': ('RuRu', 'ru-RU'),
    'sw': ('Sw', 'sw'),
    'te_in': ('TeIn', 'te-IN'),
}


def _make_task_class(
    base_cls, locale, suffix, eval_lang, description, size=None
):
  """Dynamically create a locale-specific task class."""
  class_name = f'SVQ{suffix}{base_cls.__name__[len("SVQ"):]}'
  if size is not None:
    class_name += size.capitalize()
  cls = type(
      class_name,
      (base_cls,),
      {
          'locale': locale,
          'size': size,
          'metadata': types.TaskMetadata(
              name=class_name,
              description=description,
              reference='https://huggingface.co/datasets/google/mseb_svq',
              documentation_file=(
                  'https://github.com/google-research/mseb/blob/main/docs/svq_retrieval.md'
              ),
              dataset_documentation_file=(
                  'https://github.com/google-research/mseb/blob/main/docs/dataset_svq.md'
              ),
              type='PassageInLangRetrieval',
              category='speech',
              main_score='MRR',
              revision='1.0.0',
              dataset=types.Dataset(
                  name='SVQ',
                  path='https://huggingface.co/datasets/google/mseb_svq',
                  revision=svq.VERSION,
              ),
              scores=[retrieval_evaluator.mrr(), retrieval_evaluator.em()],
              eval_splits=['test'],
              eval_langs=[eval_lang],
              domains=['speech'],
              task_subtypes=['retrieval'],
          ),
      },
  )
  return cls


# Generate all locale-specific classes and register them in the module.
# Default size.
for _locale, (_suffix, _eval_lang) in _SVQ_LOCALES.items():
  _cls = _make_task_class(  # pylint: disable=invalid-name
      base_cls=SVQPassageInLangRetrieval,
      locale=_locale,
      suffix=_suffix,
      eval_lang=_eval_lang,
      description='Passage in-lang retrieval task.',
  )
  globals()[_cls.__name__] = _cls

# Compact size.
for _locale, (_suffix, _eval_lang) in _SVQ_LOCALES.items():
  _cls = _make_task_class(  # pylint: disable=invalid-name
      base_cls=SVQPassageInLangRetrieval,
      locale=_locale,
      size='compact',
      suffix=_suffix,
      eval_lang=_eval_lang,
      description='Passage in-lang retrieval task.',
  )
  globals()[_cls.__name__] = _cls

# Debug size.
for _locale, (_suffix, _eval_lang) in {
    'en_us': ('EnUs', 'en-US'),
    'fi_fi': ('FiFi', 'fi-FI'),
}.items():
  _cls = _make_task_class(  # pylint: disable=invalid-name
      base_cls=SVQPassageInLangRetrieval,
      locale=_locale,
      size='debug',
      suffix=_suffix,
      eval_lang=_eval_lang,
      description='Passage in-lang retrieval task.',
  )
  globals()[_cls.__name__] = _cls
