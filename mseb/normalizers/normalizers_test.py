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

"""Unit tests for versioned MSEB text normalizers."""

from collections.abc import Sequence
import importlib
import sys
import typing
import unicodedata

from absl.testing import absltest
from absl.testing import parameterized
from mseb import normalizers
from mseb.normalizers import african


class NormalizersTest(parameterized.TestCase):

  def test_lazy_import_deferred_until_get(self) -> None:
    target_names = (
        'mseb.normalizers',
        'mseb.normalizers.african',
        'mseb.normalizers.whisper',
    )
    saved_modules = {
        name: sys.modules.pop(name)
        for name in target_names
        if name in sys.modules
    }

    def _restore_modules() -> None:
      for name in target_names:
        sys.modules.pop(name, None)
      sys.modules.update(saved_modules)
      if 'mseb' in sys.modules and 'mseb.normalizers' in saved_modules:
        setattr(
            sys.modules['mseb'],
            'normalizers',
            saved_modules['mseb.normalizers'],
        )

    self.addCleanup(_restore_modules)

    reloaded = importlib.import_module('mseb.normalizers')
    self.assertNotIn('mseb.normalizers.african', sys.modules)
    self.assertNotIn('mseb.normalizers.whisper', sys.modules)
    self.assertEqual(
        reloaded.entries(),
        ['African.V1', 'African.V1.ToneStripped', 'Whisper.V1'],
    )
    self.assertNotIn('mseb.normalizers.african', sys.modules)
    self.assertNotIn('mseb.normalizers.whisper', sys.modules)

    whisper_cls = reloaded.get('Whisper.V1')
    self.assertIn('mseb.normalizers.whisper', sys.modules)
    self.assertNotIn('mseb.normalizers.african', sys.modules)
    self.assertEqual(whisper_cls.__name__, 'WhisperNormalizer')

    african_cls = reloaded.get('African.V1')
    self.assertIn('mseb.normalizers.african', sys.modules)
    self.assertEqual(african_cls.__name__, 'AfricanNormalizer')
    self.assertIs(reloaded.get('African.V1.ToneStripped'), african_cls)

  def test_static_types_and_structural_conformance(self) -> None:
    cls = normalizers.get('Whisper.V1')
    typing.assert_type(cls, type[normalizers.Normalizer])
    typing.assert_type(
        normalizers.get(name='Whisper.V1'), type[normalizers.Normalizer]
    )
    typing.assert_type(normalizers.entries(), list[str])
    self.assertIn('entries', dir(normalizers))
    self.assertNotIn('entries', normalizers.__dict__)

    obj = normalizers.build('Whisper.V1', 'en-us')
    typing.assert_type(obj, normalizers.Normalizer)
    typing.assert_type(
        normalizers.build(name='Whisper.V1', locale='en-us'),
        normalizers.Normalizer,
    )

    self.assertEqual(cls.__bases__, (object,))
    self.assertNotIn(normalizers.Normalizer, cls.__mro__)
    self.assertIsInstance(obj, cls)
    self.assertIsInstance(obj, normalizers.Normalizer)
    self.assertEqual(obj.locale, 'en-us')
    self.assertEqual(normalizers.build('Whisper.V1').locale, 'en')

    african_cls = normalizers.get('African.V1')
    typing.assert_type(african_cls, type[normalizers.Normalizer])
    african_obj = normalizers.build('African.V1', 'yo_ng')
    stripped_obj = normalizers.build('African.V1.ToneStripped', 'yo_ng')
    typing.assert_type(african_obj, normalizers.Normalizer)
    typing.assert_type(stripped_obj, normalizers.Normalizer)

    self.assertEqual(african_cls.__bases__, (object,))
    self.assertNotIn(normalizers.Normalizer, african_cls.__mro__)
    self.assertIsInstance(african_obj, african_cls)
    self.assertIsInstance(african_obj, normalizers.Normalizer)
    self.assertIsInstance(stripped_obj, african_cls)
    self.assertIsInstance(stripped_obj, normalizers.Normalizer)
    self.assertEqual(african_obj.locale, 'yo_ng')
    self.assertEqual(stripped_obj.locale, 'yo_ng')
    self.assertEqual(normalizers.build('African.V1').locale, '')
    overridden = normalizers.build(
        'African.V1.ToneStripped', 'yo_ng', strip_tones=False
    )
    self.assertEqual(overridden('Ẹ̀kọ́!'), 'ẹ̀kọ́')

  @parameterized.named_parameters(
      ('en', 'en', 'hello world 21'),
      ('en_us', 'en_us', 'hello world 21'),
      ('en_dash_us', 'en-US', 'hello world 21'),
      ('en_gb', 'en-gb', 'hello world 21'),
      ('de_de', 'de_de', 'hello world twenty one '),
      ('fr_fr', 'fr-FR', 'hello world twenty one '),
      ('es_es', 'es_es', 'hello world twenty one '),
      ('cmn_hans_cn', 'cmn_hans_cn', 'hello world twenty one '),
      ('empty', '', 'hello world twenty one '),
  )
  def test_whisper_v1_locale_dispatch(self, locale: str, expected: str) -> None:
    norm = normalizers.build('Whisper.V1', locale)
    self.assertEqual(norm.locale, locale)
    self.assertEqual(norm('Hello, World! Twenty-one.'), expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='yoruba_tones_and_subdots',
          locale='yo_ng',
          text='Ẹ̀kọ́ ṣùgbọ́n kọ̀m̀pútà, pẹ̀lú fọ́màtì!',
          expected_preserved='ẹ̀kọ́ ṣùgbọ́n kọ̀m̀pútà pẹ̀lú fọ́màtì',
          expected_stripped='ẹkọ ṣugbọn kọmputa pẹlu fọmati',
          expected_words_preserved=[
              'ẹ̀kọ́',
              'ṣùgbọ́n',
              'kọ̀m̀pútà',
              'pẹ̀lú',
              'fọ́màtì',
          ],
          expected_words_stripped=[
              'ẹkọ',
              'ṣugbọn',
              'kọmputa',
              'pẹlu',
              'fọmati',
          ],
      ),
      dict(
          testcase_name='igbo_subdots_apostrophes_and_syllabic_nasal_macron',
          locale='ig_ng',
          text="N'oge afọ ndị 1920, kachasị ịchọ nnọrọ n\u0304kè.",
          expected_preserved="n'oge afọ ndị 1920 kachasị ịchọ nnọrọ n\u0304kè",
          expected_stripped="n'oge afọ ndị 1920 kachasị ịchọ nnọrọ nke",
          expected_words_preserved=[
              "n'oge",
              'afọ',
              'ndị',
              '1920',
              'kachasị',
              'ịchọ',
              'nnọrọ',
              'n\u0304kè',
          ],
          expected_words_stripped=[
              "n'oge",
              'afọ',
              'ndị',
              '1920',
              'kachasị',
              'ịchọ',
              'nnọrọ',
              'nke',
          ],
      ),
      dict(
          testcase_name='swahili_and_oromo_apostrophe_variants_and_quotes',
          locale='sw_ke',
          text="Ng\u2019ombe ka\u02bce 'quoted' a''b!",
          expected_preserved="ng'ombe ka'e quoted a b",
          expected_stripped="ng'ombe ka'e quoted a b",
          expected_words_preserved=["ng'ombe", "ka'e", 'quoted', 'a', 'b'],
          expected_words_stripped=["ng'ombe", "ka'e", 'quoted', 'a', 'b'],
      ),
      dict(
          testcase_name='amharic_ethiopic_wordspace_and_punctuation',
          locale='am_et',
          text='ሰላም\u1361ለዓለም። ጥሩ፣ ቀን፧',
          expected_preserved='ሰላም ለዓለም ጥሩ ቀን',
          expected_stripped='ሰላም ለዓለም ጥሩ ቀን',
          expected_words_preserved=['ሰላም', 'ለዓለም', 'ጥሩ', 'ቀን'],
          expected_words_stripped=['ሰላም', 'ለዓለም', 'ጥሩ', 'ቀን'],
      ),
      dict(
          testcase_name='transcript_tags_stripped_and_parens_content_kept',
          locale='lg_ug',
          text="[cs] Omwana<skip>asoma (ekitabo) n'olwekyo [pause]!",
          expected_preserved="omwana asoma ekitabo n'olwekyo",
          expected_stripped="omwana asoma ekitabo n'olwekyo",
          expected_words_preserved=['omwana', 'asoma', 'ekitabo', "n'olwekyo"],
          expected_words_stripped=['omwana', 'asoma', 'ekitabo', "n'olwekyo"],
      ),
      dict(
          testcase_name='northern_sotho_consonant_caron_preserved',
          locale='nso_za',
          text='Re šoma gabotse.',
          expected_preserved='re šoma gabotse',
          expected_stripped='re šoma gabotse',
          expected_words_preserved=['re', 'šoma', 'gabotse'],
          expected_words_stripped=['re', 'šoma', 'gabotse'],
      ),
      dict(
          testcase_name='ewe_nasal_tilde_preserved_and_high_tone_stripped',
          locale='ee_gh',
          text='ɛ\u0303\u0301ɖe ãkɔ́',
          expected_preserved='ɛ\u0303\u0301ɖe ãkɔ́',
          expected_stripped='ɛ\u0303ɖe ãkɔ',
          expected_words_preserved=['ɛ\u0303\u0301ɖe', 'ãkɔ́'],
          expected_words_stripped=['ɛ\u0303ɖe', 'ãkɔ'],
      ),
      dict(
          testcase_name='orphan_combining_marks_and_zero_width_dropped',
          locale='kpo_tg',
          text='\u0300\ufeffɔwlɔ\u200bmɔ \u0301',
          expected_preserved='ɔwlɔmɔ',
          expected_stripped='ɔwlɔmɔ',
          expected_words_preserved=['ɔwlɔmɔ'],
          expected_words_stripped=['ɔwlɔmɔ'],
      ),
      dict(
          testcase_name='non_canonical_combining_order_normalized_to_nfc',
          locale='yo_ng',
          text='o\u0301\u0323',
          expected_preserved='ọ\u0301',
          expected_stripped='ọ',
          expected_words_preserved=['ọ\u0301'],
          expected_words_stripped=['ọ'],
      ),
      dict(
          testcase_name='empty_and_tags_only_input',
          locale='yo_ng',
          text='  [cs] <skip> ...  ',
          expected_preserved='',
          expected_stripped='',
          expected_words_preserved=[],
          expected_words_stripped=[],
      ),
  )
  def test_african_v1_preserved_and_tone_stripped(
      self,
      locale: str,
      text: str,
      expected_preserved: str,
      expected_stripped: str,
      expected_words_preserved: Sequence[str],
      expected_words_stripped: Sequence[str],
  ) -> None:
    preserved_norm = normalizers.build('African.V1', locale)
    stripped_norm = normalizers.build('African.V1.ToneStripped', locale)

    out_preserved = preserved_norm(text)
    out_stripped = stripped_norm(text)

    self.assertEqual(out_preserved, expected_preserved)
    self.assertEqual(out_stripped, expected_stripped)
    self.assertSequenceEqual(out_preserved.split(), expected_words_preserved)
    self.assertSequenceEqual(out_stripped.split(), expected_words_stripped)
    self.assertEqual(len(out_preserved.split()), len(out_stripped.split()))
    # Idempotency and Unicode NFC invariants.
    self.assertTrue(unicodedata.is_normalized('NFC', out_preserved))
    self.assertTrue(unicodedata.is_normalized('NFC', out_stripped))
    self.assertEqual(preserved_norm(out_preserved), out_preserved)
    self.assertEqual(stripped_norm(out_stripped), out_stripped)

  def test_tri_mode_yoruba_whisper_vs_african_delta(self) -> None:
    sample = 'Ẹ̀kọ́ ṣùgbọ́n'
    whisper_norm = normalizers.build('Whisper.V1', 'yo_ng')
    african_norm = normalizers.build('African.V1', 'yo_ng')
    tone_stripped_norm = normalizers.build('African.V1.ToneStripped', 'yo_ng')

    # Whisper.V1 splits mid-word combining marks on subdot vowels into spaces.
    self.assertLen(whisper_norm(sample).split(), 4)
    # African.V1 preserves words, tones, and subdots.
    self.assertEqual(african_norm(sample), 'ẹ̀kọ́ ṣùgbọ́n')
    self.assertLen(african_norm(sample).split(), 2)
    # African.V1.ToneStripped removes tones while keeping subdots.
    self.assertEqual(tone_stripped_norm(sample), 'ẹkọ ṣugbọn')
    self.assertLen(tone_stripped_norm(sample).split(), 2)

  def test_inline_locale_kwarg(self) -> None:
    norm = normalizers.build("Whisper.V1(locale='fr-fr')")
    self.assertEqual(norm.locale, 'fr-fr')
    self.assertEqual(
        norm('Hello, World! Twenty-one.'), 'hello world twenty one '
    )
    african_norm = normalizers.build("African.V1(locale='yo_ng')")
    self.assertEqual(african_norm.locale, 'yo_ng')
    self.assertEqual(african_norm('Ẹ̀kọ́!'), 'ẹ̀kọ́')
    stripped = normalizers.build("African.V1.ToneStripped(locale='yo_ng')")
    self.assertEqual(stripped.locale, 'yo_ng')
    self.assertEqual(stripped('Ẹ̀kọ́!'), 'ẹkọ')

  def test_african_normalizer_strip_tones_property(self) -> None:
    preserved = normalizers.build('African.V1', 'yo_ng')
    stripped = normalizers.build('African.V1.ToneStripped', 'yo_ng')
    overridden = normalizers.build(
        'African.V1.ToneStripped', 'yo_ng', strip_tones=False
    )
    direct = african.AfricanNormalizer('yo_ng', strip_tones=True)

    self.assertIsInstance(preserved, african.AfricanNormalizer)
    self.assertIsInstance(stripped, african.AfricanNormalizer)
    self.assertIsInstance(overridden, african.AfricanNormalizer)
    self.assertFalse(preserved.strip_tones)
    self.assertTrue(stripped.strip_tones)
    self.assertFalse(overridden.strip_tones)
    self.assertTrue(direct.strip_tones)
    self.assertEqual(direct('Ẹ̀kọ́!'), 'ẹkọ')


if __name__ == '__main__':
  absltest.main()
