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

"""African orthography text normalizers satisfying the Normalizer protocol.

Provides two complementary normalization modes alongside `Whisper.V1`:

- `African.V1` (`strip_tones=False`): NFC-normalized, orthography- and
  tone-preserving normalization that retains Unicode combining marks (`M*`)
  attached to base characters and word-internal apostrophes, converts Ethiopic
  wordspace (`U+1361`) to a space, and strips bracketed/angle transcript
  annotation tags (`[...]`, `<...>`).
- `African.V1.ToneStripped` (`strip_tones=True`): Applies the same
  orthography-preserving rules while stripping pitch-tone combining marks
  attached to vowels and syllabic nasals, preserving vocalic/consonantal
  subdots (`ẹ`, `ọ`, `ị`, `ụ`, `ṣ`), nasalization tildes (`ɛ̃`, `ã`), and
  consonant diacritics (e.g. Northern Sotho `š`) to isolate tonal delta-WER.
"""

import re
import unicodedata

# Matches bracketed and angle-bracketed transcript annotation tags
# (e.g. `[cs]`, `[pause]`, `<skip>`, `<em>`).
_TRANSCRIPT_TAG_RE = re.compile(r'\[[^\[\]]*\]|<[^<>]*>')

# Zero-width, soft-hyphen, and bidirectional control characters.
_ZERO_WIDTH_RE = re.compile(
    r'[\u00AD\u200B-\u200F\u202A-\u202E\u2060\u2066-\u2069\uFEFF]'
)

# Typographic, modifier-letter, and accent apostrophe variants canonicalized to
# ASCII `'`.
_APOSTROPHE_VARIANTS_RE = re.compile(
    r'[\u2018\u2019\u02BC\u201B\u2032\u2035\u00B4`]'
)

_WHITESPACE_RE = re.compile(r'\s+')

# Ethiopic wordspace (U+1361, `፡`).
_ETHIOPIC_WORDSPACE = '\u1361'

# Combining marks representing pitch tone in African Latin orthographies.
# Subdots (U+0323, U+0329), nasalization tilde (U+0303), diaeresis (U+0308),
# and cedilla (U+0327) are intentionally excluded so segmental distinctions
# remain intact.
_TONE_COMBINING_MARKS = frozenset({
    '\u0300',  # COMBINING GRAVE ACCENT (low tone)
    '\u0301',  # COMBINING ACUTE ACCENT (high tone)
    '\u0302',  # COMBINING CIRCUMFLEX ACCENT (falling tone)
    '\u0304',  # COMBINING MACRON (mid tone)
    '\u030B',  # COMBINING DOUBLE ACUTE ACCENT (extra-high tone)
    '\u030C',  # COMBINING CARON (rising tone)
    '\u030D',  # COMBINING VERTICAL LINE ABOVE (mid tone)
    '\u030F',  # COMBINING DOUBLE GRAVE ACCENT (extra-low tone)
})

# Lowercase base letters that bear pitch tone in African Latin orthographies
# (vowels and syllabic nasals). Restricting tone stripping to these bases
# prevents stripping consonant diacritics such as Northern Sotho `š` (s+U+030C).
_TONE_BEARING_BASES = frozenset(
    'aeiouy\u025b\u0254\u0269\u028a\u0259\u0268\u0289mn\u014b'
)


def _strip_tone_marks(text: str) -> str:
  """Strips pitch-tone combining marks on vowels and syllabic nasals.

  Vocalic and consonantal subdots (`ẹ`, `ọ`, `ị`, `ụ`, `ṣ`, `e̩`, `o̩`, `s̩`),
  nasalization tildes (`ɛ̃`, `ã`), diaereses (`ë`, `ï`), and consonant
  diacritics (`š`) are preserved. Output is returned in Unicode NFC.

  Args:
    text: Input text string.

  Returns:
    NFC-normalized string with tone combining marks removed from tone-bearing
    bases.
  """
  nfd = unicodedata.normalize('NFD', text)
  kept: list[str] = []
  base_char = ''
  for char in nfd:
    if unicodedata.category(char)[0] == 'M':
      if char in _TONE_COMBINING_MARKS and base_char in _TONE_BEARING_BASES:
        continue
      kept.append(char)
    else:
      base_char = char.lower()
      kept.append(char)
  return unicodedata.normalize('NFC', ''.join(kept))


def normalize_african_text(text: str, *, strip_tones: bool = False) -> str:
  """Normalizes text while preserving African orthographic conventions.

  Applies:
    1. Stripping of bracketed/angle transcript tags (`[...]`, `<...>`).
    2. Removal of zero-width and Unicode control characters (`Cc`/`Cf`).
    3. Canonicalization of apostrophe variants to `'` and Ethiopic wordspace
       (`U+1361`) to space.
    4. Unicode NFC normalization and lowercasing.
    5. Optional pitch-tone stripping (`strip_tones=True`) preserving subdots
       and consonant diacritics.
    6. Punctuation (`P*`) and symbol (`S*`) replacement with spaces, keeping
       word-internal apostrophes and attached combining marks (`M*`) while
       dropping unattached orphan combining marks.
    7. Whitespace collapsing, trimming, and final NFC normalization.

  Args:
    text: Raw reference or hypothesis transcript.
    strip_tones: If True, strips combining pitch-tone marks on vowels and
      syllabic nasals while preserving subdots and other orthographic marks.

  Returns:
    Normalized NFC string.
  """
  text = _TRANSCRIPT_TAG_RE.sub(' ', text)
  text = text.replace('\r', ' ').replace('\n', ' ').replace('\t', ' ')
  text = _ZERO_WIDTH_RE.sub('', text)
  text = ''.join(
      char for char in text if not unicodedata.category(char).startswith('C')
  )
  text = _APOSTROPHE_VARIANTS_RE.sub("'", text)
  text = text.replace(_ETHIOPIC_WORDSPACE, ' ')
  text = unicodedata.normalize('NFC', text).lower()
  text = unicodedata.normalize('NFC', text)
  if strip_tones:
    text = _strip_tone_marks(text)

  chars = list(text)
  num_chars = len(chars)
  cleaned: list[str] = []
  has_base = False
  for idx, char in enumerate(chars):
    cat_major = unicodedata.category(char)[0]
    if char == "'":
      next_cat = (
          unicodedata.category(chars[idx + 1])[0] if idx + 1 < num_chars else ''
      )
      if has_base and next_cat in ('L', 'N'):
        cleaned.append("'")
      else:
        cleaned.append(' ')
      has_base = False
    elif cat_major == 'M':
      if has_base:
        cleaned.append(char)
    elif cat_major in ('P', 'S'):
      cleaned.append(' ')
      has_base = False
    elif cat_major in ('L', 'N'):
      cleaned.append(char)
      has_base = True
    else:
      cleaned.append(char)
      has_base = False

  collapsed = _WHITESPACE_RE.sub(' ', ''.join(cleaned)).strip()
  return unicodedata.normalize('NFC', collapsed)


class AfricanNormalizer:
  """African orthography text normalizer (`African.V1` / `ToneStripped`)."""

  def __init__(self, locale: str = '', *, strip_tones: bool = False):
    """Initializes the African orthography normalizer.

    Args:
      locale: BCP-47 or underscore-delimited locale tag (e.g. `'yo_ng'`).
      strip_tones: If True, strips pitch-tone combining marks while preserving
        vocalic/consonantal subdots and consonant diacritics.
    """
    self._locale = locale
    self._strip_tones = strip_tones

  @property
  def locale(self) -> str:
    """The locale tag configured for this normalizer."""
    return self._locale

  @property
  def strip_tones(self) -> bool:
    """Whether pitch-tone combining marks are stripped during normalization."""
    return self._strip_tones

  def __call__(self, text: str) -> str:
    return normalize_african_text(text, strip_tones=self._strip_tones)
