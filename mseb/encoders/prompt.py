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

"""Prompts for prompt-based encoders."""

import abc
import json
import logging
import re
from typing import Any, Iterable, Mapping, Optional, Sequence

from mseb import types
from mseb.evaluators import classification_evaluator
from mseb.evaluators import reasoning_evaluator


class Prompt(abc.ABC):
  """Base class for defining prompts for prompt-based encoders."""

  @abc.abstractmethod
  def GetPromptTemplate(self) -> Optional[str]:
    """Returns the prompt template."""

  @abc.abstractmethod
  def ProcessResponse(self, response: Any) -> Any:
    """Processes the response."""


class DefaultPrompt(Prompt):
  """A prompt that leaves the response unchanged."""

  def __init__(self, prompt_template: Optional[str] = None):
    self.prompt_template = prompt_template

  def GetPromptTemplate(self) -> Optional[str]:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> Any:
    return response


_MARKDOWN_CODE_FENCE_RE = re.compile(
    r'^[ \t]*```(?:json)?[ \t]*\r?$',
    re.IGNORECASE | re.MULTILINE,
)


def _StripMarkdownCodeFences(response: str) -> str:
  """Strips markdown code fence lines around JSON responses when present."""
  return _MARKDOWN_CODE_FENCE_RE.sub('', response).strip()


def ProcessJsonResponse(
    response: str,
    keys: Sequence[str],
    key_to_value_map: Optional[Mapping[str, str]],
    invalid_response_value: str,
) -> Any:
  """Processes the json response."""
  try:
    result = json.loads(_StripMarkdownCodeFences(response))
    if not isinstance(result, Mapping):
      return invalid_response_value
    for key in keys:
      if key in result:
        return result[key]
    if key_to_value_map is not None:
      for key, value in key_to_value_map.items():
        if key in result:
          return value
  except json.JSONDecodeError:
    logging.warning('Failed to parse json: %s', response)
  return invalid_response_value


def ValidateJson(
    response: str,
    expected_types: Mapping[str, Any],
) -> bool:
  """Validates the json response."""
  try:
    result = json.loads(_StripMarkdownCodeFences(response))
    if not isinstance(result, Mapping):
      return False
    for key, expected_type in expected_types.items():
      if key not in result:
        return False
      if not isinstance(result[key], type(expected_type)):
        return False
    return True
  except json.JSONDecodeError:
    logging.warning('Failed to parse json: %s', response)
  return False


class ReasoningPrompt(Prompt):
  """A prompt for the reasoning task."""

  NO_ANSWER_STR = reasoning_evaluator.NO_ANSWER_STR
  INVALID_ANSWER_STR = reasoning_evaluator.INVALID_ANSWER_STR
  NO_RESPONSE_STR = reasoning_evaluator.NO_RESPONSE_STR
  PROMPT_TEMPLATE = """
**Task: Answerability Determination and Exact Answer Extraction**

**Goal:** Determine if a question can be answered using the provided context and title, and if so, extract the **exact** answer verbatim from the text.

**Input:** You will receive a question, title and context each in a new line.
 * Question: The question being asked (string or attached audio).
 * Title: The title of the document the context is from.
 * Context: A text passage which can either be a wiki page or a wiki paragraph that may or may not contain the answer.

**Output:** You will always produce a single valid JSON object with the following two double-quoted string keys and values in order, as a plain text string (no markup):
{{{{"rationale": "<explanation>", "answer": "<exact answer or {no_answer}>"}}}}
 * "rationale": (string) Concisely explain either why the answer is supported by specific sentences or phrases in the title or context, or why the question cannot be answered and what information is missing.
 * "answer": (string) If the question IS answerable, the answer copied **exactly** from the title or context (do not paraphrase or summarize; prefer concise answers, shortest possible while complete). If the question IS NOT answerable, output exactly "{no_answer}".

**Important Considerations:**
* **Code change:**  The question may be in a language differ from context and title.  In that case, answer the question with the same language as context and title.
* **Exact Matches:**  Prioritize using the exact words within the provided text. Do not rephrase or summarize. Do not translate to English.
* **Specificity:** Be as specific as possible in your rationale.
* **Title and Context:** Consider both.
* **Direct Answers:** Only use the text from title or context. Do not infer or conclude.
* **Ambiguity:** If a question could have multiple different answers based on the context, the answer should be considered "{no_answer}" as the context is not specific enough. If multiple answers are equally supported and equally correct, select "{no_answer}".
* **No Other Output:** Output only the raw JSON object, starting directly with {{{{"rationale": " and ending with }}}}. Do not include any preamble, transcript, or explanation outside the JSON object.
* **Plain Text JSON Output:** The output must be valid JSON with double quotes around every key and string value (escape any internal double quotes as \\"), as plain text with no markdown or code fences.

Question: {{text}}
Title: {{title}}
Context: {{context}}
"""

  def __init__(self, prompt_template: str = PROMPT_TEMPLATE):
    self.prompt_template = prompt_template.format(no_answer=self.NO_ANSWER_STR)

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> Any:
    assert isinstance(response, str)
    if response == self.NO_RESPONSE_STR:
      return self.NO_RESPONSE_STR
    return ProcessJsonResponse(
        response,
        keys=['answer'],
        key_to_value_map=dict({self.NO_ANSWER_STR: self.NO_ANSWER_STR}),
        invalid_response_value=self.INVALID_ANSWER_STR,
    )


class ClassificationPrompt(Prompt):
  """A prompt for the classification task."""

  PROMPT_TEMPLATE = """
**Task: Intent Classification**

**Goal:** Classify the provided query into one of the following intent classes:
  {class_labels}

**Input:** You will receive a query.
 * Query: The query being issued (string or attached audio).

**Output:** You will always produce a single valid JSON object with the following double-quoted string key and value, as a plain text string (no markup):
{{{{"answer": "<intent class>"}}}}
 * "answer": (string) The intent class of the query.

**Important Considerations:**
* **Exact Matches:** The value of "answer" must match exactly one of the intent class names above. Do not rephrase or summarize.
* **No Other Output:** Output only the raw JSON object, starting directly with {{{{"answer": " and ending with }}}}. Do not include any preamble, transcript, or explanation outside the JSON object.
* **Plain Text JSON Output:** The output must be valid JSON with double quotes around every key and string value, as plain text with no markdown or code fences.

Query: {{text}}
"""
  INVALID_ANSWER_STR = classification_evaluator.INVALID_ANSWER_STR
  NO_RESPONSE_STR = classification_evaluator.NO_RESPONSE_STR

  def __init__(
      self, class_labels: Sequence[str], prompt_template: str = PROMPT_TEMPLATE
  ):
    self.class_labels = set(class_labels)
    self.prompt_template = prompt_template.format(
        class_labels=json.dumps(class_labels)
    )

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> Any:
    assert isinstance(response, str)
    if response == self.NO_RESPONSE_STR:
      return self.NO_RESPONSE_STR
    result = ProcessJsonResponse(
        response,
        keys=['answer'],
        key_to_value_map=None,
        invalid_response_value=self.INVALID_ANSWER_STR,
    )
    if isinstance(result, list):
      result = ' '.join([str(x) for x in result])
    if not isinstance(result, str) or result not in self.class_labels:
      return self.INVALID_ANSWER_STR
    return result


class SpeakerClassificationPrompt(ClassificationPrompt):
  """A prompt for the speaker classification tasks."""

  PROMPT_TEMPLATE = """
*Task: Speaker Classification**

**Goal:** Classify the speaker inthe provided audio clip into one of the following classes:
  {class_labels}

**Input:** You will receive an audio clip containing the recording of a person speaking {{text}}.

**Output:** You will produce a single JSON object as a plain text string (no markup) having the following structure:
 * "answer": (string) The class label of the speaker in the audio clip.

**Important Considerations:**
* **Exact Matches:** The ouput should match exactly one of the class names. Do not rephrase or summarize.
* **No Other Output:** The output should only contain the class name.
* **Plain Text JSON Output:** The output must be a valid JSON string, but it must be a plain text string – no markup of any kind.

{{{{"query": {{text}}}}}}
"""

  def __init__(
      self, class_labels: Sequence[str], prompt_template: str = PROMPT_TEMPLATE
  ):
    super().__init__(class_labels, prompt_template)


def _ExtractAnswerStrings(
    payload: Any, *, in_answer: bool = False
) -> list[str]:
  """Extracts candidate label strings from JSON objects or arrays."""
  if isinstance(payload, Mapping):
    if 'answer' in payload:
      return _ExtractAnswerStrings(payload['answer'], in_answer=True)
    return []
  if isinstance(payload, list):
    candidates = []
    for item in payload:
      candidates.extend(_ExtractAnswerStrings(item, in_answer=in_answer))
    return candidates
  if in_answer and isinstance(payload, str):
    return [payload]
  return []


class SoundClassificationPrompt(Prompt):
  """A prompt for the sound classification tasks."""
  PROMPT_TEMPLATE = """
**Task: {Sound_Name} Classification**

**Goal:** Classify the provided audio clip into the following {sound_name} classes:
  {class_labels}

**Input:** You will receive an audio clip containing the recording of a {sound_name} {{text}}.

**Output:** For each {sound_name} class that correctly describes the audio clip, you will produce a single JSON object as a plain text string (no markup).
Up to {max_num_labels} JSON objects can be output.
Each JSON object should be produced on a new line.
Each JSON object should have the following structure:
 * "answer": (string) The {sound_name} class of the audio clip.

**Important Considerations:**
* Class names are descriptive.
* **Exact Matches:** Each output should match exactly one of the {sound_name} class names. Do not rephrase or summarize.
* **No Other Output:** Each output should only contain the {sound_name} class name.
* **Plain Text JSON Output:** Each output must be a valid JSON string, but it must be a plain text string – no markup of any kind.
"""
  INVALID_ANSWER_STR = reasoning_evaluator.INVALID_ANSWER_STR
  NO_RESPONSE_STR = reasoning_evaluator.NO_RESPONSE_STR

  def __init__(
      self, class_labels: Sequence[str],
      sound_name: str = 'Sound',
      prompt_template: str = PROMPT_TEMPLATE,
      max_num_labels: int = 5,
  ):
    self.class_labels = set(class_labels)
    self.prompt_template = prompt_template.format(
        Sound_Name=sound_name,
        sound_name=sound_name.lower(),
        class_labels=json.dumps(list(class_labels)),
        max_num_labels=max_num_labels,
    )

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> Any:
    assert isinstance(response, str)
    if response == self.NO_RESPONSE_STR:
      return self.NO_RESPONSE_STR
    cleaned = _StripMarkdownCodeFences(response)
    decoder = json.JSONDecoder()
    idx = 0
    n = len(cleaned)
    results = []
    while idx < n:
      while idx < n and cleaned[idx].isspace():
        idx += 1
      if idx >= n:
        break
      try:
        obj, end_idx = decoder.raw_decode(cleaned, idx)
        idx = end_idx
      except json.JSONDecodeError:
        logging.warning('Failed to parse json: %s', cleaned[idx:])
        brace_pos = cleaned.find('{', idx + 1)
        bracket_pos = cleaned.find('[', idx + 1)
        next_json_pos = [pos for pos in (brace_pos, bracket_pos) if pos != -1]
        idx = min(next_json_pos) if next_json_pos else n
        continue
      for candidate in _ExtractAnswerStrings(obj):
        if candidate in self.class_labels and candidate not in results:
          results.append(candidate)
    if not results:
      return self.INVALID_ANSWER_STR
    return '\n'.join(results)


class RetrievalPrompt(Prompt):
  """A prompt for the retrieval task."""

  NO_RESPONSE_STR = reasoning_evaluator.NO_RESPONSE_STR
  INVALID_ANSWER_STR = reasoning_evaluator.INVALID_ANSWER_STR
  PROMPT_TEMPLATE = """
**Task: DocumentRetrieval**

**Goal:** Given a query, find the most relevant document from the provided documents.

*Input:** You will receive a query and a list of documents.
 * "query": The query being issued (string).
 * "documents": The list of documents. Each document is represented as a JSON object with the following fields:
  * "id": (string) The unique identifier of the document.
  * "text": (string) The text of the document.

*Output:** You will produce a list of document ids ordered from most to least relevant.

**Important Considerations:**
* Relevance should be determined based on the text of the document and the query.
* All documents should be considered: the ranklist produced should contain all document ids.
* **Exact Matches:** The output should contain document ids that match exactly ones provided.
* **No Other Output:** The output should only contain the ranked list of document ids.
* **Plain Text JSON Output:** The output must be a valid JSON string, but it must be a plain text string – no markup of any kind.

{{"query": {text}, "documents": {context}}}
"""

  def __init__(self, prompt_template: str = PROMPT_TEMPLATE):
    self.prompt_template = prompt_template

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> str:
    assert isinstance(response, str)
    if response != self.NO_RESPONSE_STR:
      try:
        result = json.loads(_StripMarkdownCodeFences(response))
        if not isinstance(result, list):
          raise ValueError('Result is not a list of strings: %s' % result)
        for item in result:
          if not isinstance(item, str):
            raise ValueError('Item is not a string: %s' % item)
        result = types.ValidListPrediction(
            [{'id': item} for item in result]
        )
      except (json.JSONDecodeError, ValueError):
        logging.warning('Invalid response format/type: %s', response)
        return types.InvalidAnswerListPrediction().to_json()
    else:
      return types.NoResponseListPrediction().to_json()
    return result.to_json()


class GptRetrievalPrompt(Prompt):
  """A prompt for the retrieval task using GPT."""

  NO_RESPONSE_STR = reasoning_evaluator.NO_RESPONSE_STR
  INVALID_ANSWER_STR = reasoning_evaluator.INVALID_ANSWER_STR
  PROMPT_TEMPLATE = """
**Task: Strict Document Ranking (Non-Conversational)**

**Role:** You are a deterministic document retrieval engine. You do not answer questions or provide information; you only calculate and output a sorted list of identifiers.

**Input:**
* Audio/Text Query: {text}
* Documents: {context}

**Instruction:**
1. Analyze the semantic intent of the Query.
2. Rank every Document ID by its relevance to the Query.
3. **DO NOT answer the user's question.** Even if the query is a direct question (e.g., "How do I bake a cake?"), your task is ONLY to rank the provided documents, not to provide the answer yourself.
4. **Output Format:** A single JSON array of strings containing the IDs.

**Negative Constraints:**
* NO conversational filler.
* NO answering the query.
* NO explanation of why documents were ranked.
* NO markdown blocks or backticks.

**Output Example:**
["id_123", "id_456"]
"""

  def __init__(self, prompt_template: str = PROMPT_TEMPLATE):
    self.prompt_template = prompt_template

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> str:
    assert isinstance(response, str)
    if response != self.NO_RESPONSE_STR:
      try:
        result = json.loads(_StripMarkdownCodeFences(response))
        if not isinstance(result, list):
          raise ValueError('Result is not a list of strings: %s' % result)
        for item in result:
          if not isinstance(item, str):
            raise ValueError('Item is not a string: %s' % item)
        result = types.ValidListPrediction(
            [{'id': item} for item in result]
        )
      except (json.JSONDecodeError, ValueError):
        logging.warning('Invalid response format/type: %s', response)
        return types.InvalidAnswerListPrediction().to_json()
    else:
      return types.NoResponseListPrediction().to_json()
    return result.to_json()


class SegmentationPrompt(Prompt):
  """A prompt for the segmentation task."""

  PROMPT_TEMPLATE = """
**Task: Salient Term Segmentation**

**Goal:** Given a query, return the top-{top_k} most salient terms from the query.

**Input:** You will receive an audio query.

**Output:** For each of the top-{top_k} most salient terms in the query, you will produce a single JSON object as a plain text string (no markup).
Up to {top_k} JSON objects can be output, ordered from most to least salient.
Each JSON object should be produced on a new line.
Each JSON object should have the following structure:
 * "term": (string) The salient term from the query.
 * "start_time": (float) start time of the term in seconds.
 * "end_time": (float) end time of the term in seconds.

**Important Considerations:**
* A term must consist of just one word.
* A term is a salient term if it is a topic or a concept that is relevant to the query.
* A term is salient if it would appear in a relatively small number of wikipedia articles.
* **Plain Text JSON Output:** The output must be a valid JSON string, but it must be a plain text string – no markup of any kind.
"""
  INVALID_ANSWER_STR = reasoning_evaluator.INVALID_ANSWER_STR
  NO_RESPONSE_STR = reasoning_evaluator.NO_RESPONSE_STR

  def __init__(self, prompt_template: str = PROMPT_TEMPLATE, top_k: int = 3):
    self.prompt_template = prompt_template.format(top_k=top_k)

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> Any:
    assert isinstance(response, str)
    if response == self.NO_RESPONSE_STR:
      return self.NO_RESPONSE_STR
    lines = _StripMarkdownCodeFences(response).split('\n')
    results = []
    for line in lines:
      cleaned_line = line.strip()
      if not cleaned_line:
        continue
      if ValidateJson(
          cleaned_line,
          {'term': str(), 'start_time': float(), 'end_time': float()},
      ):
        result = json.loads(cleaned_line)
        results.append(result)
    if not results:
      return self.INVALID_ANSWER_STR
    return json.dumps(results)


class SegmentationFromAlignmentPrompt(Prompt):
  """A prompt for the segmentation task."""

  PROMPT_TEMPLATE = """
**Task: Salient Term Segmentation**

**Goal:** Given a query, return the top-{top_k} most salient terms from the query.

**Input:** You will receive the time-aligned transcript of an audio query which has already been transcribed. In the following format:
  * "alignment": The time-aligned transcript of the query. This is a JSON-encoded list of objects, where each object has the following fields:
    * "text": (string) The word at this position in the transcript.
    * "start_time": (float) start time of that word in seconds in the original audio for the query.
    * "end_time": (float) end time of that word in seconds in the original audio for the query.

**Output:** For each of the top-{top_k} most salient terms in the query, you will produce a single JSON object as a plain text string (no markup).
Up to {top_k} JSON objects can be output, ordered from most to least salient.
Each JSON object should be produced on a new line.
Each JSON object should have the following structure:
 * "term": (string) The salient term from the query.
 * "start_time": (float) start time of the term in seconds.
 * "end_time": (float) end time of the term in seconds.

**Important Considerations:**
* A term must consist of just one word.
* A term is a salient term if it is a topic or a concept that is relevant to the query.
* A term is salient if it would appear in a relatively small number of wikipedia articles.
* **Plain Text JSON Output:** The output must be a valid JSON string, but it must be a plain text string – no markup of any kind.

{{{{"alignment": {{text}}}}}}
"""
  INVALID_ANSWER_STR = reasoning_evaluator.INVALID_ANSWER_STR
  NO_RESPONSE_STR = reasoning_evaluator.NO_RESPONSE_STR

  def __init__(self, prompt_template: str = PROMPT_TEMPLATE, top_k: int = 3):
    self.prompt_template = prompt_template.format(top_k=top_k)

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> Any:
    assert isinstance(response, str)
    if response == self.NO_RESPONSE_STR:
      return self.NO_RESPONSE_STR
    lines = _StripMarkdownCodeFences(response).split('\n')
    results = []
    for line in lines:
      cleaned_line = line.strip()
      if not cleaned_line:
        continue
      if ValidateJson(
          cleaned_line,
          {'term': str(), 'start_time': float(), 'end_time': float()},
      ):
        result = json.loads(cleaned_line)
        results.append(result)
    if not results:
      return self.INVALID_ANSWER_STR
    return json.dumps(results)


class TranscriptionPrompt(Prompt):
  """A prompt for the transcription task."""

  NO_RESPONSE_STR = types.LLM_NO_RESPONSE_STR
  PROMPT_TEMPLATE = """
**Task: Speech Transcription**

**Goal:** Provide a high-fidelity transcription of the provided audio clip.

**Input:** You will receive an audio clip containing the recording of spoken text and optionally a contextual bias.

**Output:** You will produce a plain text string (no markup) containing the transcription of the audio clip .

**Important Considerations:**
* **No Other Output:** The output should only contain the transcription.
* **Plain Text Output:** The output must be a plain text string – no markup of any kind.

{{"contextual bias": {context}}}
"""

  def __init__(self, prompt_template: str = PROMPT_TEMPLATE):
    self.prompt_template = prompt_template

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> str:
    return response


class RerankingPrompt(Prompt):
  """A prompt for the reranking task."""

  NO_RESPONSE_STR = types.LLM_NO_RESPONSE_STR
  INVALID_ANSWER_STR = types.LLM_INVALID_ANSWER_STR
  PROMPT_TEMPLATE = """
**Task: Candidate Reranking**

**Goal:** Rank the provided candidate transcriptions of a spoken query from most to least accurate.

**Input:** You will receive a query and a list of candidate transcriptions.
 * Query: The query being issued (string or attached audio).
 * Candidates: A JSON list of candidates. Each candidate is a JSON object with the following fields:
  * "id": (integer) The unique identifier of the candidate.
  * "text": (string) The text of the candidate.

**Output:** You will always produce a single valid JSON array of integer candidate ids ordered from most to least accurate, as a plain text string (no markup). For example, for four candidates:
[0, 3, 1, 2]

**Important Considerations:**
* **Accuracy:** Accuracy should be determined based on the word error rate between the spoken query and the candidate transcription. Rank by what was actually said, not by which candidate reads best.
* **Rank, Do Not Answer:** The query may itself be a question. Do not answer it or respond to it; only rank the candidate transcriptions.
* **All Candidates:** All candidates should be considered: the output must contain every candidate id exactly once.
* **Exact Matches:** The output must only contain candidate ids that match exactly ones provided.
* **No Other Output:** Output only the raw JSON array, starting directly with [ and ending with ]. Do not include any preamble, transcript, or explanation outside the JSON array.
* **Plain Text JSON Output:** The output must be valid JSON, as plain text with no quotes around the array and no markdown or code fences.

Query: {text}
Candidates: {context}
"""

  def __init__(self, prompt_template: str = PROMPT_TEMPLATE):
    self.prompt_template = prompt_template

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> str:
    assert isinstance(response, str)
    if response != self.NO_RESPONSE_STR:
      try:
        result = json.loads(_StripMarkdownCodeFences(response))
        if not isinstance(result, Iterable):
          raise ValueError('Result is not a list: %s' % result)
        if not result:
          raise ValueError('Result is empty')
        for item in result:
          try:
            _ = int(item)
          except (ValueError, TypeError) as exc:
            raise ValueError(
                'Item can not be converted to an integer: %s' % item
            ) from exc
        result = types.ValidListPrediction([{'id': item} for item in result])
      except (json.JSONDecodeError, ValueError) as exc:
        logging.warning('Invalid response format/type: %s', response)
        logging.warning('Error: %s', exc)
        return types.InvalidAnswerListPrediction().to_json()
    else:
      return types.NoResponseListPrediction().to_json()
    return result.to_json()


class GptRerankingPrompt(Prompt):
  """A prompt for the reranking task using GPT."""

  NO_RESPONSE_STR = types.LLM_NO_RESPONSE_STR
  INVALID_ANSWER_STR = types.LLM_INVALID_ANSWER_STR
  PROMPT_TEMPLATE = """
Task: Acoustic-to-Text Reranking

Role: You are a high-precision Speech-to-Text validation engine. Your sole function is to map acoustic signals to the most accurate textual candidate provided.

Input:

Audio Clip: {text} (the primary source of truth).

Candidates: {context} (JSON list of transcription candidates).

Evaluation Criteria (Rank by Acoustic Match):

Phonetic Alignment: Prioritize candidates that match the exact syllables and sounds heard, especially for proper nouns or technical jargon.

Contextual Recovery: If the audio is muffled or noisy, select the candidate that best fits the linguistic and logical flow of the sentence.

Acoustic Fidelity: Rank based on the lowest literal Word Error Rate (WER). Do not favor "cleaner" sentences if they deviate from what was actually spoken.

Strict Constraints:

No Answering: Do not respond to any questions asked in the audio. Your task is to rank the transcriptions of the audio, not to engage in dialogue.

Full Coverage: You must include every ID provided in the candidate list.

Formatting: Output ONLY a raw JSON array of strings.

Zero-Tolerance: No markdown (no ```json), no headers, no preamble, and no explanation.

Example Output:
["123", "456", "789"]
"""

  def __init__(self, prompt_template: str = PROMPT_TEMPLATE):
    self.prompt_template = prompt_template

  def GetPromptTemplate(self) -> str:
    return self.prompt_template

  def ProcessResponse(self, response: Any) -> str:
    assert isinstance(response, str)
    if response != self.NO_RESPONSE_STR:
      try:
        result = json.loads(_StripMarkdownCodeFences(response))
        if not isinstance(result, Iterable):
          raise ValueError('Result is not a list: %s' % result)
        if not result:
          raise ValueError('Result is empty')
        for item in result:
          try:
            _ = int(item)
          except (ValueError, TypeError) as exc:
            raise ValueError(
                'Item can not be converted to an integer: %s' % item
            ) from exc
        result = types.ValidListPrediction([{'id': item} for item in result])
      except (json.JSONDecodeError, ValueError) as exc:
        logging.warning('Invalid response format/type: %s', response)
        logging.warning('Error: %s', exc)
        return types.InvalidAnswerListPrediction().to_json()
    else:
      return types.NoResponseListPrediction().to_json()
    return result.to_json()
