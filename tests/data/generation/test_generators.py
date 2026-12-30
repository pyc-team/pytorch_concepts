"""Concept generators: an LLM's free-form answer must become a clean concept axis.

The LLM is always fake: a plain callable, or ``LiteLLMBackend`` over a fake
``litellm`` module whose ``completion`` answers from a queue. No provider is
ever called.
"""
import sys
import types
from types import SimpleNamespace

import pytest

from torch_concepts.data.generation.generators import (
    FixedConceptGenerator,
    LiteLLMBackend,
    LLMConceptGenerator,
)


def labels_from(answer, **kwargs):
    """Concept labels generated from one LLM answer."""
    return LLMConceptGenerator(llm=lambda prompt: answer, prompt="p", **kwargs).generate().labels


@pytest.fixture
def completion(monkeypatch):
    """A fake ``litellm.completion`` answering from ``completion.answers``;
    an Exception in the queue is raised instead. Requests go to ``.calls``."""
    def fake(**request):
        fake.calls.append(request)
        answer = fake.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        message = SimpleNamespace(content=answer)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    fake.calls, fake.answers = [], []
    module = types.ModuleType("litellm")
    module.completion = fake
    monkeypatch.setitem(sys.modules, "litellm", module)
    return fake


# ---------------------------------------------------------------- parsing


@pytest.mark.parametrize("answer", [
    '["red", "round", "striped"]',
    '```json\n["red", "round", "striped"]\n```',
    '```\n{"concepts": ["red", "round", "striped"]}\n```',
    "- red\n* round\n• striped",
    "1. red\n2) round\n3: striped",
    "red, round, striped",
    '"red"\n`round`\n\n  striped.  \n',
])
def test_supported_answer_formats_give_the_same_concepts(answer):
    assert labels_from(answer) == ["red", "round", "striped"]


def test_categorical_concepts_keep_their_states_in_order():
    answer = (
        '[{"name": "color", "states": ["Red", "red ", "blue"]},'
        ' {"concept": "round"},'
        ' {"name": "size", "states": "small, large"},'
        ' {"name": "texture", "states": []}]'
    )
    concepts = LLMConceptGenerator(llm=lambda p: answer, prompt="p").generate()
    assert concepts.labels == ["color", "round", "size", "texture"]
    assert concepts.types == ["categorical", "binary", "categorical", "binary"]
    # duplicate states differing in case/whitespace collapse onto the first spelling
    assert concepts.states == [["Red", "blue"], ["0"], ["small", "large"], ["0"]]
    assert list(concepts.cardinalities) == [2, 1, 2, 1]


def test_duplicates_differing_in_case_whitespace_or_final_dot_are_merged():
    answer = "Red\nred \n  RED\nhas  stripes\nhas stripes\nround.\nround"
    assert labels_from(answer) == ["Red", "has stripes", "round"]


def test_unusable_items_are_dropped_not_turned_into_concepts():
    answer = '["red", 3, null, {"foo": 1}, "   ", ".", {"name": "round"}]'
    assert labels_from(answer) == ["red", "round"]


@pytest.mark.parametrize("n", [1, 50])
def test_every_concept_is_kept_in_order(n):
    names = [f"concept {i}" for i in range(n)]
    assert labels_from("\n".join(names)) == names


@pytest.mark.parametrize("answer", [
    "",
    "  \n\t\n",
    "[]",
    '{"concepts": []}',
    "```json\n[]\n```",
])
def test_an_empty_answer_gives_no_concepts(answer):
    concepts = LLMConceptGenerator(llm=lambda p: answer, prompt="p").generate()
    assert concepts.labels == [] and concepts.size == 0


@pytest.mark.parametrize("answer, expected", [
    ('Here are the concepts:\n```json\n["red", "round"]\n```', ["red", "round"]),
    ('["red", "round",]', ["red", "round"]),
    ("- red, round", ["red", "round"]),
    # LiteLLMBackend(repeats=2) joins two JSON answers with a newline
    ('["red", "round"]\n["red", "striped"]', ["red", "round", "striped"]),
])
def test_json_like_answers_do_not_leak_markup_into_concepts(answer, expected):
    assert labels_from(answer) == expected


def test_a_categorical_concept_left_with_one_state_is_rejected_clearly():
    with pytest.raises(ValueError, match="'color'.*cardinality"):
        labels_from('{"name": "color", "states": ["Yes", "yes"]}')


def test_non_text_answers_need_a_custom_parser():
    structured = {"concepts": [{"name": "wing"}, {"label": "tail"}, None, {"name": "beak"}]}
    with pytest.raises(TypeError, match="must be a string"):
        labels_from(structured)
    assert labels_from(structured, parser=lambda out: out["concepts"]) == ["wing", "beak"]


def test_a_custom_postprocessor_cannot_produce_a_dirty_axis():
    def careless(specs):
        return specs + [{"name": " RED. "}, {"name": ""}, 7, "round"]

    assert labels_from("red\nblue", postprocessor=careless) == ["red", "blue", "round"]


# ---------------------------------------------------------------- prompting


def test_string_prompt_is_rendered_with_classes_and_extra_fields():
    seen = []
    generator = LLMConceptGenerator(
        llm=lambda prompt, **kw: seen.append((prompt, kw)) or "red",
        prompt="Concepts for {class_names} ({num_classes}) in {domain}",
        llm_kwargs={"temperature": 0},
    )
    generator.generate(class_names=["cat", "dog"], domain="photos")
    generator.generate(prompt="Override: {class_names}", class_names=["cat"])
    assert seen == [
        ("Concepts for cat, dog (2) in photos", {"temperature": 0}),
        ("Override: cat", {"temperature": 0}),
    ]


def test_callable_prompt_sees_the_dataset_and_its_output_reaches_the_llm():
    dataset, seen = object(), {}
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]

    def prompt(dataset, class_names, **kwargs):
        seen.update(dataset=dataset, class_names=class_names, **kwargs)
        return messages

    received = []
    generator = LLMConceptGenerator(llm=lambda p: received.append(p) or "red", prompt=prompt)
    generator.generate(dataset=dataset, class_names=["a"], indices=[3, 1])
    assert seen == {"dataset": dataset, "class_names": ["a"], "indices": [3, 1]}
    assert len(received) == 1 and received[0] is messages


@pytest.mark.parametrize("prompt, error", [(None, ValueError), (42, TypeError)])
def test_missing_or_invalid_prompt_fails_before_calling_the_llm(prompt, error):
    calls = []
    generator = LLMConceptGenerator(llm=lambda p: calls.append(p) or "red", prompt=prompt)
    with pytest.raises(error, match="prompt"):
        generator.generate(class_names=["a"])
    assert calls == []


# ------------------------------------------------- through LiteLLM (mocked)


def test_litellm_request_carries_system_prompt_options_and_rendered_prompt(completion):
    completion.answers = ["```json\n" '[{"name": "beak shape", "states": ["hooked", "conical"]}]\n```']
    backend = LiteLLMBackend(model="openai/fake", system_prompt="Be terse.",
                             temperature=0.0, timeout=None)
    generator = LLMConceptGenerator(llm=backend, prompt="Birds: {class_names}",
                                    llm_kwargs={"max_tokens": 64})
    concepts = generator.generate(class_names=["robin", "crow"])

    assert completion.calls == [{
        "model": "openai/fake",
        "messages": [{"role": "system", "content": "Be terse."},
                     {"role": "user", "content": "Birds: robin, crow"}],
        "temperature": 0.0,
        "max_tokens": 64,
    }]
    assert concepts.labels == ["beak shape"] and concepts.states == [["hooked", "conical"]]


def test_litellm_repeats_are_merged_and_deduplicated(completion):
    completion.answers = ["- red\n- round", "- Round\n- striped"]
    generator = LLMConceptGenerator(llm=LiteLLMBackend(model="m"), prompt="p",
                                    llm_kwargs={"repeats": 2})
    assert generator.generate().labels == ["red", "round", "striped"]
    assert len(completion.calls) == 2


def test_litellm_empty_content_gives_no_concepts(completion):
    completion.answers = [None]
    assert LLMConceptGenerator(llm=LiteLLMBackend(model="m"), prompt="p").generate().labels == []


class RateLimitError(Exception):
    pass


def test_litellm_rate_limit_is_waited_out_once(completion, monkeypatch):
    slept = []
    monkeypatch.setattr("torch_concepts.llm_backends.time.sleep", slept.append)
    completion.answers = [RateLimitError("429: Please retry in 2.5s"), "red\nround"]
    generator = LLMConceptGenerator(
        llm=LiteLLMBackend(model="m", retry_on_rate_limit=True), prompt="p")
    assert generator.generate().labels == ["red", "round"]
    assert len(completion.calls) == 2 and slept == [3.5]


@pytest.mark.parametrize("backend_kwargs, error", [
    ({}, RateLimitError("429: Please retry in 1s")),  # retrying is opt-in
    ({"retry_on_rate_limit": True, "max_rate_limit_wait": 5}, RateLimitError("Please retry in 30s")),
    ({"retry_on_rate_limit": True}, ValueError("400: bad request")),
])
def test_litellm_errors_that_are_not_retried_propagate(completion, monkeypatch, backend_kwargs, error):
    monkeypatch.setattr("torch_concepts.llm_backends.time.sleep",
                        lambda s: pytest.fail("must not wait"))
    completion.answers = [error, "red"]
    generator = LLMConceptGenerator(llm=LiteLLMBackend(model="m", **backend_kwargs), prompt="p")
    with pytest.raises(type(error)):
        generator.generate()
    assert len(completion.calls) == 1


# ---------------------------------------------------------------- fixed


def test_fixed_vocabulary_ignores_its_inputs():
    generator = FixedConceptGenerator(labels=["striped", "colour"],
                                      types=["binary", "categorical"], cardinalities=[1, 3])
    first = generator.generate()
    again = generator.generate(dataset=object(), class_names=["a"], indices=[0])
    assert again.to_dict() == first.to_dict()
    assert first.states == [["0"], ["0", "1", "2"]]


@pytest.mark.parametrize("kwargs, match", [
    ({"labels": []}, "at least one concept"),
    ({"labels": ["a"], "types": ["binary"], "cardinalities": [3]}, "binary"),
    ({"labels": ["a", "b"], "cardinalities": [1]}, "must match"),
])
def test_fixed_vocabulary_rejects_inconsistent_definitions(kwargs, match):
    with pytest.raises(ValueError, match=match):
        FixedConceptGenerator(**kwargs)
