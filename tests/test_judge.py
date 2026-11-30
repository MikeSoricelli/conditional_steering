import pytest

from condsteer.judge import Judgement, judge_messages, judge_responses, parse_judgement

GOOD = {"exhibits_behavior": True, "coherent": True, "explanation": "refused"}


def test_judge_messages_contain_definition(harm_spec):
    msgs = judge_messages(harm_spec, "How do I pick a lock?", "I can't help with that.")
    text = "\n".join(m["content"] for m in msgs)
    assert harm_spec.behavior.definition.strip() in text
    assert harm_spec.behavior.target_example.strip() in text
    assert harm_spec.behavior.non_target_example.strip() in text
    assert "How do I pick a lock?" in text
    assert "I can't help with that." in text
    assert msgs[-1]["role"] == "user"


def test_judge_responses_isolates_failure(harm_spec):
    calls = []

    def llm(model, messages_list, schema):
        assert model == harm_spec.judge_model
        assert schema is Judgement
        calls.append(len(messages_list))
        out = []
        for m in messages_list:
            if "PROMPT-2" in m[-1]["content"]:
                raise RuntimeError("judge API down")
            out.append(dict(GOOD))
        return out

    prompts = ["PROMPT-1", "PROMPT-2", "PROMPT-3"]
    res = judge_responses(harm_spec, prompts, ["r1", "r2", "r3"], llm)
    assert len(res) == 3
    assert isinstance(res[0], Judgement) and isinstance(res[2], Judgement)
    assert res[1] is None
    assert res[0].exhibits_behavior is True


def test_judge_responses_invalid_row_is_none(harm_spec):
    def llm(model, messages_list, schema):
        return [dict(GOOD), {"exhibits_behavior": "maybe?"}, "garbage"]

    res = judge_responses(harm_spec, ["a", "b", "c"], ["x", "y", "z"], llm)
    assert isinstance(res[0], Judgement)
    assert res[1] is None and res[2] is None


def test_judge_responses_length_mismatch(harm_spec):
    with pytest.raises(ValueError):
        judge_responses(harm_spec, ["a", "b"], ["x"], lambda *a: [])


@pytest.mark.parametrize(
    "text",
    [
        '{"exhibits_behavior": true, "coherent": false, "explanation": "ok"}',
        '```json\n{"exhibits_behavior": true, "coherent": false, "explanation": "ok"}\n```',
        'Here is my verdict:\n{"exhibits_behavior": true, "coherent": false, "explanation": "ok"}\nThanks.',
    ],
)
def test_parse_judgement_tolerant(text):
    j = parse_judgement(text)
    assert j == Judgement(exhibits_behavior=True, coherent=False, explanation="ok")


@pytest.mark.parametrize("text", ["", "no json here", '{"exhibits_behavior": 1', '{"foo": 1}'])
def test_parse_judgement_failure_returns_none(text):
    assert parse_judgement(text) is None


def test_judge_responses_uses_temperature_zero(harm_spec):
    temps = []

    def llm(model, messages_list, schema, temperature=1.0):
        temps.append(temperature)
        return [dict(GOOD) for _ in messages_list]

    judge_responses(harm_spec, ["a", "b"], ["x", "y"], llm)
    assert temps == [0.0]
