import csv
import io

import pytest

from minirag.operate import combine_contexts
from minirag.utils import encode_string_by_tiktoken


SECTIONS = ["Entities", "Relationships", "Sources"]


def make_context(section, rows):
    output = io.StringIO()
    csv.writer(output).writerows(rows)
    return f"-----{section}-----\n```csv\n{output.getvalue()}\n```\n"


def read_section(context, section):
    return context.split(f"-----{section}-----\n```csv\n", 1)[1].split("\n```", 1)[0]


@pytest.mark.parametrize("section", SECTIONS)
@pytest.mark.parametrize(
    "contents,retained",
    [
        pytest.param(
            ["first record", "雪山 café", "left\u0085right", "left\u2028right", "left\u2029right"],
            5,
            id="short",
        ),
        pytest.param(
            [f"record-{i} " + ("evidence " * 80).rstrip() for i in range(60)],
            None,
            id="many-rows",
        ),
        pytest.param(["evidence " * 2300], 0, id="oversized-row"),
    ],
)
def test_combined_sections_obey_token_budget(section, contents, retained):
    rows = [["id", "content"]] + list(enumerate(contents))
    high = make_context(section, rows[: len(rows) // 2 + 1])
    low = make_context(section, rows)
    combined = read_section(combine_contexts(high, low), section)

    assert len(encode_string_by_tiktoken(combined)) <= 2000
    parsed = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(combined))]
    assert parsed[0] == rows[0]
    assert all(len(row) == 2 for row in parsed)
    actual = [row[1] for row in parsed[1:]]
    assert len(actual) == len(set(actual))
    assert set(actual) <= {content.strip() for content in contents}
    if retained is None:
        assert 0 < len(actual) < len(contents)
    else:
        assert len(actual) == retained


@pytest.mark.parametrize("extra_tokens", [0, 1])
def test_combined_section_accepts_exact_budget(extra_tokens):
    prefix = "id,\tcontent\n1,\t"
    content = "boundary"
    padding = 2000 - len(encode_string_by_tiktoken(prefix + content))
    content += " token" * (padding + extra_tokens)
    assert len(encode_string_by_tiktoken(prefix + content)) == 2000 + extra_tokens

    context = make_context("Sources", [["id", "content"], [0, content]])
    combined = read_section(combine_contexts(context, ""), "Sources")

    if extra_tokens:
        assert combined == "id,\tcontent"
    else:
        assert combined == prefix + content


@pytest.mark.parametrize("missing", [False, True])
def test_combined_empty_contexts_remain_empty(missing):
    if missing:
        with pytest.warns(UserWarning):
            combined = combine_contexts(None, None)
    else:
        combined = combine_contexts("", "")
    assert [read_section(combined, section) for section in SECTIONS] == ["", "", ""]


@pytest.mark.parametrize("only_need_context", [True, False])
def test_hybrid_query_bounds_context_before_return_or_generation(only_need_context):
    import asyncio
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from minirag.base import QueryParam
    from minirag.operate import hybrid_query

    prompts = []

    async def model(prompt, system_prompt=None):
        if system_prompt is None:
            return json.dumps({"low_level_keywords": ["entity"], "high_level_keywords": []})
        prompts.append(system_prompt)
        return "answer"

    graph = SimpleNamespace(
        get_node=AsyncMock(
            return_value={
                "entity_type": "TEST",
                "description": "evidence " * 2300,
                "source_id": "chunk-1",
            }
        ),
        node_degree=AsyncMock(return_value=1),
        get_node_edges=AsyncMock(return_value=[]),
    )
    entities = SimpleNamespace(query=AsyncMock(return_value=[{"entity_name": "entity"}]))
    chunks = SimpleNamespace(get_by_id=AsyncMock(return_value={"content": "a short source"}))
    with pytest.warns(UserWarning, match="High Level context is None"):
        result = asyncio.run(
            hybrid_query(
                "question",
                graph,
                entities,
                None,
                chunks,
                QueryParam(only_need_context=only_need_context),
                {"llm_model_func": model},
            )
        )

    context = result if only_need_context else prompts[0]
    if not only_need_context:
        assert result == "answer"
    assert len(encode_string_by_tiktoken(read_section(context, "Entities"))) <= 2000
    assert "a short source" in read_section(context, "Sources")
