import pytest

from app.rag.messages import ask_for_same_language, human_message


@pytest.mark.parametrize(
    ("text", "script"),
    [
        ("How do plants grow?", None),
        ("¿Cómo crecen?", None),
        ("पौधे कैसे बढ़ते हैं?", "Devanagari"),
        ("Как растут растения?", "Cyrillic"),
        ("植物如何生长", "Cjk"),
        ("super() क्या करता है?", "Devanagari"),  # mostly
        ("a я", None),  # a tie goes to the first
        ("123 🌋 ?!", None),
    ],
)
def test_names_the_writing_system(text: str, script: str | None) -> None:
    result = ask_for_same_language(human_message(text)).text
    assert result.startswith(text)
    note = result.removeprefix(text)
    assert "same language" in note
    assert (f"in {script} script" in note) if script else ("script" not in note)


def test_keeps_the_image_and_the_original() -> None:
    message = human_message("Look", "aW1hZ2U=", "image/jpeg")
    result = ask_for_same_language(message)
    assert result.content[1]["base64"] == "aW1hZ2U="  # type: ignore[index]
    assert "same language" in result.text
    assert message.text == "Look"
