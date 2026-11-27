from rp.models import Answer


def render(answer: Answer) -> tuple[str, list[tuple[str, str]]]:
    """Message text plus (name, content) side elements. Chainlit links an element to the
    message when its name appears in the text, so the Sources lines use the element names.
    The footer also keeps sources visible in resumed chats, where elements are not stored."""
    if not answer.citations:
        return answer.text, []
    sources = "\n".join(f"- {c.label}" for c in answer.citations)
    sides = [(c.label, f"> {c.cited_text}\n\n{c.url}") for c in answer.citations]
    return f"{answer.text}\n\n**Sources**\n{sources}", sides
