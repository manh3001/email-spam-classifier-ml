import pytest


@pytest.fixture
def learnable_csv(tmp_path):
    """A small, separable dataset whose messages survive deduplication."""
    rows = ["v1,v2,,,"]
    for i in range(15):
        rows.append(f'spam,"free money prize winner click now claim cash {i}",,,')
        rows.append(f'ham,"hey are we meeting for lunch tomorrow at noon {i}",,,')
    csv = tmp_path / "spam.csv"
    csv.write_text("\n".join(rows) + "\n", encoding="latin-1")
    return csv
