from pathlib import Path

import pytest
from matplotlib.colors import to_hex

from mlic.compare import CHARTS, GREY, OURS, chart


def test_bars_start_at_zero_and_only_ours_is_coloured(tmp_path):
    figure = chart([("Ours, final", 92.5), ("Other", 80.0)], "A title", tmp_path / "chart.png")
    ax = figure.axes[0]
    assert ax.get_xlim()[0] == 0  # a cut-off axis would exaggerate the differences
    ends = {to_hex(p.get_facecolor()): p.get_path().vertices[:, 0].max() for p in ax.patches}
    assert ends == {GREY: pytest.approx(80), OURS: pytest.approx(92.5)}
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "Other",
        "Ours, final",
    ]  # best on top
    assert {t.get_text() for t in ax.texts} == {"80.0", "92.5"}
    assert (tmp_path / "chart.png").stat().st_size > 0


@pytest.mark.parametrize("name", CHARTS)
def test_readme_shows_each_chart_with_the_same_numbers(name):
    readme = Path("README.md").read_text(encoding="utf-8")
    assert f"docs/figures/{name}.png" in readme
    table = [line for line in readme.splitlines() if line.startswith("|")]
    for label, value in CHARTS[name][1]():
        assert any(label in line and f"{value:.1f}" in line for line in table), label
