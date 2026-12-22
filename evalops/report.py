"""Markdown report generation."""


def markdown_report(
    title: str,
    metric_means: dict[str, float],
    gate_reason: str,
    worsened_cases: list[str] | None = None,
) -> str:
    lines = [
        f"# {title}",
        "",
        "## Metric summary",
        "",
        "| Metric | Mean |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {value:.3f} |" for name, value in metric_means.items())
    lines.extend(["", "## Gate", "", gate_reason])
    if worsened_cases:
        lines.extend(
            ["", "## Worsened cases", "", *[f"- {case}" for case in worsened_cases]]
        )
    return "\n".join(lines) + "\n"
