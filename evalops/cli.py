"""EvalOps command-line interface."""

from pathlib import Path

import typer
import yaml

from evalops.dataset import dataset_hash, load_jsonl
from evalops.gate import regression_gate

app = typer.Typer(add_completion=False)


@app.command()
def run(experiment: Path) -> None:
    """Validate an experiment and dataset configuration."""
    config = yaml.safe_load(experiment.read_text(encoding="utf-8"))
    dataset_path = Path(config["dataset"])
    cases = load_jsonl(dataset_path)
    typer.echo(
        f"experiment={experiment} cases={len(cases)} dataset_hash={dataset_hash(cases)}"
    )


@app.command()
def compare(baseline: float, candidate: float) -> None:
    """Print a simple paired mean difference."""
    typer.echo(f"difference={candidate - baseline:.6f}")


@app.command()
def gate(
    baseline: float,
    candidate: float,
    cases: int,
    min_cases: int = 30,
    max_drop: float = 0.05,
) -> None:
    """Apply the configured minimum-case and drop gate."""
    decision = regression_gate(
        {"overall": baseline},
        {"overall": candidate},
        {},
        max_drop,
        cases,
        min_cases,
    )
    typer.echo(decision.reason)
    raise typer.Exit(code=0 if decision.passed else 1)


@app.command("baseline-set")
def baseline_set(name: str, value: float) -> None:
    """Record a baseline value in stdout for now."""
    typer.echo(f"baseline {name}={value}")


@app.command()
def synth(document: Path) -> None:
    """Validate a source document before synthetic case generation."""
    if not document.is_file():
        raise typer.BadParameter(f"document not found: {document}")
    typer.echo(f"synthetic candidates require manual review; source={document}")


@app.command()
def calibrate(labels: Path) -> None:
    """Validate a human-label file for calibration."""
    if not labels.is_file():
        raise typer.BadParameter(f"labels not found: {labels}")
    typer.echo(f"calibration labels={labels}")


@app.command()
def report(output: Path) -> None:
    """Create a placeholder markdown report path."""
    output.write_text("# EvalOps report\n", encoding="utf-8")
    typer.echo(str(output))


if __name__ == "__main__":
    app()
