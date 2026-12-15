"""Command line: ``growthpilot run | ask | brief | serve | download``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from growthpilot import __version__
from growthpilot.config import Effort, LLMMode, get_settings

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="GrowthPilot: causal AI that decides who to e-mail, what to say, and learns as it goes.",
)
console = Console()


def _logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        datefmt="%H:%M:%S",
        handlers=[RichHandler(console=console, show_path=False, markup=False)],
        force=True,
    )
    for noisy in ("httpx", "anthropic", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _summary(results: dict[str, Any]) -> Table:
    table = Table(title="Headline results (held-out customers)", show_lines=False)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    facts = results["ai"]["fact_sheet"]
    mens = facts["campaign_effects"]["Men's e-mail"]["visit"]
    table.add_row("Men's e-mail visit lift (all customers)", f"+{mens['lift_pp']} pp")
    for row in facts["targeting_under_budget"]:
        table.add_row(
            f"Incremental visits / 1,000 customers at {row['budget_pct_of_customers']}% budget",
            f"{row['growthpilot_incremental_visits_per_1000_customers']} "
            f"(random {row['random_targeting']})",
        )
    econ = facts["unit_economics"]["profit_per_1000_customers_usd"]
    table.add_row(
        "Profit per 1,000 customers: GrowthPilot plan vs best campaign to all",
        f"${econ['growthpilot_plan']:,.0f} vs ${econ['best_single_campaign_to_all']:,.0f}",
    )
    learning = facts["always_on_learning"]
    table.add_row(
        "A/B-test opportunity cost recovered by Thompson sampling",
        f"{learning['share_of_ab_test_opportunity_cost_recovered_pct']:.0f}%",
    )
    champion = facts["models"]["champion"]
    table.add_row("Champion uplift model", champion)
    grounding = results["ai"]["grounding"]
    table.add_row(
        f"AI brief ({results['ai']['mode']}) numeric grounding",
        "passed" if grounding["passed"] else f"FAILED: {grounding['ungrounded']}",
    )
    return table


@app.command()
def run(
    llm: Annotated[
        str,
        typer.Option(
            help="AI layer: offline (free, default), claude (paid API), "
            "or auto (Claude only if credentials exist)"
        ),
    ] = "offline",
    fast: Annotated[
        bool, typer.Option(help="Fewer bootstrap draws and replays (smoke test)")
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run the whole autopilot: data contract → models → policy → bandit → AI → exports."""
    from growthpilot.pipeline import run_pipeline

    if llm not in ("auto", "claude", "offline"):
        raise typer.BadParameter("--llm must be auto, claude or offline")
    _logging(verbose)
    mode: LLMMode = llm  # type: ignore[assignment]
    results = run_pipeline(llm_mode=mode, fast=fast)
    console.print(_summary(results))
    s = get_settings()
    console.print(
        f"Dashboard data: {s.dashboard_data_dir / 'growthpilot.json'} · "
        f"brief: {s.reports_dir / 'growth_brief.md'} · charts: {s.docs_images_dir}/"
    )


@app.command()
def ask(
    question: Annotated[
        str, typer.Argument(help="A question about customers, segments or results")
    ],
    effort: Annotated[str | None, typer.Option(help="low | medium | high | xhigh | max")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Ask the Claude analyst agent a question; it answers with SQL over the latest run."""
    from growthpilot.llm.analyst import AnalystAgent
    from growthpilot.llm.client import ClaudeClient, LLMError, resolve_mode

    _logging(verbose)
    s = get_settings()
    if effort is not None:
        if effort not in ("low", "medium", "high", "xhigh", "max"):
            raise typer.BadParameter("effort must be low, medium, high, xhigh or max")
        chosen: Effort = effort  # type: ignore[assignment]
        s = s.model_copy(update={"claude_effort": chosen})
    if not (s.artifacts_dir / "latest" / "results.json").exists():
        console.print("[red]No run found. Run `growthpilot run` first.[/red]")
        raise typer.Exit(1)
    try:
        resolve_mode("claude")
        agent = AnalystAgent.from_artifacts(
            ClaudeClient(s), s.artifacts_dir, max_turns=s.agent_max_turns
        )
        answer = agent.ask(question)
    except LLMError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    for call in answer.tool_calls:
        shown = call.input.get("query", "") if call.tool == "run_sql" else ""
        status = "ok" if call.ok else "error"
        console.print(f"[dim]→ {call.tool} ({status}) {shown}[/dim]")
    console.print(Panel(Markdown(answer.answer), title=f"Answer · {answer.model}", expand=False))


@app.command()
def brief(
    llm: Annotated[
        str, typer.Option(help="offline (free, default), claude (paid API) or auto")
    ] = "offline",
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Regenerate only the AI layer (brief + campaigns) from the latest run's results."""
    from growthpilot.llm.service import generate_ai_outputs
    from growthpilot.reporting.markdown import brief_markdown

    _logging(verbose)
    s = get_settings()
    path = s.artifacts_dir / "latest" / "results.json"
    if not path.exists():
        console.print("[red]No run found. Run `growthpilot run` first.[/red]")
        raise typer.Exit(1)
    results = json.loads(path.read_text())
    if llm not in ("auto", "claude", "offline"):
        raise typer.BadParameter("--llm must be auto, claude or offline")
    mode: LLMMode = llm  # type: ignore[assignment]
    results["ai"] = generate_ai_outputs(results, s, mode)
    payload = json.dumps(results, indent=2)
    path.write_text(payload)
    run_dir = s.artifacts_dir / "runs" / results["meta"]["run_id"]
    if run_dir.exists():
        (run_dir / "results.json").write_text(payload)
    s.dashboard_data_dir.mkdir(parents=True, exist_ok=True)
    (s.dashboard_data_dir / "growthpilot.json").write_text(payload)
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    report = s.reports_dir / "growth_brief.md"
    report.write_text(brief_markdown(results))
    console.print(Markdown(report.read_text()))


@app.command()
def robustness(
    splits: Annotated[int, typer.Option(min=2, help="Number of random splits")] = 20,
    first_seed: Annotated[int, typer.Option(help="Seeds are first_seed, first_seed+1, ...")] = 1001,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Re-run selection, segmentation and evaluation on many random splits."""
    from growthpilot import __version__ as version
    from growthpilot.data.features import build_causal_data
    from growthpilot.data.hillstrom import load_hillstrom
    from growthpilot.reporting.charts import render_robustness
    from growthpilot.reporting.markdown import robustness_markdown
    from growthpilot.robustness import run_robustness

    _logging(verbose)
    s = get_settings()
    data = build_causal_data(load_hillstrom(s.data_dir))
    report = run_robustness(
        data, s, seeds=range(first_seed, first_seed + splits), reference_seed=s.seed
    )
    report["version"] = version
    payload = json.dumps(report, indent=2)
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "robustness.json").write_text(payload)
    (s.reports_dir / "robustness.md").write_text(robustness_markdown(report))
    render_robustness(report, s.docs_images_dir)
    console.print(Markdown((s.reports_dir / "robustness.md").read_text()))


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Serve the decision API (FastAPI) for the promoted model."""
    import uvicorn

    uvicorn.run("growthpilot.api.app:app", host=host, port=port, log_level="info")


@app.command()
def download(
    data_dir: Annotated[Path | None, typer.Option(help="Where to store the dataset")] = None,
) -> None:
    """Download and checksum the Hillstrom dataset."""
    from growthpilot.data.hillstrom import download_hillstrom

    path = download_hillstrom(data_dir or get_settings().data_dir)
    console.print(f"Dataset ready: {path}")


@app.command()
def version() -> None:
    """Print the GrowthPilot version."""
    console.print(__version__)


if __name__ == "__main__":
    app()
