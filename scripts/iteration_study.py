"""Run the fixed iterative GAR study with one local llama.cpp server at a time."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from gar.loop import DEFAULT_ROUNDS
from scripts.ask import DEFAULT, SMALL, local_server

MAIN = ("rag", "gar", "iterative", "igar", "matched-rag")
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Trial:
    dataset: str
    start: int
    n: int
    methods: tuple[str, ...] = MAIN
    rounds: int = DEFAULT_ROUNDS
    model: str = DEFAULT
    early_stop: bool = False


TRIALS = {
    "hotpot": Trial("hotpot", 2250, 1500, (*MAIN, "refine-rag")),
    "early": Trial("hotpot", 2250, 1500, ("igar", "refine-rag"), early_stop=True),
    "musique": Trial("musique", 0, 600),
    "squad": Trial("squad", 7100, 500),
    "withheld": Trial("withheld", 0, 229, ("igar",)),
    "small": Trial("hotpot", 2250, 750, model=SMALL),
}


# An exploratory supplement after looking at the primary result. Never add it
# to the timed, shuffled calls in the initial study.
CONTROLS = {
    name: replace(TRIALS[name], methods=("refine-rag",))
    for name in ("musique", "squad", "withheld", "small")
}


def control_trials(root: Path):
    """Return complete cohorts to check, counting any partial folder as an error later."""
    return {name: trial for name, trial in CONTROLS.items() if (root / name).is_dir()}


def run_trial(name: str, root: Path, url: str, trial: Trial | None = None):
    trial = trial or TRIALS[name]
    print(f"Running {name} with {trial.model}", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "scripts.benchmark",
            "--url",
            url,
            "--data",
            f"data/{trial.dataset}",
            "--out",
            str(root / name),
            "--start",
            str(trial.start),
            "--limit",
            str(trial.n),
            "--methods",
            *trial.methods,
            "--rounds",
            str(trial.rounds),
            *(["--early-stop"] if trial.early_stop else []),
            "-k",
            "5",
        ],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".cache/loop-runs")
    parser.add_argument("--trials", choices=TRIALS, nargs="+")
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Run only the supplementary RAG with follow-up in OUT/controls",
    )
    args = parser.parse_args()
    trials = CONTROLS if args.controls else TRIALS
    chosen = args.trials or list(trials)
    if set(chosen) - trials.keys():
        parser.error("The follow-up control is already in the main HotpotQA runs")
    out = args.out.resolve()
    if args.controls:
        out = out / "controls"
    for model in (DEFAULT, SMALL):
        names = [key for key in trials if key in chosen and trials[key].model == model]
        if names:
            with local_server(small=model == SMALL) as url:
                for name in names:
                    run_trial(name, out, url, trials[name])


if __name__ == "__main__":
    main()
