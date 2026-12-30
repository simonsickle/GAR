"""Run the fixed iterative GAR study with one local llama.cpp server at a time."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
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


def run_trial(name: str, root: Path, url: str):
    trial = TRIALS[name]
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
    parser.add_argument("--trials", choices=TRIALS, nargs="+", default=list(TRIALS))
    args = parser.parse_args()
    for model in (DEFAULT, SMALL):
        names = [key for key in TRIALS if key in args.trials and TRIALS[key].model == model]
        if names:
            with local_server(small=model == SMALL) as url:
                for name in names:
                    run_trial(name, args.out.resolve(), url)


if __name__ == "__main__":
    main()
