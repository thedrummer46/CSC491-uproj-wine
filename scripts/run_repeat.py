"""Run one whole repeat: every treatment T1..T6, steps 1..10, one command.

    python scripts/run_repeat.py 2              # repeat 2, all six treatments
    python scripts/run_repeat.py 3 --cap 150    # raise the team spending cap

Each treatment is one chain (a step's prompt carries that trial's earlier
steps, so steps run in order); the six chains run side by side. Steps whose
file already exists are skipped, so after a failure (a usage limit, say),
rerunning the same command picks up where each chain stopped.
"""
import argparse, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def chain(t, repeat, cap, steps):
    for s in steps:
        if (ROOT / "treatments" / f"t{t}" / f"r{repeat:02d}" / f"step{s}.py").exists():
            continue
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_trial.py"),
                            "--t", str(t), "--step", str(s), "--repeat", str(repeat),
                            "--cap", str(cap)], capture_output=True, text=True)
        print((r.stdout + r.stderr).strip(), flush=True)
        if r.returncode:
            return f"t{t}: stopped at step {s}"
    return f"t{t}: done"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("repeat", type=int)
    a.add_argument("--cap", type=float, default=300.0)  # team total in cost.csv
    a.add_argument("--last", type=int, default=10)      # last step to run
    x = a.parse_args()
    steps = range(1, x.last + 1)
    with ThreadPoolExecutor(6) as pool:
        ends = list(pool.map(lambda t: chain(t, x.repeat, x.cap, steps), range(1, 7)))
    print("\n".join(ends))


if __name__ == "__main__":
    main()
