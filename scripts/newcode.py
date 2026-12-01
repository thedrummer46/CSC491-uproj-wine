"""New code per step, per treatment: the data for the Results histogram.

    python scripts/newcode.py > results/newcode.csv

"cloc per tag": for every tag stepN, read each treatment's stepN.py exactly
as it was at that tag and count its lines of functional code: as cloc's
"code" column, blank lines, comments and docstrings are left out, so
commenting habits don't count as code. (run_trial.py's `loc` in cost.csv is
the older non-blank count, kept as logged.) Averaged over repeats (T7 has
one copy).

  loc      lines of code in stepN.py at tag stepN
  pct_new  100 * loc / lines in step1..step10.py (each at its own tag): this
           step's share of the treatment's whole ladder, as in the spec's
           car-yard table (150 of 333 lines = 45%). The histogram's y-axis.
           Flat bars (about 10% each) mean every step cost the same.

A tag only needs to sit on a commit holding every treatment's stepN.py.
"""
import ast, io, re, subprocess, sys, tokenize
from collections import defaultdict
from functools import lru_cache
from statistics import mean

FILE = re.compile(r"treatments/(t\d+)/(?:(r\d\d)/)?step(\d+)\.py$")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout


SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
        tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER}


def code_lines(src):
    """Lines holding code: not blank, not only a comment, not part of a
    docstring (any statement that is just a string, as cloc counts them)."""
    docs = set()
    for node in ast.walk(ast.parse(src)):
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            docs.update(range(node.lineno, node.end_lineno + 1))
    got = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in SKIP or (tok.type == tokenize.STRING and tok.start[0] in docs):
            continue
        got.update(range(tok.start[0], tok.end[0] + 1))
    return len(got)


@lru_cache(maxsize=None)
def loc(ref, path):
    return code_lines(git("show", f"{ref}:{path}"))


@lru_cache(maxsize=None)
def lines(ref, n):
    "{(treatment, repeat): loc of stepN.py} at REF."
    out = {}
    for path in git("ls-tree", "-r", "--name-only", ref, "--", "treatments").splitlines():
        m = FILE.match(path)
        if m and int(m[3]) == n:
            out[(m[1], m[2] or "-")] = loc(ref, path)
    return out


def table(refs):
    "{treatment: {step: [(loc, pct_new) per repeat]}}; REFS = [(ref, n)]."
    per = {n: lines(ref, n) for ref, n in refs}
    total = defaultdict(int)
    for got in per.values():
        for k, v in got.items():
            total[k] += v
    out = defaultdict(lambda: defaultdict(list))
    for n, got in per.items():
        for (t, r), v in sorted(got.items()):
            out[t][n].append((v, 100 * v / total[(t, r)] if total[(t, r)] else 0))
    return out


def tags():
    "[(tag, n)] for every stepN tag, in step order."
    ts = [t for t in git("tag", "-l", "step*").split() if re.fullmatch(r"step\d+", t)]
    return sorted(((t, int(t[4:])) for t in ts), key=lambda x: x[1])


def at(ref, n):
    "{treatment: [(loc, pct_new) per repeat]} for step N at REF (pct over every tag)."
    return {t: steps[n] for t, steps in table([(r, k) if k != n else (ref, n)
                                              for r, k in tags()]).items() if n in steps}


def main(refs):
    "REFS: [(ref, n)], by default every stepN tag."
    print("treatment,step,tag,repeats,loc,pct_new")
    d = table(refs)
    for ref, n in refs:
        for t in sorted(d, key=lambda t: int(t[1:])):
            if vals := d[t].get(n):
                print(f"{t},{n},{ref},{len(vals)},"
                      f"{mean(v[0] for v in vals):.1f},{mean(v[1] for v in vals):.1f}")


if __name__ == "__main__":
    # testing aid: `--at REF N` measures step N at any commit, tag or not
    if sys.argv[1:2] == ["--at"]:
        main([(sys.argv[2], int(sys.argv[3]))])
    else:
        main(tags())
