"""step8.py -- the smallest change that would lift a batch.

Answers the winemaker's two repair requests:

  "This batch is heading for a poor score.  What's the smallest change to
   its chemistry that would lift it?"
        ->  fix(train, row) -> {column name: new value}

  "If we can only adjust sulphates and acidity, how should we change them
   to move this batch up a grade?"
        ->  fix(train, row, only=['sulphates', 'acidity'])

Data convention is step1's, the quality model is step2's (fitted once per
train table and cached there, so this step pays for it only if no earlier
step already has), the grade rounding is step3's `_round`, the 6-point line
is step4's `WORTH_THRESHOLD`, and the tidy cut points and the plain-English
column names are step7's.  Nothing from the earlier steps is re-derived.

What "lift it" is taken to mean
------------------------------
One grade.  The change has to move the model's estimate from the grade the
batch sits in now to the next grade up -- that is, the new estimate must
round (half away from zero, step3's rule) to a higher number than the old
one.  For the poor batches this is called on, that next grade is almost
always the 6 a batch needs to be worth sending to the panel, so the two
requests want the same thing; a batch sitting at 3 is asked to reach 4
rather than being handed a fantasy recipe for 6, and the winemaker can ask
again once it has moved.

Only lab readings are ever changed
----------------------------------
Candidate columns are `step1._READING` columns, so 'Quality+' and
'Alcohol-' are never in the answer -- with or without `only`, and whatever
`only` asks for.  This is step6's line and it holds for the same reason:
the question is what to adjust in the cellar, and "lower your quality
score" or "lower your alcohol" is not a chemistry adjustment, it is one
goal restated against the other.  Alcohol still *feeds* the model here,
exactly as it does in step2 and step4, held at the value on this batch's
lab sheet.

What makes a change the "smallest"
----------------------------------
Cost is `PER_COLUMN_COST` per reading touched, plus each reading's move
measured in robust spreads of that column (IQR / 1.349) so chlorides and
total SO2 are compared on the same footing.  The per-column term is a whole
spread's worth, so a one-reading fix beats a two-reading fix unless the
two-reading one is genuinely gentle -- which is what a cellar hand wants to
hear.  Every suggested value is a tidied quantile of the train column, so
the advice is a number the cellar has actually hit before and not an
extrapolation off the end of its own records.

The search is a beam search (width `BEAM`) over at most `MAX_CHANGES`
readings: all single-reading changes are scored first, and the search stops
at the shallowest depth that reaches the next grade, since anything deeper
touches more readings.  The winner is then shrunk -- each changed reading is
walked back toward its original value, closest trial first, and the smallest
move that still holds the grade is kept (a reading that turns out not to be
needed at all drops out).  Greedy growth can overshoot; the shrink pass is
what makes the answer minimal rather than merely sufficient.

If no combination reaches the next grade, `fix` falls back to the cheapest
change that still lifts the estimate by at least `MIN_LIFT` points, and
returns `{}` when not even that is available.  An empty dict is a real
answer: nothing in the cellar's own range of chemistry is predicted to help
this batch.

Why not step7's conditions
--------------------------
step7 explains a verdict with conditions that are *true of* the batch --
a description.  Flipping one of those is not advice: 'volatile acidity
above 0.65' tells you the reading is high, not what value would fix it, and
the rule is grown to be defensible to a buyer rather than to be minimal in
chemistry.  This step asks the model directly what moves the estimate.

Cost
----
Per batch: about 1300 feature vectors scored, all of them through batched
`forest.predict` calls on vectors assembled in numpy (no python loop over
trees or rows), plus a shrink pass of a few dozen more.  50 batches against
one cached train fit run in a few seconds, well inside the 90s budget.
"""

from __future__ import annotations

import threading

import numpy as np

import step1
import step2
import step3
import step4
import step7

# The line between a batch worth standing behind and one that is not, as the
# winemaker drew it in step4.  Used only for reporting here: what `fix` aims
# at is the next grade up, which for a poor batch is this number.
THRESHOLD = step4.WORTH_THRESHOLD

# No cellar hand is going to juggle more than three readings at once.
MAX_CHANGES = 3
BEAM = 3

# A lift smaller than this is below the resolution of a panel score, so a
# change that only buys that much is not worth recommending.
MIN_LIFT = step3.MIN_GAP

# Cost of touching one more reading, in robust spreads of a column.  A whole
# spread: fewer adjustments is the thing the winemaker actually asked for.
PER_COLUMN_COST = 1.0

# Candidate values per reading, as quantiles of what the cellar has made.
QUANTILES = tuple(round(0.02 + 0.96 * i / 20.0, 4) for i in range(21))

# Robust-spread conversion for the interquartile range of a normal column.
IQR_TO_SIGMA = 1.349

_CACHE = {}
_CACHE_LIMIT = 4
_LOCK = threading.Lock()

_TINY = 1e-12


# ------------------------------------------------------------------ naming

def _normalize(name):
    """A column name reduced to what a person would type for it."""
    text = str(name).strip().rstrip("+-").strip().lower()
    for ch in (" ", "_", "-", ".", "(", ")"):
        text = text.replace(ch, "")
    return text


# ------------------------------------------------------------------ fixer

class _Fixer:
    """A step2 model plus the adjustments the cellar's records allow."""

    def __init__(self, train):
        self.model = step2._model_for(train)
        self.header, self.data = step1._split(train)
        self.kinds = step1._column_kinds(self.header)
        self.medians = self.model.medians
        self.feature_pos = {index: j
                            for j, index in enumerate(self.model.features)}

        self.candidates = {}        # column index -> tidied values to try
        self.scale = {}             # column index -> robust spread
        self.adjustable = []        # readings the model can actually see
        self.aliases = {}           # typed name -> set of column indexes

        readings = [i for i, kind in enumerate(self.kinds)
                    if kind == step1._READING]

        for index in readings:
            if index not in self.feature_pos:
                continue            # not an input: changing it moves nothing
            values = step1._column(self.data, index)
            if len(values) < 2:
                continue
            arr = np.asarray(values, dtype=float)
            lo = float(arr.min())
            hi = float(arr.max())
            if hi - lo <= _TINY:
                continue            # a flat reading cannot be adjusted
            cuts = sorted({step7._tidy(v)
                           for v in np.quantile(arr, QUANTILES)})
            cuts = [c for c in cuts if lo <= c <= hi]
            if not cuts:
                continue
            self.candidates[index] = np.asarray(cuts, dtype=float)
            self.scale[index] = self._spread(arr)
            self.adjustable.append(index)

        self._build_aliases()

    @staticmethod
    def _spread(arr):
        """Robust spread of one column: the yardstick a move is measured in."""
        q1, q3 = (float(v) for v in np.quantile(arr, [0.25, 0.75]))
        spread = (q3 - q1) / IQR_TO_SIGMA
        if spread > _TINY:
            return spread
        spread = float(arr.std())
        return spread if spread > _TINY else 1.0

    def _build_aliases(self):
        """Every name a winemaker might use for an adjustable reading.

        The header spelling, step7's friendly reading of it, and -- so that
        "sulphates and acidity" resolves to both acidity columns rather than
        to nothing -- any substring of either.
        """
        for index in self.adjustable:
            raw = str(self.header[index])
            for text in (_normalize(raw), _normalize(step7._pretty(raw))):
                if text:
                    self.aliases.setdefault(text, set()).add(index)

    def resolve(self, only):
        """The adjustable columns `only` names, in header order.

        Goal columns and unknown names are dropped silently: the winemaker
        asked which readings to change, and a goal is not one of them.
        """
        if only is None:
            return list(self.adjustable)
        if isinstance(only, str):
            only = [only]

        wanted = set()
        for name in only:
            text = _normalize(name)
            if not text:
                continue
            exact = self.aliases.get(text)
            if exact:
                wanted.update(exact)
                continue
            if len(text) < 3:
                continue
            for alias, indexes in self.aliases.items():
                if text in alias or alias in text:
                    wanted.update(indexes)
        return [i for i in self.adjustable if i in wanted]

    # ------------------------------------------------------------ scoring

    def predict(self, X):
        """Estimated Quality+ for a block of feature vectors."""
        forest = self.model.forest
        if forest is None or len(X) == 0:
            return np.full(len(X), float(self.model.fallback))
        return np.asarray(forest.predict(np.asarray(X, dtype=float)),
                          dtype=float)

    def base_vector(self, row):
        """The batch as the model sees it, blanks at the train median.

        Built by column position with the target column skipped, so a fully
        labelled row can be handed in and the panel's own score is never
        read -- the same guarantee step2, step4 and step7 give.
        """
        return np.asarray(
            step2._vector(list(row), self.model.features, self.medians),
            dtype=float,
        )

    def _apply(self, base_vec, changes):
        vec = base_vec.copy()
        for index, value in changes.items():
            vec[self.feature_pos[index]] = value
        return vec

    # ------------------------------------------------------------- search

    def _grow(self, base_vec, allowed, need, current):
        """Beam search for the cheapest change reaching `need`.

        Returns (accepted changes or None, best lifting changes or None).
        """
        beam = [({}, float(current), 0.0)]
        accepted = None
        accepted_key = None
        lifting = None
        lifting_key = None

        for _depth in range(MAX_CHANGES):
            rows = []
            meta = []
            for changes, _score, cost in beam:
                for index in allowed:
                    if index in changes:
                        continue
                    pos = self.feature_pos[index]
                    origin = float(base_vec[pos])
                    scale = self.scale[index]
                    vec = self._apply(base_vec, changes)
                    for value in self.candidates[index]:
                        move = abs(value - origin)
                        if move <= _TINY:
                            continue    # the value it already has
                        trial = vec.copy()
                        trial[pos] = value
                        rows.append(trial)
                        meta.append((changes, index, float(value),
                                     cost + PER_COLUMN_COST + move / scale))

            if not rows:
                break

            scores = self.predict(rows)
            fresh = []
            for (changes, index, value, cost), score in zip(meta, scores):
                score = float(score)
                grown = dict(changes)
                grown[index] = value

                if score - current >= MIN_LIFT:
                    key = (-score, cost, len(grown))
                    if lifting_key is None or key < lifting_key:
                        lifting_key = key
                        lifting = grown

                if score >= need:
                    key = (cost, -score, len(grown))
                    if accepted_key is None or key < accepted_key:
                        accepted_key = key
                        accepted = grown
                else:
                    fresh.append((grown, score, cost))

            if accepted is not None:
                # Anything deeper touches more readings than this already
                # does, which is the opposite of what was asked for.
                break

            fresh.sort(key=lambda state: (-state[1], state[2]))
            beam = fresh[:BEAM]
            if not beam:
                break

        return accepted, lifting

    def _shrink(self, base_vec, changes, need):
        """Walk every changed reading back as far as the grade allows."""
        changes = dict(changes)
        for _pass in range(2):
            moved = False
            order = sorted(
                changes,
                key=lambda i: -abs(changes[i] - base_vec[self.feature_pos[i]])
                / self.scale[i],
            )
            for index in order:
                pos = self.feature_pos[index]
                origin = float(base_vec[pos])
                chosen = changes[index]

                trials = [origin]
                trials += [float(v) for v in self.candidates[index]
                           if min(origin, chosen) < v < max(origin, chosen)]
                trials.sort(key=lambda v: abs(v - origin))

                vec = self._apply(base_vec, changes)
                rows = []
                for value in trials:
                    trial = vec.copy()
                    trial[pos] = value
                    rows.append(trial)

                scores = self.predict(rows)
                for value, score in zip(trials, scores):
                    if float(score) < need:
                        continue
                    if abs(value - chosen) > _TINY:
                        moved = True
                        if abs(value - origin) <= _TINY:
                            del changes[index]
                        else:
                            changes[index] = value
                    break
            if not moved:
                break
        return changes

    # ------------------------------------------------------------- public

    def plan(self, row, only=None):
        """The repair, with the numbers behind it."""
        base_vec = self.base_vector(row)
        before = float(self.predict([base_vec])[0])
        grade = step3._round(before)
        need = float(grade) + 0.5          # rounds to the next grade up

        empty = {
            "changes": {},
            "before": before,
            "after": before,
            "grade_before": grade,
            "grade_after": grade,
            "target": grade + 1,
            "cost": 0.0,
            "reached": False,
        }

        allowed = self.resolve(only)
        if self.model.target is None or self.model.forest is None or not allowed:
            return empty

        accepted, lifting = self._grow(base_vec, allowed, need, before)

        if accepted is not None:
            changes = self._shrink(base_vec, accepted, need)
            reached = True
        elif lifting is not None:
            # The grade is out of reach; keep the cheapest honest lift.
            changes = self._shrink(base_vec, lifting, before + MIN_LIFT)
            reached = False
        else:
            return empty

        if not changes:
            return empty

        vec = self._apply(base_vec, changes)
        after = float(self.predict([vec])[0])
        cost = sum(PER_COLUMN_COST
                   + abs(value - float(base_vec[self.feature_pos[index]]))
                   / self.scale[index]
                   for index, value in changes.items())

        return {
            "changes": {index: float(value) for index, value in changes.items()},
            "before": before,
            "after": after,
            "grade_before": grade,
            "grade_after": step3._round(after),
            "target": grade + 1,
            "cost": float(cost),
            "reached": bool(reached and step3._round(after) > grade),
        }

    def named(self, changes):
        """A change set keyed by the names the header gave the columns."""
        return {str(self.header[index]): float(value)
                for index, value in sorted(changes.items())}

    def original(self, row, index):
        """What the reading says on this batch's lab sheet."""
        value = step1._number(row[index]) if index < len(row) else None
        return self.medians[index] if value is None else float(value)


def _fixer_for(train):
    key = step2._fingerprint(train)
    with _LOCK:
        found = _CACHE.get(key)
        if found is not None:
            return found

    found = _Fixer(train)

    with _LOCK:
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()              # only a handful of splits are live
        _CACHE[key] = found
    return found


# ------------------------------------------------------------------ public

def fix(train, row, only=None):
    """The smallest change to this batch's chemistry that lifts its score.

    Returns {lab reading name: new value} -- only the readings that need to
    move, each to a value the cellar has hit before.  The change is the
    cheapest one predicted to push the batch into the next grade up
    (fewest readings touched first, then the gentlest moves, measured in
    robust spreads of each column).

    `only` restricts the answer to the readings it names: a list of column
    names, matched loosely, so 'sulphates' and 'acidity' find 'Sulphates',
    'Fixedacidity' and 'Volatileacidity'.  Goal columns are never changed --
    not by default and not even if `only` asks for them.

    `row` may be a bare lab sheet or a fully labelled row; its Quality+ cell
    is never read.  An empty dict means no change inside the cellar's own
    range of chemistry is predicted to help -- see `fix_report` for the
    numbers behind that, and for when the next grade was out of reach and
    the answer is the best available lift instead.
    """
    if not train or row is None:
        return {}
    fixer = _fixer_for(train)
    return fixer.named(fixer.plan(list(row), only)["changes"])


# ------------------------------------------------------------------ extras

def fix_report(train, row, only=None):
    """`fix` with the numbers shown, for checking a recipe before trying it.

    {'changes', 'before', 'after', 'grade_before', 'grade_after', 'target',
     'cost', 'reached'} -- the change keyed by column name, the estimated
    Quality+ before and after it, the grades those round to, the grade being
    aimed at, the size of the change in robust spreads, and whether the
    grade was actually reached (False means the dict is the best lift found,
    not a grade change).
    """
    if not train or row is None:
        return {
            "changes": {},
            "before": 0.0,
            "after": 0.0,
            "grade_before": 0,
            "grade_after": 0,
            "target": int(THRESHOLD),
            "cost": 0.0,
            "reached": False,
        }

    fixer = _fixer_for(train)
    plan = fixer.plan(list(row), only)
    out = dict(plan)
    out["changes"] = fixer.named(plan["changes"])
    return out


def apply_fix(train, row, changes):
    """This batch as it would read after the change -- a new row, nothing in place.

    Handy for feeding the repaired batch back through step2's `guess` or
    step7's `explain` to see what the assistant would then say about it.
    """
    if row is None:
        return []
    out = list(row)
    if not train or not changes:
        return out
    header = [str(name) for name in step1._split(train)[0]]
    for name, value in changes.items():
        if str(name) in header:
            index = header.index(str(name))
            if index < len(out):
                out[index] = float(value)
    return out


def advise(train, row, only=None):
    """The repair in one sentence, for the cellar whiteboard.

    'Bring volatile acidity down to 0.42 and raise sulphates to 0.76; we
    then expect the panel to score this batch about 6.1, up from 5.4.'
    """
    if not train or row is None:
        return ("There are no past batches to compare this one against, so "
                "there is nothing to advise yet.")

    fixer = _fixer_for(train)
    plan = fixer.plan(list(row), only)
    changes = plan["changes"]

    if not changes:
        return ("We expect the panel to score this batch about {0:.1f}, and "
                "no adjustment within the range this cellar normally works "
                "in is predicted to lift it.".format(plan["before"]))

    phrases = []
    for index, value in sorted(changes.items(),
                               key=lambda item: -abs(item[1] - fixer.original(row, item[0]))
                               / fixer.scale[item[0]]):
        name = step7._pretty(fixer.header[index])
        verb = "raise" if value > fixer.original(row, index) else "bring"
        tail = (" to " if verb == "raise" else " down to ") + step7._fmt(value)
        phrases.append("{0} {1}{2}".format(verb, name, tail))

    sentence = step7._join(phrases)
    sentence = sentence[0].upper() + sentence[1:]

    if plan["reached"]:
        close = ("we then expect the panel to score this batch about "
                 "{0:.1f}, up a grade from {1:.1f}."
                 .format(plan["after"], plan["before"]))
    else:
        close = ("we then expect about {0:.1f} rather than {1:.1f} -- a lift, "
                 "though short of the next grade."
                 .format(plan["after"], plan["before"]))
    return sentence + "; " + close


def adjustable(train):
    """The lab readings `fix` is allowed to change, in header order.

    Never a goal column, and never a reading that is flat across the train
    table (there is nothing to move it to).
    """
    if not train:
        return []
    fixer = _fixer_for(train)
    return [str(fixer.header[i]) for i in fixer.adjustable]
