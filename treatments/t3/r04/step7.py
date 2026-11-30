"""Step 7: explaining a verdict, for the winemaker's assistant.

The cellar's last two questions, and the only ones whose answer has to be
*defensible* rather than merely right:

* "This batch was flagged as poor.  Explain why in words my cellar staff will
  understand."  -> ``explain(train, row)``
* "If a buyer asks why we rated this batch premium, give me a short reason I
  can defend."  -> ``why(train, row)`` behind ``explain``

The verdict itself is step 2's estimate held against the line the winemaker
drew in step 4: a predicted Quality+ of 6 or better is ``'good'``, below is
``'poor'``.  So the assistant still speaks with one voice -- ``verdict`` never
disagrees with ``guess``, and ``worth`` from step 4 draws the same line.

What makes a reason defensible
------------------------------
Not "the model said so", and not a list of importances either -- step 6
already answers which readings matter *in general*.  Here the winemaker is
standing in front of one batch with a buyer, so the reason has to be a claim
about this batch that the cellar can check on the lab sheet and that the
cellar's own records bear out:

    Volatile acidity above 0.64 and alcohol below 10.2 -- of our 190 past
    batches in that range, 86% scored below 6.

That is a **rule**: a handful of conditions, every one true of this batch,
such that the past batches satisfying all of them mostly got this batch's
verdict.  It is checkable (read the three figures off the sheet), falsifiable
(the winemaker can go and count those batches), and it does not depend on
trusting the forest.

How the rule is found
---------------------
Anchors, in the style of a local surrogate, but grown greedily and read off
the train rows themselves rather than off synthetic neighbours:

1. Every lab reading gives two candidate conditions aimed at this batch --
   one bound on each side, placed at a quantile of the train column that the
   batch's own reading satisfies.  Only lab readings are ever used, never a
   goal column: step 2's rule, and the one that keeps the reason honest,
   since "quality is low because alcohol is low" would be reading one answer
   off another.
2. Start from the whole cellar and repeatedly add the condition that most
   improves the **purity** of the surviving batches -- the share of them whose
   own verdict matches this batch's -- with a Wilson lower bound so a
   condition cannot win by surviving down to three batches.
3. Stop as soon as purity clears the bar (85%), or when no condition helps,
   or at four conditions, because a reason the staff cannot hold in their
   head is not a reason they will act on.
4. Then prune: drop any condition the rule no longer needs.  Short reasons
   are defensible reasons.

Each train batch's verdict is its *own predicted* verdict, from the same
model, not its panel score -- the question is why the assistant called this
batch poor, so the rule has to explain the assistant.  The panel's actual
scores are then quoted alongside in ``explain``, which is the part the buyer
cares about and the part that makes the claim checkable.

Bounds are reported as the panel and the lab would state them: rounded to the
precision the column is actually recorded in, and always relaxed in the
batch's favour when rounding, so every returned condition is guaranteed true
of the batch -- a reason that misquotes the sheet is worse than no reason.

Cost: ``verdict`` and ``why`` run 320 times each on the same train rows, so
all shared work -- one step 2 fit (reused from step 2's own cache), the train
rows' predicted verdicts, the candidate thresholds and a boolean mask per
candidate -- is computed once and cached on the identity and shape of the
train object.  Each later call is one forward pass plus a few hundred
vectorised mask intersections over 1,279 rows: microseconds.  A whole split is
a couple of seconds, far inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

import step1
import step2

# The line the winemaker drew: a 6 is worth the panel's time, below is not.
GOOD_SCORE = 6.0
GOOD = "good"
POOR = "poor"

# How pure a rule's region has to be before we stop looking: "mostly share
# ROW's verdict", held to a standard the winemaker could defend to a buyer.
TARGET_PURITY = 0.85

# A rule must beat the cellar's base rate by at least this much to be worth
# saying out loud -- otherwise it is describing the cellar, not the batch.
MIN_LIFT = 0.02

# Conditions in a reason.  Four is already more than staff will remember; we
# stop earlier whenever purity allows.
MAX_CONDITIONS = 4

# A region narrower than this is a coincidence, not a rule.
MIN_SUPPORT_ROWS = 15
MIN_SUPPORT_SHARE = 0.01

# Confidence level behind the Wilson lower bound used to score a region, so a
# narrow-but-pure region cannot out-rank a broad, solid one.
WILSON_Z = 1.96

# Candidate cut points per reading per side: deciles, which are where a
# winemaker's own rules of thumb tend to sit anyway.
QUANTILES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)

EPS = 1e-12


def _header(rows):
    return step1._header(rows)


def _data_rows(rows):
    return step1._data_rows(rows)


def _as_float(value):
    return step1._as_float(value)


def _pretty_name(name):
    """The column as cellar staff say it, not as the CSV spells it.

    ``Volatileacidity`` -> ``volatile acidity``, ``Alcohol-`` -> ``alcohol``:
    the goal suffix and the run-together header are the file's business, not
    the staff's.
    """
    clean = str(name).strip().rstrip(
        step1.MAXIMIZE_SUFFIX + step1.MINIMIZE_SUFFIX
    ).strip()
    known = {
        "fixedacidity": "fixed acidity",
        "volatileacidity": "volatile acidity",
        "citricacid": "citric acid",
        "residualsugar": "residual sugar",
        "cl": "chlorides",
        "freeso2": "free sulphur dioxide",
        "totals02": "total sulphur dioxide",
        "totalso2": "total sulphur dioxide",
        "density": "density",
        "ph": "pH",
        "sulphates": "sulphates",
        "alcohol": "alcohol",
        "quality": "quality",
    }
    spoken = known.get(clean.replace(" ", "").lower())
    if spoken is not None:
        return spoken
    # Unknown header: split CamelCase into words rather than inventing a name.
    words = []
    current = ""
    for character in clean:
        if character.isupper() and current and not current[-1].isupper():
            words.append(current)
            current = character
        else:
            current += character
    if current:
        words.append(current)
    return " ".join(words).lower() if words else clean.lower()


def _decimals(values):
    """How many decimal places this column is actually recorded in.

    Lab sheets record chlorides to three places and alcohol to one; quoting a
    bound as 0.6400000000000001 would make a true statement look careless.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 3
    sample = finite if finite.size <= 400 else finite[:400]
    for places in range(0, 5):
        scaled = sample * (10.0 ** places)
        if np.all(np.abs(scaled - np.round(scaled)) < 1e-6):
            return places
    return 4


def _round_bound(threshold, places, operator, value):
    """A bound at the column's own precision that is still true of the batch.

    Rounding a threshold can flip the condition it came from, so we round and
    then nudge the bound outwards -- away from the batch -- until the batch
    satisfies it again.  Being a touch looser than necessary costs the rule a
    little sharpness; being wrong costs the winemaker the argument.
    """
    step = 10.0 ** (-places)
    if operator in ("<", "<="):
        bound = math.ceil(threshold * (10.0 ** places) - 1e-9) / (10.0 ** places)
        for _ in range(4):
            if (value < bound) if operator == "<" else (value <= bound):
                break
            bound += step
    else:
        bound = math.floor(threshold * (10.0 ** places) + 1e-9) / (10.0 ** places)
        for _ in range(4):
            if (value > bound) if operator == ">" else (value >= bound):
                break
            bound -= step
    return round(bound, places)


def _wilson_lower(hits, total, z=WILSON_Z):
    """Lower confidence bound on a share -- a pessimist's purity.

    Five of five looks perfect and means little; 170 of 190 looks worse and
    means much more.  Scoring regions by this bound is what stops the search
    from chasing tiny pockets of the cellar.
    """
    if total <= 0:
        return 0.0
    phat = hits / float(total)
    denominator = 1.0 + z * z / total
    centre = phat + z * z / (2.0 * total)
    margin = z * math.sqrt(
        max(phat * (1.0 - phat) / total + z * z / (4.0 * total * total), 0.0)
    )
    return max(0.0, (centre - margin) / denominator)


class _Candidate:
    """One condition the search may add, with its train-row mask precomputed."""

    __slots__ = ("column", "name", "operator", "threshold", "places", "mask")

    def __init__(self, column, name, operator, threshold, places, mask):
        self.column = column
        self.name = name
        self.operator = operator
        self.threshold = threshold
        self.places = places
        self.mask = mask

    def holds_for(self, value):
        if value is None or not math.isfinite(value):
            return False
        if self.operator == "<":
            return value < self.threshold
        if self.operator == "<=":
            return value <= self.threshold
        if self.operator == ">":
            return value > self.threshold
        return value >= self.threshold


class _Explainer:
    """Everything both answers are read off, built once per train object."""

    def __init__(self, train):
        header = _header(train)
        data = _data_rows(train)
        self.header = header

        self.target_index = step2._target_index(header)
        self.feature_indices = [
            index
            for index in step2._feature_indices(header, self.target_index)
            if not step2._is_goal(header[index]) and index != self.target_index
        ]
        self.names = [str(header[index]) for index in self.feature_indices]
        self.train = train

        self.X = step2._design_matrix(data, self.feature_indices)
        if self.X.size:
            self.X = step2._fill(self.X, step2._column_medians(self.X))
        self.truth = step2._targets(data, self.target_index)
        self.rows = self.X.shape[0] if self.X.size else len(data)

        # Why the *assistant* calls a batch good or poor: its own predictions
        # on the train rows, not the panel's scores.  The rule has to explain
        # the verdict the winemaker was given.
        self.predicted = self._predict_train(data)
        self.labels = self.predicted >= GOOD_SCORE
        self.good_rate = (
            float(np.mean(self.labels)) if self.labels.size else 0.0
        )

        self.places = [
            _decimals(self.X[:, c]) if self.X.size else 3
            for c in range(len(self.feature_indices))
        ]
        self.candidates = self._build_candidates()

    # -- shared groundwork -----------------------------------------------

    def _predict_train(self, data):
        """The step 2 estimator's score for every train row.

        One batched forward pass where the cached pipeline allows it, falling
        back to row-by-row ``guess`` calls so this never becomes the step that
        breaks when the model could not be fitted.
        """
        if not data:
            return np.zeros(0, dtype=float)
        model = step2._model_for(self.train)
        if model.estimator is not None and model.feature_indices:
            matrix = step2._design_matrix(data, model.feature_indices)
            filled = step2._fill(matrix, model.medians)
            try:
                values = np.asarray(
                    model.estimator.predict(filled), dtype=float
                )
                if values.shape == (len(data),):
                    return np.nan_to_num(values, nan=model.fallback)
            except Exception:
                pass
        return np.asarray(
            [step2.guess(self.train, row) for row in data], dtype=float
        )

    def _build_candidates(self):
        """Two sided conditions per reading per quantile, masks precomputed.

        Masks are the whole trick behind the cost: scoring a region during the
        search is then a boolean ``and`` over 1,279 entries rather than a pass
        over the data, so 320 explanations stay in the milliseconds.
        """
        candidates = []
        if not self.X.size:
            return candidates
        for column, name in enumerate(self.names):
            values = self.X[:, column]
            finite = values[np.isfinite(values)]
            if finite.size < MIN_SUPPORT_ROWS:
                continue
            cuts = np.unique(np.quantile(finite, QUANTILES))
            places = self.places[column]
            for cut in cuts:
                threshold = float(cut)
                for operator in ("<=", ">="):
                    mask = (
                        values <= threshold
                        if operator == "<="
                        else values >= threshold
                    )
                    support = int(np.count_nonzero(mask))
                    if support < MIN_SUPPORT_ROWS or support == self.rows:
                        continue
                    candidates.append(
                        _Candidate(
                            column, name, operator, threshold, places, mask
                        )
                    )
        return candidates

    # -- the verdict -----------------------------------------------------

    def predict(self, row):
        value = _as_float(step2.guess(self.train, row))
        return 0.0 if value is None else float(value)

    def verdict_of(self, row):
        return GOOD if self.predict(row) >= GOOD_SCORE else POOR

    def _readings(self, row):
        """This batch's lab readings, aligned to ``self.names``."""
        readings = []
        for index in self.feature_indices:
            readings.append(
                _as_float(row[index]) if index < len(row) else None
            )
        return readings

    # -- the reason ------------------------------------------------------

    def _score(self, mask, target):
        """Pessimistic purity of a region, and its size."""
        support = int(np.count_nonzero(mask))
        if support == 0:
            return 0.0, 0, 0.0
        hits = int(np.count_nonzero(self.labels[mask] == target))
        return (
            _wilson_lower(hits, support),
            support,
            hits / float(support),
        )

    def rule(self, row):
        """Greedily grown, then pruned: the conditions behind this verdict."""
        if not self.candidates or self.rows == 0:
            return [], None

        target = self.predict(row) >= GOOD_SCORE
        readings = self._readings(row)

        # Only conditions this batch actually satisfies may enter a reason.
        pool = [
            candidate
            for candidate in self.candidates
            if candidate.holds_for(readings[candidate.column])
        ]
        if not pool:
            return [], None

        floor = max(MIN_SUPPORT_ROWS, int(self.rows * MIN_SUPPORT_SHARE))
        base = self.good_rate if target else 1.0 - self.good_rate

        mask = np.ones(self.rows, dtype=bool)
        chosen = []
        best_score, _, best_purity = self._score(mask, target)

        while len(chosen) < MAX_CONDITIONS and best_purity < TARGET_PURITY:
            used = {candidate.column for candidate in chosen}
            winner = None
            winner_score = best_score
            winner_purity = best_purity
            winner_mask = mask
            for candidate in pool:
                combined = mask & candidate.mask
                support = int(np.count_nonzero(combined))
                if support < floor:
                    continue
                score, _, purity = self._score(combined, target)
                # A reading already used may only be tightened on the other
                # side; the greedy step handles that naturally, but a second
                # condition has to earn its place like any other.
                if score > winner_score + EPS or (
                    candidate.column in used and score > winner_score - EPS
                    and purity > winner_purity + EPS
                ):
                    winner = candidate
                    winner_score = score
                    winner_purity = purity
                    winner_mask = combined
            if winner is None:
                break
            chosen.append(winner)
            mask = winner_mask
            best_score, best_purity = winner_score, winner_purity

        if not chosen:
            return [], None

        # Prune: anything the rule no longer needs is noise in the reason.
        kept = list(chosen)
        improved = True
        while improved and len(kept) > 1:
            improved = False
            for position in range(len(kept)):
                trial = kept[:position] + kept[position + 1 :]
                trial_mask = np.ones(self.rows, dtype=bool)
                for candidate in trial:
                    trial_mask = trial_mask & candidate.mask
                support = int(np.count_nonzero(trial_mask))
                if support < floor:
                    continue
                _, _, purity = self._score(trial_mask, target)
                if purity >= min(best_purity, TARGET_PURITY) - EPS:
                    kept = trial
                    mask = trial_mask
                    best_purity = purity
                    improved = True
                    break

        _, support, purity = self._score(mask, target)
        if purity + EPS < base + MIN_LIFT:
            # The region is no better than the cellar at large: we have not
            # found a reason, only a description.  Fall back to the single
            # strongest condition rather than dressing this up.
            best = None
            best_rank = -1.0
            for candidate in pool:
                combined = np.ones(self.rows, dtype=bool) & candidate.mask
                if int(np.count_nonzero(combined)) < floor:
                    continue
                rank, _, _ = self._score(combined, target)
                if rank > best_rank:
                    best, best_rank = candidate, rank
            if best is None:
                return [], None
            kept = [best]
            mask = best.mask
            _, support, purity = self._score(mask, target)

        evidence = self._evidence(mask, target, support, purity)
        return self._conditions(kept, readings), evidence

    def _conditions(self, kept, readings):
        """Conditions as the winemaker reads them: name, operator, number.

        Reported at the column's own precision and relaxed in the batch's
        favour, so every condition returned is true of this batch.  Sorted by
        column so two batches' reasons line up side by side.
        """
        conditions = []
        for candidate in sorted(kept, key=lambda c: (c.column, c.operator)):
            value = readings[candidate.column]
            bound = _round_bound(
                candidate.threshold, candidate.places, candidate.operator, value
            )
            conditions.append((candidate.name, candidate.operator, bound))
        return conditions

    def _evidence(self, mask, target, support, purity):
        """What the past batches in this region actually did, for the sentence."""
        scored = mask & np.isfinite(self.truth)
        measured = self.truth[scored]
        if measured.size:
            agreeing = (
                measured >= GOOD_SCORE if target else measured < GOOD_SCORE
            )
            panel_share = float(np.mean(agreeing))
            typical = float(np.median(measured))
        else:
            panel_share = None
            typical = None
        return {
            "verdict": GOOD if target else POOR,
            "matching_batches": support,
            "share_same_verdict": purity,
            "scored_batches": int(measured.size),
            "share_panel_agrees": panel_share,
            "typical_score": typical,
        }


_CACHE = {}


def _explainer_for(train):
    key = step2._train_key(train)
    explainer = _CACHE.get(key)
    if explainer is None:
        explainer = _Explainer(train)
        _CACHE.clear()  # only ever one split in flight; keep memory flat
        _CACHE[key] = explainer
    return explainer


def verdict(train, row):
    """``'good'`` if this batch's predicted Quality+ is 6 or better, else ``'poor'``.

    The same estimate ``guess`` would give and the same line ``worth`` draws,
    so the winemaker never hears two different answers about one batch.
    """
    try:
        return _explainer_for(train).verdict_of(row)
    except Exception:
        # An unreadable sheet is not a premium batch; the cautious answer is
        # also the honest one.
        return POOR


def why(train, row):
    """Conditions that hold for this batch and explain its verdict.

    Every condition is true of ``row``, and the past batches satisfying all of
    them mostly carry ``row``'s verdict (see the module docstring for how the
    rule is grown, scored and pruned).  Conditions are ``(column name,
    operator, number)`` with the operator one of ``'<'``, ``'<='``, ``'>'``,
    ``'>='``, the column name exactly as it appears in the header, and the
    number at the precision that column is recorded in.  Only lab readings are
    ever named -- a goal column would be reading one answer off another.
    """
    try:
        conditions, _ = _explainer_for(train).rule(row)
        return conditions
    except Exception:
        return []


def explain(train, row):
    """The verdict and its reason, in one or two sentences for the cellar.

    Written to be said out loud: what we called the batch, which readings put
    it there, and how many of our own past batches in that range agree -- the
    last part being what makes the reason defensible to a buyer rather than
    merely confident.
    """
    try:
        explainer = _explainer_for(train)
        call = explainer.verdict_of(row)
        score = explainer.predict(row)
        conditions, evidence = explainer.rule(row)
    except Exception:
        return "We could not read this batch's lab sheet well enough to judge it."

    label = "premium" if call == GOOD else "poor"
    opening = (
        f"We rated this batch {label} (predicted score {score:.1f} "
        f"against our 6-point line)"
    )

    if not conditions:
        return (
            opening
            + ", but its readings are too close to the middle of the cellar for "
            "us to point at any one of them as the reason."
        )

    phrases = []
    for name, operator, bound in conditions:
        word = {
            "<": "below",
            "<=": "at or below",
            ">": "above",
            ">=": "at or above",
        }[operator]
        phrases.append(f"its {_pretty_name(name)} is {word} {bound:g}")

    if len(phrases) == 1:
        because = phrases[0]
    else:
        because = ", ".join(phrases[:-1]) + " and " + phrases[-1]

    sentence = f"{opening} because {because}."

    if evidence and evidence.get("matching_batches"):
        count = evidence["matching_batches"]
        share = evidence.get("share_panel_agrees")
        if share is None:
            share = evidence.get("share_same_verdict", 0.0)
            tail = (
                f" Of the {count} past batches in that range, "
                f"{share * 100:.0f}% came out {label} as well."
            )
        else:
            direction = "6 or better" if call == GOOD else "below 6"
            typical = evidence.get("typical_score")
            middle = (
                f", typically {typical:g}" if typical is not None else ""
            )
            tail = (
                f" Of the {evidence['scored_batches']} past batches in that "
                f"range, {share * 100:.0f}% were scored {direction} by the "
                f"panel{middle}."
            )
        sentence += tail

    return sentence


def report(train, row):
    """Plain-language note behind one explanation.

    Not required by the cellar, but it is what the winemaker will ask next:
    the verdict, the predicted score, the conditions, and the past batches the
    reason rests on.
    """
    explainer = _explainer_for(train)
    conditions, evidence = explainer.rule(row)
    note = {
        "verdict": explainer.verdict_of(row),
        "predicted_score": explainer.predict(row),
        "conditions": conditions,
        "sentence": explain(train, row),
        "good_score_line": GOOD_SCORE,
        "cellar_good_rate": explainer.good_rate,
    }
    if evidence:
        note["evidence"] = evidence
    return note
