"""Step 8: counter-factual advice for the winemaker's assistant.

The cellar's last request, and the only one that asks the assistant to change
the wine rather than to describe it:

* "This batch is heading for a poor score.  What's the smallest change to its
  chemistry that would lift it?"  -> ``fix(train, row)``
* "If we can only adjust sulphates and acidity, how should we change them to
  move this batch up a grade?"  -> ``fix(train, row, only=[...])``

The answer is a dict of lab-reading column names to new values: the cellar
changes those readings to those numbers and leaves everything else alone.

What "lift it" means
--------------------
Up a grade, on the panel's own whole-point scale, with step 4's line as the
floor: a batch predicted 5.2 has to reach 6, a batch predicted 6.3 has to
reach 7.  The target is therefore

    max(floor(prediction) + 1, GOOD_SCORE)

so the advice is always a real promotion the winemaker can check against a
panel sheet, never a tenth of a point of model wobble.  The predictions are
step 2's, which is what makes this step consistent with the rest of the
assistant: ``fix`` only ever claims a lift that ``guess`` -- and therefore
``worth``, ``verdict`` and ``explain`` -- would agree with afterwards.

What "smallest change" means
----------------------------
Smallest in the cellar's units, not the model's.  Each reading is measured in
units of its own spread across the train batches (its median absolute
deviation, so one odd barrel does not shrink everything else), and a proposal
costs

    sum of |change| in those units  +  a per-reading charge

The per-reading charge is what keeps the advice actionable: adding half a
point of sulphates *and* nudging four other readings is not a smaller change
than adding half a point of sulphates, whatever the arithmetic says.  So the
search prefers one dial to two, and two to three, and stops as soon as the
target is reached.

Two further rules, both of them about not giving advice the cellar cannot or
should not take:

* **Stay inside the cellar.**  A proposed reading never leaves the range the
  train batches actually cover (trimmed to the 1st-99th percentile), because
  a forest asked about alcohol at 25% is extrapolating, and the advice would
  be fiction.  Proposals also have to land in a part of the cellar that is
  not empty -- at least a few real past batches nearby -- so the predicted
  lift rests on wine that exists.
* **Respect the dials.**  Density and pH are consequences of the rest of the
  chemistry rather than things the cellar sets directly, so they are not
  proposed unless the winemaker explicitly asks for them by name in ``only``.
  Goal columns are never proposed at all: telling the winemaker to raise
  Quality+ to lift Quality+ is not advice, and lowering ``Alcohol-`` is
  another goal, not a lever.

How the search runs
-------------------
Three passes, cheapest first, stopping at the first one that reaches the
target:

1. **One dial.**  For every adjustable reading, a grid of candidate values
   spanning the cellar's range: one vectorised forest call scores them all.
   The cheapest value that reaches the target wins; if none does, we keep the
   best single move for the next pass.
2. **Two dials.**  The most promising readings from pass 1 (ranked by the
   lift their best single move achieved, so this is guided rather than
   blind), paired up on a coarser grid.  Again one vectorised call.
3. **Coordinate descent from the best proposal so far.**  Dials are adjusted
   one at a time, cheapest improvement first, until the target is reached or
   nothing helps.  This is what rescues the batches where no pair is enough.

Finally the proposal is **trimmed**: every reading is pulled back towards its
original value as far as it can go while the target still holds, and any
reading whose change has become negligible is dropped.  The returned numbers
are rounded to the precision the column is actually recorded in, and the
rounded proposal is re-checked, so what the cellar is told to do is what was
verified to work.

If nothing within the cellar's range reaches a full grade, the assistant
returns the best lift it found rather than nothing -- a batch that can only be
moved from 4.9 to 5.6 is still worth telling the winemaker about -- and an
empty dict only when no change helped at all.

Cost: ``fix`` is called about 50 times with the same train rows.  The step 2
model is fitted once (reused from step 2's own cache) and every pass scores a
whole batch of candidate rows in a single ``predict`` call, so one ``fix`` is
a handful of forest calls on a few hundred rows: tens of milliseconds.  All
the per-train groundwork -- spreads, ranges, precisions, and a scaled copy of
the train sheet for the neighbour check -- is cached on the identity and shape
of the train object.  A whole split is a couple of seconds, far inside the
90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

import step1
import step2

# The line the winemaker drew in step 4, and the grade scale the panel uses.
GOOD_SCORE = 6.0
GRADE = 1.0

# Readings the cellar does not set directly: they follow from the others.  We
# will still move them if the winemaker names them in ``only``.
DERIVED_READINGS = ("density", "ph")

# Candidate values per reading, per pass.  Pass 1 can afford a fine grid; the
# pairs pass is quadratic in this number, so it gets a coarse one.
SINGLE_GRID = 25
PAIR_GRID = 9
DESCENT_GRID = 17

# How many readings go into the pairs pass, best single move first.
PAIR_CANDIDATES = 6

# Rounds of coordinate descent, and how many dials it may end up using.
DESCENT_ROUNDS = 6
MAX_DIALS = 4

# Proposals stay inside the cellar: the central 98% of each train column.
RANGE_LOW = 1.0
RANGE_HIGH = 99.0

# A proposal has to have real wine near it.  Nearest-neighbour distance in
# spread units, over the readings that were actually changed.
MAX_NEIGHBOUR_DISTANCE = 3.0
NEIGHBOURS_REQUIRED = 3

# The per-reading charge, in spread units: touching a second dial has to be
# worth about a third of a spread of movement on the first.
DIAL_CHARGE = 0.35

# A change smaller than this (in spread units) is not advice, it is noise.
MIN_MOVE = 0.02

EPS = 1e-12


def _header(rows):
    return step1._header(rows)


def _data_rows(rows):
    return step1._data_rows(rows)


def _as_float(value):
    return step1._as_float(value)


def _plain(name):
    """Header spelling reduced to a comparable key: ``Alcohol-`` -> ``alcohol``."""
    clean = str(name).strip().rstrip(
        step1.MAXIMIZE_SUFFIX + step1.MINIMIZE_SUFFIX
    ).strip()
    return clean.replace(" ", "").replace("_", "").lower()


def _decimals(values):
    """How many decimal places this column is actually recorded in.

    Chlorides are recorded to three places and alcohol to one; advising
    ``0.6400000000000001`` would make a sound recommendation look careless.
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


def _spread(values):
    """Scale of one reading, by median absolute deviation.

    Used as the unit a change is measured in, so "smallest change" means the
    same thing for chlorides (tiny numbers) as for total SO2 (large ones).
    The median absolute deviation ignores the few freak barrels that would
    otherwise inflate the unit and make every piece of advice look small.
    """
    finite = values[np.isfinite(values)]
    if finite.size < 3:
        return 1.0
    middle = float(np.median(finite))
    spread = 1.4826 * float(np.median(np.abs(finite - middle)))
    if spread <= EPS:
        spread = float(np.std(finite))
    if spread <= EPS:
        spread = abs(middle) * 0.01
    return spread if spread > EPS else 1.0


class _Advisor:
    """Everything ``fix`` needs from one set of train rows, computed once."""

    def __init__(self, train):
        header = _header(train)
        data = _data_rows(train)
        self.train = train
        self.header = header

        self.target_index = step2._target_index(header)
        # Step 2's rule, and the rule that keeps the advice honest: a goal
        # column is never a lever.
        self.feature_indices = [
            index
            for index in step2._feature_indices(header, self.target_index)
            if not step2._is_goal(header[index]) and index != self.target_index
        ]
        self.names = [str(header[index]) for index in self.feature_indices]
        self.keys = [_plain(name) for name in self.names]
        self.width = len(self.feature_indices)

        # The estimator's own feature order, which is what predict() wants.
        self.model = step2._model_for(train)
        self.model_indices = list(self.model.feature_indices)
        # Where each of our levers sits in the model's feature vector.
        self.slot = {}
        for position, index in enumerate(self.feature_indices):
            try:
                self.slot[position] = self.model_indices.index(index)
            except ValueError:
                self.slot[position] = None

        self.X = step2._design_matrix(data, self.feature_indices)
        if self.X.size:
            self.X = step2._fill(self.X, step2._column_medians(self.X))

        self.spreads = np.array(
            [
                _spread(self.X[:, c]) if self.X.size else 1.0
                for c in range(self.width)
            ],
            dtype=float,
        )
        self.places = [
            _decimals(self.X[:, c]) if self.X.size else 3
            for c in range(self.width)
        ]
        if self.X.size:
            self.lows = np.percentile(self.X, RANGE_LOW, axis=0)
            self.highs = np.percentile(self.X, RANGE_HIGH, axis=0)
        else:
            self.lows = np.zeros(self.width, dtype=float)
            self.highs = np.zeros(self.width, dtype=float)
        # Scaled train sheet, for asking whether a proposal has real wine
        # anywhere near it.
        self.scaled = (
            self.X / self.spreads[None, :] if self.X.size else self.X
        )

        self.derived = {
            position
            for position, key in enumerate(self.keys)
            if key in DERIVED_READINGS
        }

    # -- predicting -------------------------------------------------------

    def _model_matrix(self, variants, base_row):
        """Candidate rows as the step 2 estimator's own feature matrix.

        ``variants`` holds our levers; any model feature we do not control
        (there should be none, but a renamed header could produce one) keeps
        the batch's own reading.
        """
        count = variants.shape[0]
        matrix = step2._design_matrix([base_row] * count, self.model_indices)
        matrix = step2._fill(matrix, self.model.medians)
        for position in range(self.width):
            slot = self.slot.get(position)
            if slot is not None:
                matrix[:, slot] = variants[:, position]
        return matrix

    def predict(self, variants, base_row):
        """Predicted Quality+ for a whole batch of candidate chemistries."""
        if variants.size == 0:
            return np.zeros(0, dtype=float)
        if self.model.estimator is None or not self.model_indices:
            return np.full(variants.shape[0], self.model.fallback, dtype=float)
        try:
            values = np.asarray(
                self.model.estimator.predict(
                    self._model_matrix(variants, base_row)
                ),
                dtype=float,
            )
        except Exception:
            return np.full(variants.shape[0], self.model.fallback, dtype=float)
        return np.nan_to_num(values, nan=self.model.fallback)

    def predict_one(self, vector, base_row):
        return float(self.predict(vector.reshape(1, -1), base_row)[0])

    # -- what a proposal costs -------------------------------------------

    def cost(self, vector, origin):
        """Size of a change: movement in spread units, plus a per-dial charge."""
        delta = np.abs(vector - origin) / self.spreads
        touched = delta > MIN_MOVE
        return float(delta[touched].sum() + DIAL_CHARGE * np.count_nonzero(touched))

    def plausible(self, vector, origin):
        """Is there real wine near this proposal, in the readings we changed?

        Only the changed readings are compared: a batch that is unusual in
        ways we are not touching should still get advice, but a *combination*
        we invented -- high sulphates with low acidity, say, when the cellar
        has never made such a wine -- should not be recommended.
        """
        if not self.scaled.size:
            return True
        moved = np.abs(vector - origin) / self.spreads > MIN_MOVE
        if not moved.any():
            return True
        reference = self.scaled[:, moved]
        point = (vector / self.spreads)[moved]
        distances = np.linalg.norm(reference - point[None, :], axis=1)
        if distances.size == 0:
            return True
        near = int(np.count_nonzero(distances <= MAX_NEIGHBOUR_DISTANCE))
        if near >= NEIGHBOURS_REQUIRED:
            return True
        # Fall back on the nearest few: a sparse corner of the cellar is
        # acceptable, an empty one is not.
        count = min(NEIGHBOURS_REQUIRED, distances.size)
        nearest = np.partition(distances, count - 1)[:count]
        return bool(float(np.mean(nearest)) <= MAX_NEIGHBOUR_DISTANCE)

    # -- the levers -------------------------------------------------------

    def dials(self, only):
        """Which readings we are allowed to change, as positions in ``names``.

        ``only`` is matched generously -- exact header, header without its
        goal suffix, spacing and case ignored, and a substring match so
        "acidity" names both acidity readings, which is what the winemaker
        means by it.  A goal column named in ``only`` is refused: it is not a
        lever, whoever asks.
        """
        if only is None:
            return [p for p in range(self.width) if p not in self.derived]

        try:
            requested = list(only)
        except TypeError:
            requested = [only]

        chosen = []
        for request in requested:
            key = _plain(request)
            if not key:
                continue
            hits = [p for p, k in enumerate(self.keys) if k == key]
            if not hits:
                hits = [p for p, k in enumerate(self.keys) if key in k or k in key]
            for position in hits:
                if position not in chosen:
                    chosen.append(position)
        # Named explicitly, so a derived reading is fair game here; the
        # winemaker knows their own cellar.
        return chosen

    def grid(self, position, value, count):
        """Candidate values for one reading: the cellar's range, plus its own.

        The batch's current reading is always included so "leave this one
        alone" stays available inside a combined search, and the grid is
        clipped to the part of the cellar the train batches cover.
        """
        low = float(self.lows[position])
        high = float(self.highs[position])
        if not math.isfinite(low) or not math.isfinite(high) or high - low <= EPS:
            return np.array([value], dtype=float)
        start = min(low, value)
        stop = max(high, value)
        points = np.linspace(start, stop, max(3, int(count)))
        points = np.clip(points, min(low, value), max(high, value))
        return np.unique(np.append(points, value))


_CACHE = {}


def _advisor_for(train):
    key = step2._train_key(train)
    advisor = _CACHE.get(key)
    if advisor is None:
        advisor = _Advisor(train)
        _CACHE.clear()  # only ever one split in flight; keep memory flat
        _CACHE[key] = advisor
    return advisor


def _origin(advisor, row):
    """The batch's own readings as a vector, missing ones read as typical."""
    matrix = step2._design_matrix([row], advisor.feature_indices)
    if advisor.X.size:
        matrix = step2._fill(matrix, step2._column_medians(advisor.X))
    else:
        matrix = np.nan_to_num(matrix, nan=0.0)
    return matrix[0]


def _target_score(current):
    """Up a grade, and at least over the line the winemaker drew."""
    return max(math.floor(current + EPS) + GRADE, GOOD_SCORE)


class _Best:
    """The best proposal found so far: reaching the target beats being cheap."""

    def __init__(self, origin, score):
        self.origin = origin
        self.vector = None
        self.score = score
        self.cost = math.inf
        self.reached = False

    def offer(self, vector, score, cost, target):
        reached = score >= target - EPS
        if self.reached and not reached:
            return False
        if reached and not self.reached:
            self.vector, self.score, self.cost, self.reached = (
                np.array(vector, copy=True), score, cost, True
            )
            return True
        if reached:
            # Both reach the target: the smaller change wins.
            if cost < self.cost - EPS:
                self.vector, self.score, self.cost = (
                    np.array(vector, copy=True), score, cost
                )
                return True
            return False
        # Neither reaches it: keep whatever lifts the batch furthest, and
        # among equals the cheaper one.
        if score > self.score + EPS or (
            score > self.score - EPS and cost < self.cost - EPS
        ):
            self.vector, self.score, self.cost = (
                np.array(vector, copy=True), score, cost
            )
            return True
        return False


def _single_pass(advisor, row, origin, dials, target, best):
    """One dial at a time: the cheapest value of each reading that lifts most.

    Returns the per-dial best lift, which guides the pairs pass.
    """
    lifts = {}
    for position in dials:
        values = advisor.grid(position, float(origin[position]), SINGLE_GRID)
        if values.size <= 1:
            continue
        variants = np.repeat(origin[None, :], values.size, axis=0)
        variants[:, position] = values
        scores = advisor.predict(variants, row)
        order = np.argsort(-scores, kind="stable")
        lifts[position] = float(scores[order[0]])
        # Prefer a value that reaches the target cheaply; failing that, the
        # strongest lift.  Checking plausibility only for the few candidates
        # we would actually recommend keeps this cheap.
        reaching = [i for i in range(values.size) if scores[i] >= target - EPS]
        if reaching:
            reaching.sort(key=lambda i: advisor.cost(variants[i], origin))
            for i in reaching[:4]:
                if advisor.plausible(variants[i], origin):
                    best.offer(
                        variants[i],
                        float(scores[i]),
                        advisor.cost(variants[i], origin),
                        target,
                    )
                    break
        else:
            for i in order[:4]:
                if advisor.plausible(variants[i], origin):
                    best.offer(
                        variants[i],
                        float(scores[i]),
                        advisor.cost(variants[i], origin),
                        target,
                    )
                    break
    return lifts


def _pair_pass(advisor, row, origin, dials, target, best, lifts):
    """Two dials together, over the readings that looked most promising alone."""
    ranked = sorted(dials, key=lambda p: -lifts.get(p, -math.inf))
    ranked = ranked[:PAIR_CANDIDATES]
    for a_position in range(len(ranked)):
        for b_position in range(a_position + 1, len(ranked)):
            first, second = ranked[a_position], ranked[b_position]
            first_values = advisor.grid(
                first, float(origin[first]), PAIR_GRID
            )
            second_values = advisor.grid(
                second, float(origin[second]), PAIR_GRID
            )
            if first_values.size <= 1 and second_values.size <= 1:
                continue
            mesh_a, mesh_b = np.meshgrid(first_values, second_values, indexing="ij")
            flat_a, flat_b = mesh_a.ravel(), mesh_b.ravel()
            variants = np.repeat(origin[None, :], flat_a.size, axis=0)
            variants[:, first] = flat_a
            variants[:, second] = flat_b
            scores = advisor.predict(variants, row)
            reaching = np.nonzero(scores >= target - EPS)[0]
            if reaching.size:
                costs = [
                    (advisor.cost(variants[i], origin), int(i)) for i in reaching
                ]
                costs.sort()
                for _, i in costs[:4]:
                    if advisor.plausible(variants[i], origin):
                        best.offer(
                            variants[i],
                            float(scores[i]),
                            advisor.cost(variants[i], origin),
                            target,
                        )
                        break
            else:
                order = np.argsort(-scores, kind="stable")[:4]
                for i in order:
                    if advisor.plausible(variants[i], origin):
                        best.offer(
                            variants[i],
                            float(scores[i]),
                            advisor.cost(variants[i], origin),
                            target,
                        )
                        break
        if best.reached:
            # A pair was enough; no need to explore wider pairs.
            break


def _descent_pass(advisor, row, origin, dials, target, best):
    """Coordinate descent from the best proposal: adjust one dial at a time.

    This is what rescues the batches no single reading or pair can lift.  Each
    round takes the single best improvement available, so the proposal grows
    one dial at a time and stops the moment the target is reached.
    """
    current = np.array(
        best.vector if best.vector is not None else origin, copy=True
    )
    current_score = (
        best.score if best.vector is not None
        else advisor.predict_one(origin, row)
    )

    for _ in range(DESCENT_ROUNDS):
        if current_score >= target - EPS:
            break
        touched = np.abs(current - origin) / advisor.spreads > MIN_MOVE
        winner = None
        winner_score = current_score
        winner_vector = None
        winner_cost = math.inf
        for position in dials:
            if (
                not touched[position]
                and int(np.count_nonzero(touched)) >= MAX_DIALS
            ):
                continue
            values = advisor.grid(position, float(origin[position]), DESCENT_GRID)
            if values.size <= 1:
                continue
            variants = np.repeat(current[None, :], values.size, axis=0)
            variants[:, position] = values
            scores = advisor.predict(variants, row)
            order = np.argsort(-scores, kind="stable")
            for i in order[:3]:
                score = float(scores[i])
                if score <= winner_score + EPS:
                    break
                if not advisor.plausible(variants[i], origin):
                    continue
                cost = advisor.cost(variants[i], origin)
                if score > winner_score + EPS or cost < winner_cost - EPS:
                    winner = position
                    winner_score = score
                    winner_vector = np.array(variants[i], copy=True)
                    winner_cost = cost
                break
        if winner is None:
            break
        current, current_score = winner_vector, winner_score
        best.offer(current, current_score, advisor.cost(current, origin), target)


def _trim(advisor, row, origin, vector, target, reached):
    """Pull every reading back towards its original value, as far as it goes.

    The search finds *a* proposal; this makes it the smallest one.  Readings
    are relaxed one at a time, largest change first, by bisection, and any
    reading left barely moved is dropped -- advice with four dials in it when
    two would do is advice the cellar will not follow.
    """
    current = np.array(vector, copy=True)
    floor = target if reached else advisor.predict_one(current, row) - EPS

    order = sorted(
        range(advisor.width),
        key=lambda p: -abs(current[p] - origin[p]) / advisor.spreads[p],
    )
    for position in order:
        gap = current[position] - origin[position]
        if abs(gap) / advisor.spreads[position] <= MIN_MOVE:
            current[position] = origin[position]
            continue
        # Can this reading go back to where it was entirely?
        trial = np.array(current, copy=True)
        trial[position] = origin[position]
        if advisor.predict_one(trial, row) >= floor - EPS and advisor.plausible(
            trial, origin
        ):
            current = trial
            continue
        # No: find how far back it can go.
        low, high = 0.0, 1.0  # share of the original move that is kept
        for _ in range(8):
            middle = (low + high) / 2.0
            trial = np.array(current, copy=True)
            trial[position] = origin[position] + gap * middle
            if advisor.predict_one(trial, row) >= floor - EPS and advisor.plausible(
                trial, origin
            ):
                high = middle
            else:
                low = middle
        trial = np.array(current, copy=True)
        trial[position] = origin[position] + gap * high
        if advisor.predict_one(trial, row) >= floor - EPS:
            current = trial
    return current


def _round_proposal(advisor, origin, vector, dials):
    """The changes, at the precision each column is recorded in.

    Only the readings we were allowed to touch, and only those that actually
    moved: a dict entry that repeats the batch's own number is not advice.
    """
    allowed = set(dials)
    proposal = {}
    for position in range(advisor.width):
        if position not in allowed:
            continue
        delta = abs(vector[position] - origin[position]) / advisor.spreads[position]
        if delta <= MIN_MOVE:
            continue
        places = advisor.places[position]
        value = round(float(vector[position]), places)
        if abs(value - float(origin[position])) <= EPS:
            continue
        proposal[advisor.names[position]] = value
    return proposal


def _apply(advisor, origin, proposal):
    """A proposal dict back as a full reading vector, for re-checking."""
    vector = np.array(origin, copy=True)
    lookup = {name: position for position, name in enumerate(advisor.names)}
    for name, value in proposal.items():
        position = lookup.get(name)
        if position is not None:
            vector[position] = float(value)
    return vector


def fix(train, row, only=None):
    """The smallest change to this batch's chemistry predicted to lift it.

    Returns ``{column name: new value}`` -- the readings to change and what to
    change them to, at the precision the lab records them in.  Everything not
    mentioned stays as it is.  "Lift" means up a grade on the panel's
    whole-point scale and at least over the winemaker's 6-point line, judged
    by the same step 2 estimator that ``guess`` and ``verdict`` use, so the
    advice and the verdict never disagree.  "Smallest" means least movement in
    units of each reading's own spread across past batches, with a charge per
    reading touched, so one dial is preferred to two.

    ``only`` restricts the advice to the named readings ("sulphates",
    "Volatileacidity", ...); goal columns are never proposed, and density and
    pH are left alone unless named, since the cellar does not set them
    directly.  If no change within the range of past batches reaches a full
    grade, the best lift found is returned rather than nothing; an empty dict
    means nothing helped.
    """
    try:
        advisor = _advisor_for(train)
    except Exception:
        return {}
    if advisor.width == 0:
        return {}

    try:
        batch = list(row)
        origin = _origin(advisor, batch)
        dials = advisor.dials(only)
        if not dials:
            return {}

        current = advisor.predict_one(origin, batch)
        target = _target_score(current)

        best = _Best(origin, current)
        lifts = _single_pass(advisor, batch, origin, dials, target, best)
        if not best.reached and len(dials) > 1:
            _pair_pass(advisor, batch, origin, dials, target, best, lifts)
        if not best.reached:
            _descent_pass(advisor, batch, origin, dials, target, best)

        if best.vector is None or best.score <= current + EPS:
            return {}

        trimmed = _trim(advisor, batch, origin, best.vector, target, best.reached)
        proposal = _round_proposal(advisor, origin, trimmed, dials)
        if not proposal:
            return {}

        # Rounding can cost a hair of the lift; check what we are actually
        # about to recommend, and fall back to the untrimmed proposal if the
        # rounded one no longer helps.
        rounded = _apply(advisor, origin, proposal)
        if advisor.predict_one(rounded, batch) <= current + EPS:
            fallback = _round_proposal(advisor, origin, best.vector, dials)
            if fallback and advisor.predict_one(
                _apply(advisor, origin, fallback), batch
            ) > current + EPS:
                return fallback
            return {}
        return proposal
    except Exception:
        # Advice we cannot stand behind is worse than no advice.
        return {}


def report(train, row, only=None):
    """Plain-language note behind one piece of advice.

    Not required by the cellar, but it is what the winemaker will ask next:
    what the batch scores now, what it would score after the change, what the
    change actually is in the lab's own units, and whether it clears a full
    grade or only moves the batch part of the way.
    """
    advisor = _advisor_for(train)
    batch = list(row)
    origin = _origin(advisor, batch)
    current = advisor.predict_one(origin, batch)
    target = _target_score(current)
    proposal = fix(train, batch, only)

    note = {
        "predicted_now": current,
        "target_score": target,
        "changes": proposal,
        "good_score_line": GOOD_SCORE,
    }
    if not proposal:
        note["predicted_after"] = current
        note["reaches_target"] = False
        note["moves"] = {}
        return note

    after = advisor.predict_one(_apply(advisor, origin, proposal), batch)
    lookup = {name: position for position, name in enumerate(advisor.names)}
    note["predicted_after"] = after
    note["reaches_target"] = bool(after >= target - EPS)
    note["moves"] = {
        name: {
            "from": round(float(origin[lookup[name]]), advisor.places[lookup[name]]),
            "to": value,
            "in_spreads": round(
                float(
                    (value - origin[lookup[name]]) / advisor.spreads[lookup[name]]
                ),
                2,
            ),
        }
        for name, value in proposal.items()
        if name in lookup
    }
    note["dials_used"] = len(note["moves"])
    return note
