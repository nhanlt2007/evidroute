"""Local decisions for existing embeddings and measured model profiles."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from typing import Literal, Sequence

from . import _native
from .pairs import PairDecision, PairPlan, pin_pair, select_pair
from .passages import PassageIndex, Ranking, Span

__all__ = [
    "PairDecision",
    "PairPlan",
    "pin_pair",
    "select_pair",
    "PassageIndex",
    "Ranking",
    "Span",
    "Alignment",
    "ConformalGuard",
    "Decision",
    "Evidence",
    "prepare_queries",
    "GapFit",
    "Guard",
    "Offer",
    "Plan",
    "Reservation",
    "Selection",
    "calibrate_gap",
    "route",
    "select",
    "verify_quotes",
    "resolve_citations",
]


def _uint(name: str, n: int) -> int:
    if type(n) is not int or not 0 <= n < 2**64:
        raise ValueError(f"{name} must be a nonnegative 64-bit integer")
    return n


def _unit(x: float) -> float:
    if isinstance(x, bool) or not 0 <= x <= 1:
        raise ValueError("expected a finite value in [0, 1]")
    return float(x)


@dataclass(frozen=True, slots=True)
class Alignment:
    """Smaller residual is better. Cosine is signed. Nearest is a zero-based row."""

    residual: float
    cosine: float
    nearest: int

    def accepts(self, *, max_residual: float, min_cosine: float) -> bool:
        """Apply caller-calibrated cutoffs. Passing is not proof of factuality."""
        radius, threshold = _unit(max_residual), _unit(min_cosine)
        return self.residual <= radius and self.cosine >= threshold


def _view(data, ndim):
    if type(data) in (list, tuple):
        return None
    try:
        view = memoryview(data)
    except TypeError:
        return None
    if view.ndim != ndim:
        raise ValueError("wrong number of embedding dimensions")
    if (view.format, view.itemsize) in (("d", 8), ("f", 4)):
        return view
    return None


def prepare_queries(vectors) -> _native.QueryBatch:
    """Snapshot and normalize a fixed matrix for reuse against different corpora."""
    view = _view(vectors, 2)
    if (
        view is None
        or not 1 <= view.shape[0] <= 65536
        or not 1 <= view.shape[1] <= 8192
        or view.shape[0] * view.shape[1] > 8 * 1024 * 1024
    ):
        raise ValueError("expected a bounded native float matrix")
    return _native.QueryBatch(view.tobytes(), view.shape[1], view.itemsize)


class Evidence:
    """Fit an uncentered truncated SVD to normalized passage vectors once."""

    __slots__ = ("_space", "_dim")

    def __init__(
        self, vectors: Sequence[Sequence[float]], *, rank: int | None = None, rtol: float = 1e-6
    ):
        if not 1 <= len(vectors) <= 128:
            raise ValueError("expected 1 to 128 passages")
        k = len(vectors) if rank is None else _uint("rank", rank)
        view = _view(vectors, 2)
        if view is not None:
            if not 1 <= view.shape[0] <= 128:
                raise ValueError("expected 1 to 128 passages")
            self._dim = view.shape[1]
            if not 1 <= self._dim <= 8192:
                raise ValueError("expected 1 to 8192 columns")
            self._space = _native.Subspace.from_buffer(
                view.tobytes(), self._dim, view.itemsize, k, rtol
            )
            return
        d = len(vectors[0])
        if not 1 <= d <= 8192 or any(len(v) != d for v in vectors):
            raise ValueError("expected a rectangular matrix with 1 to 8192 columns")
        self._space = _native.Subspace(vectors, k, rtol)
        self._dim = d

    @property
    def rank(self) -> int:
        return self._space.rank

    @property
    def retained(self) -> float:
        """Fraction of squared singular values kept after truncation."""
        return self._space.retained

    def score(self, vector: Sequence[float]) -> Alignment:
        if len(vector) != self._dim:
            raise ValueError("query and evidence must use the same dimension")
        view = _view(vector, 1)
        if view is not None:
            if view.shape[0] != self._dim:
                raise ValueError("query and evidence must use the same dimension")
            return Alignment(*self._space.score_buffer(view.tobytes(), view.itemsize))
        return Alignment(*self._space.score(vector))

    def score_matrix(self, queries: _native.QueryBatch) -> memoryview:
        """Return read-only float64 triples for a prepared batch, without per-row tuples.

        Columns are residual, cosine and zero-based nearest index. All indices
        are below 128 and exactly representable. NumPy can view the result with asarray.
        """
        data = self._space.score_packed(queries)
        return memoryview(data).cast("d", shape=(len(data) // 24, 3))

    def score_batch(self, vectors) -> list[tuple[float, float, int]]:
        """Score a native float32/64 matrix. Return residual, cosine, row index in input order."""
        if isinstance(vectors, _native.QueryBatch):
            return self._space.score_prepared(vectors)
        view = _view(vectors, 2)
        if (
            view is None
            or view.shape[1] != self._dim
            or not 1 <= view.shape[0] <= 65536
            or view.nbytes > 64 * 1024 * 1024
        ):
            raise ValueError("expected 1..65536 native float rows up to 64 MiB")
        return self._space.score_batch(view.tobytes(), view.itemsize)


@dataclass(frozen=True, slots=True)
class Decision:
    state: Literal["Supported", "NoEvidence"]
    source: int | None
    p_value: float
    energy: float

    @property
    def abstain(self) -> bool:
        return self.state == "NoEvidence"


class ConformalGuard:
    """Fit once on unsupported alignments computed with the same retrieval policy."""

    __slots__ = ("_guard",)

    def __init__(self, unsupported: Sequence[Alignment], *, alpha: float = 0.05):
        if not 1 <= len(unsupported) <= 1_000_000:
            raise ValueError("invalid calibration size")
        self._guard = _native.NullGuard([(s.residual, s.cosine) for s in unsupported], alpha)

    @property
    def energy_floor(self) -> float:
        return self._guard.energy_floor

    def check(self, space: Evidence, query: Sequence[float]) -> Decision:
        s = space.score(query)
        ok, p, energy = self._guard.decide(s.residual, s.cosine)
        return Decision("Supported" if ok else "NoEvidence", s.nearest if ok else None, p, energy)


@dataclass(frozen=True, slots=True)
class Reservation:
    action: Literal["continue", "retry", "stop"]
    reason: str
    mean: float
    std: float
    reliability: float
    steps: int
    remaining: int


class Guard:
    """One instance per episode. Only 'continue' authorizes the proposed spend."""

    __slots__ = ("_tracker",)

    def __init__(
        self,
        *,
        budget: int,
        max_steps: int = 32,
        repeats: int = 3,
        max_retries: int = 1,
        process: float = 0.01,
        noise: float = 0.04,
        min_signal: float = 0.5,
        max_std: float = 0.4,
        min_reliability: float = 0.0,
    ):
        self._tracker = _native.Tracker(
            _unit(process),
            _unit(noise),
            _unit(min_signal),
            _unit(max_std),
            _unit(min_reliability),
            _uint("max_steps", max_steps),
            _uint("budget", budget),
            _uint("max_retries", max_retries),
            _uint("repeats", repeats),
        )

    def reserve(
        self, key: str, *, cost: int, signal: float | None, outcome: bool | None = None
    ) -> Reservation:
        """Supply a stable action/state key and optionally one new outcome from a previous call."""
        if not isinstance(key, str) or len(key) > 256:
            raise ValueError("expected a short string key")
        if outcome is not None and type(outcome) is not bool:
            raise ValueError("outcome must be bool or None")
        if signal is not None:
            signal = _unit(signal)
        return Reservation(*self._tracker.step(key, _uint("cost", cost), signal, outcome))


@dataclass(frozen=True, slots=True)
class Offer:
    """Caller-supplied per-request profile. Use one integer cost unit throughout."""

    cost: int
    latency_us: int
    quality: float

    def _encode(self) -> tuple[int, int, int]:
        return (
            _uint("cost", self.cost),
            _uint("latency_us", self.latency_us),
            round(_unit(self.quality) * 1_000_000),
        )


@dataclass(frozen=True, slots=True)
class Plan:
    choices: tuple[str, ...]
    cost: int
    expected_successes: float
    fractional_bound: float


def route(
    pairs: Sequence[tuple[Offer, Offer]],
    *,
    budget: int,
    deadline_us: int,
    min_quality: float = 0.0,
) -> Plan:
    """Select one of (small, large) per request, maximizing summed quality under a shared cap."""
    if not 1 <= len(pairs) <= 4096:
        raise ValueError("expected 1 to 4096 request pairs")
    rows = [(a._encode(), b._encode()) for a, b in pairs]
    flags, cost, utility, bound = _native.allocate(
        rows,
        _uint("budget", budget),
        _uint("deadline_us", deadline_us),
        round(_unit(min_quality) * 1_000_000),
    )
    return Plan(tuple("large" if x else "small" for x in flags), cost, utility / 1e6, bound / 1e6)


@dataclass(frozen=True, slots=True)
class Selection:
    indices: tuple[int, ...]
    tokens: int


def select(
    scores: Sequence[float], lengths: Sequence[int], *, gap: float, budget: int
) -> Selection:
    """Take a stable, descending prefix within gap of the best score and token budget."""
    _uint("budget", budget)
    if len(scores) != len(lengths) or not 1 <= len(scores) <= 4096:
        raise ValueError("expected 1 to 4096 aligned scores and lengths")
    counts = [_uint("tokens", n) for n in lengths]
    indices, used = _native.prune(scores, counts, gap, budget)
    return Selection(tuple(indices), used)


def verify_quotes(
    sources: Sequence[str],
    claims: Sequence[tuple[int, str]],
) -> tuple[str, ...] | None:
    """Require each proposed quote to match one complete trusted unit after NFC.

    Return original evidence in claim order or None for an empty/mismatched answer.
    Scope sources to authorized public units before calling this helper.
    """
    if isinstance(sources, (str, bytes)) or len(sources) > 4096 or len(claims) > 128:
        raise ValueError("invalid source or claim collection")
    if not len(claims):
        return None
    checked = []
    for claim in claims:
        if not isinstance(claim, (tuple, list)) or len(claim) != 2:
            return None
        i, quote = claim
        if type(i) is not int or not 0 <= i < len(sources):
            return None
        source = sources[i]
        if not isinstance(quote, str) or not isinstance(source, str):
            return None
        if max(len(quote), len(source)) > 16384 or not quote.strip():
            return None
        if unicodedata.normalize("NFC", quote) != unicodedata.normalize("NFC", source):
            return None
        checked.append(source)
    return tuple(checked)


@dataclass(frozen=True, slots=True)
class GapFit:
    gap: float
    hits: int
    misses: int


def calibrate_gap(
    examples: Sequence[tuple[Sequence[float], int | None]],
) -> GapFit:
    """Smallest gap retaining each observed gold hit, before enforcing a token cap.

    Each item contains a score list and its gold index. Use None if the
    retriever missed the labeled passage. Fit on calibration questions only.
    """
    hits = misses = 0
    gap = 0.0
    for scores, gold in examples:
        if not 1 <= len(scores) <= 4096:
            raise ValueError("expected 1 to 4096 candidate scores")
        values = [float(x) for x in scores]
        if not all(map(math.isfinite, values)):
            raise ValueError("non-finite score")
        if gold is None:
            misses += 1
            continue
        if type(gold) is not int or not 0 <= gold < len(values):
            raise ValueError("invalid gold index")
        gap = max(gap, max(values) - values[gold])
        hits += 1
    if not hits or not math.isfinite(gap):
        raise ValueError("no finite gap supported by calibration hits")
    return GapFit(gap, hits, misses)


def resolve_citations(sources: Sequence[str], indices: Sequence[int]) -> tuple[str, ...] | None:
    """Resolve a model's JSON array of IDs against the exact, authorized prompt order.

    Reject the entire response on duplicates, invalid indices or empty units.
    Return only source text. Callers remain responsible for relevance and authorization.
    """
    if not isinstance(indices, (list, tuple)) or not 1 <= len(indices) <= 128:
        return None
    if isinstance(sources, (str, bytes)) or not 1 <= len(sources) <= 4096:
        return None
    used = set()
    result = []
    for i in indices:
        if type(i) is not int or not 0 <= i < len(sources) or i in used:
            return None
        source = sources[i]
        if not isinstance(source, str) or len(source) > 16384 or not source.strip():
            return None
        used.add(i)
        result.append(source)
    return tuple(result)
