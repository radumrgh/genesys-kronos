"""Farkas Minds: a mind is a ledger of sentences and its weights are the multipliers.

A sentence removes possible minds from its listener: |sum_j a_j f(x_j) - b| <= eps.
Each listener compiles it into its own body and projects its weights onto what the
sentence allows (Hildreth's dual coordinate ascent). The dual objective, called
tension here, can never exceed R^2/2 while some mind of size R satisfies everything
heard. Above that bound the multipliers prove that the sentences cannot all be true.
"""

from __future__ import annotations

import numpy as np

from kronos_lab.experiments.farkas.world import FEATURES, Sentences, join

SWEEPS = 150
LEAP_EVERY = 8  # sweeps between exact steps
LEAP = 10.0  # about R^2 / 2: with more tension than this, an exact step is not trusted
STOP = 3.0  # keep looking for a proof until tension is this many times the bound
TINY = 1e-9  # 'x beats x' has no direction to push in
MARGIN = 1.3  # a quote must keep this much tension, or it does not travel
RIPE = 1.5  # and is not spoken before tension has grown this far past the bound


class Body:
    """A private random feature map. Width and features differ between villagers."""

    def __init__(self, rng: np.random.Generator, width: int) -> None:
        self.width = 2 * (width // 2)
        self._directions = rng.normal(size=(width // 2, FEATURES))
        self._scale = 1.0 / np.sqrt(width // 2)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        angle = x @ self._directions.T
        return np.concatenate([np.cos(angle), np.sin(angle)], axis=1) * self._scale

    def compile(self, said: Sentences) -> np.ndarray:
        """One row per sentence: the direction in which it can push this brain."""
        n, terms, _ = said.x.shape
        features = self(said.x.reshape(n * terms, FEATURES)).reshape(n, terms, -1)
        return np.einsum("nt,ntd->nd", said.a, features)


def tension_of(gradient: np.ndarray, target: np.ndarray, eps: np.ndarray, lam: np.ndarray) -> float:
    return float(lam @ target - eps @ np.abs(lam) - 0.5 * lam @ gradient)


def exact_step(
    gram: np.ndarray, target: np.ndarray, eps: np.ndarray, lam: np.ndarray, limit: float
) -> np.ndarray | None:
    """Solve exactly for the sentences now at work, retiring those that go quiet.

    Tension only rises along the way, unless the system is singular, as it is when two
    sentences share a place. Returns None if tension would fall or explode.
    """
    before = tension_of(gram @ lam, target, eps, lam)
    lam = lam.copy()
    for _ in range(len(lam)):
        work = np.flatnonzero(lam)
        if not len(work):
            return None
        now, side = lam[work], np.sign(lam[work])
        try:
            exact = np.linalg.solve(gram[np.ix_(work, work)], target[work] - eps[work] * side)
        except np.linalg.LinAlgError:
            return None
        crossing = exact * side <= 0
        if not crossing.any():
            lam[work] = exact
            return lam if before <= tension_of(gram @ lam, target, eps, lam) <= limit else None
        share = np.where(crossing, now / np.where(crossing, now - exact, 1.0), np.inf)
        first = int(share.argmin())
        lam[work] = now + share[first] * (exact - now)
        lam[work[first]] = 0.0
    return None


def project(
    gram: np.ndarray, target: np.ndarray, eps: np.ndarray, lam: np.ndarray, sweeps: int,
    stop: float | None = None, tolerance: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """Dual coordinate ascent. Sentences that already fit are never touched.

    Every few sweeps an exact step on the working sentences saves the slow tail. It
    is refused when it would explode, as it does when the sentences contradict.
    """
    lam = lam.copy()
    size = np.maximum(gram.diagonal(), TINY)
    pull, slack, root = 1.0 / size, eps / size, np.sqrt(size)
    gradient = gram @ lam
    aim, pull_of, slack_of = target.tolist(), pull.tolist(), slack.tolist()
    consistent = True  # until an exact step explodes
    for sweep in range(1, sweeps + 1):
        if consistent and sweep % LEAP_EVERY == 0:
            leap = exact_step(gram, target, eps, lam, LEAP)
            consistent = leap is not None
            if consistent:
                lam, gradient = leap, gram @ leap
        z = lam + (target - gradient) * pull
        wanted = np.sign(z) * np.maximum(np.abs(z) - slack, 0.0)
        moving = np.flatnonzero(np.abs(wanted - lam) * root > tolerance)
        if not len(moving):
            break
        for i in moving.tolist():
            now = lam.item(i)
            z_i = now + (aim[i] - gradient.item(i)) * pull_of[i]
            size_i = abs(z_i) - slack_of[i]
            new = 0.0 if size_i <= 0 else size_i if z_i > 0 else -size_i
            if new != now:
                lam[i] = new
                gradient += (new - now) * gram[i]
        if stop is not None and tension_of(gradient, target, eps, lam) > stop:
            break
    return lam, tension_of(gram @ lam, target, eps, lam)


class Ledger:
    """Attributed sentences, compiled into one body. Shared by minds and controls."""

    def __init__(self, body: Body, birth: np.ndarray | None = None) -> None:
        self.body = body
        self.birth = np.zeros(body.width) if birth is None else birth
        self.rows = np.zeros((0, body.width))
        self.gram = np.zeros((0, 0))
        self.said: Sentences | None = None
        self.held = np.zeros(0, bool)  # False once the author is banned

    def __len__(self) -> int:
        return len(self.held)

    def add(self, said: Sentences) -> None:
        """Write sentences down. A public sentence already held is not added twice."""
        if self.said is not None:
            said = said.take((said.uid < 0) | ~np.isin(said.uid, self.said.uid))
        if not len(said):
            return
        rows = self.body.compile(said)
        cross = rows @ self.rows.T
        self.gram = np.block([[self.gram, cross.T], [cross, rows @ rows.T]])
        self.rows = np.concatenate([self.rows, rows])
        self.said = said if self.said is None else join([self.said, said])
        self.held = np.concatenate([self.held, np.ones(len(rows), bool)])

    def forget(self, author: int) -> None:
        self.held &= self.said.author != author

    @property
    def target(self) -> np.ndarray:
        return self.said.b - self.rows @ self.birth


class Mind(Ledger):
    """The weights are never stored: they are compiled from ledger and multipliers."""

    def __init__(self, body: Body, birth: np.ndarray | None = None) -> None:
        super().__init__(body, birth)
        self.multipliers = np.zeros(0)
        self.tension = 0.0

    def add(self, said: Sentences) -> None:
        super().add(said)
        grown = np.zeros(len(self))
        grown[: len(self.multipliers)] = self.multipliers
        self.multipliers = grown

    def hear(self, said: Sentences) -> None:
        """Take sentences in one at a time, one projection each."""
        first = len(self)
        self.add(said)
        for i in range(first, len(self)):
            size = max(self.gram[i, i], TINY)
            z = self.multipliers[i] + (self.target[i] - self.gram[i] @ self.multipliers) / size
            self.multipliers[i] = np.sign(z) * max(abs(z) - self.said.eps[i] / size, 0.0)
        self._measure()

    def ruminate(self, sweeps: int = SWEEPS, stop: float | None = None) -> None:
        """Go over the ledger again until everything fits, or tension passes stop."""
        held = np.flatnonzero(self.held)
        lam, self.tension = project(
            self.gram[np.ix_(held, held)], self.target[held], self.said.eps[held],
            self.multipliers[held], sweeps, stop,
        )
        self.multipliers[held] = lam

    def forget(self, author: int) -> None:
        super().forget(author)
        self.multipliers[~self.held] = 0.0
        self._measure()

    def _measure(self) -> None:
        self.tension = tension_of(
            self.gram @ self.multipliers, self.target, self.said.eps, self.multipliers
        )

    @property
    def weights(self) -> np.ndarray:
        return self.birth + self.multipliers @ self.rows

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.body(x) @ self.weights


def shrink_proof(mind: Mind, bound: float, margin: float = MARGIN) -> Sentences:
    """Drop the quietest quarter again and again while the proof keeps a margin."""
    index = np.flatnonzero(mind.held & (mind.multipliers != 0))
    lam = mind.multipliers[index]
    goal = min(margin * bound, bound + 0.5 * (mind.tension - bound))
    drop = 0.25
    while len(index) > 1:
        quiet = np.argsort(np.abs(lam))[: max(1, int(len(index) * drop))]
        kept = np.delete(np.arange(len(index)), quiet)
        rest = index[kept]
        lam_rest, tension = project(
            mind.gram[np.ix_(rest, rest)], mind.target[rest], mind.said.eps[rest],
            lam[kept], SWEEPS, STOP * bound,
        )
        if tension >= goal:
            index, lam = rest, lam_rest
        elif len(quiet) > 1:
            drop /= 2  # a quarter was too much: try a smaller bite before stopping
        else:
            break
    return mind.said.take(index)


def rederives(body: Body, quote: Sentences, bound: float, birth: np.ndarray | None = None) -> bool:
    """Recompile a quoted proof in another brain. The accuser is never trusted."""
    judge = Mind(body, birth)
    judge.add(quote)
    judge.ruminate(300, stop=1.001 * bound)
    return judge.tension > bound


class Juror:
    """Trial book-keeping shared by Farkas minds and the statistical control.

    The host ledger supplies settle() and suspicion(). The rules of a trial are the
    same for both, so that only the statistics behind them differ.
    """

    me: int

    def __init__(self, me: int) -> None:
        self.me = me
        self.checked: set[int] = set()
        self.banned: set[int] = set()

    def choose_check(self) -> int | None:
        open_to_check = self.held & (self.said.author != self.me)
        open_to_check[list(self.checked)] = False
        if not open_to_check.any():
            return None
        return int(np.where(open_to_check, self.suspicion(), -1.0).argmax())

    def record_check(self, index: int, measured: float, eps: float) -> None:
        """My own measurement is the only evidence that can convict an author."""
        self.checked.add(index)
        sentence = self.said.take(np.array([index]))
        if abs(measured - sentence.b[0]) > eps + sentence.eps[0]:
            author = int(sentence.author[0])
            self.banned.add(author)
            self.forget(author)
        self.add(Sentences(
            sentence.x, sentence.a, np.array([measured]), np.array([eps]),
            np.array([self.me]), np.array([-1]),
        ))
        self.settle()

    def not_banned(self, said: Sentences) -> Sentences:
        return said.take(~np.isin(said.author, list(self.banned)))


class FarkasMind(Juror, Mind):
    """A mind that opens a trial above its bound and closes it below.

    ``radius`` is the largest mind it believes possible, inherited from ancestors.
    With ``own_ratio`` it is estimated instead from what its own senses needed.
    """

    def __init__(
        self, body: Body, me: int, radius: float = np.inf, own_ratio: float | None = None,
        check: str = "residual", ripe: float = RIPE, margin: float = MARGIN,
        birth: np.ndarray | None = None,
    ) -> None:
        Mind.__init__(self, body, birth)
        Juror.__init__(self, me)
        self.radius = radius
        self.own_ratio = own_ratio
        self.check = check
        self.ripeness, self.margin = ripe, margin
        self._dice = np.random.default_rng([me, 7])

    @property
    def bound(self) -> float:
        return self.radius**2 / 2

    def own_need(self) -> float:
        """Size of the smallest mind that fits my own experience."""
        own = np.flatnonzero(self.said.author == self.me)
        _, tension = project(
            self.gram[np.ix_(own, own)], self.target[own], self.said.eps[own],
            np.zeros(len(own)), SWEEPS,
        )
        return float(np.sqrt(2 * max(tension, 1e-9)))

    def settle(self) -> None:
        if self.own_ratio is not None:
            self.radius = self.own_ratio * self.own_need()
        self.ruminate(stop=STOP * self.bound if np.isfinite(self.bound) else None)

    def alarmed(self) -> bool:
        return self.tension > self.bound

    def ripe(self) -> bool:
        return self.tension > self.ripeness * self.bound

    def quote(self) -> Sentences:
        return shrink_proof(self, self.bound, self.margin)

    def receive(self, quote: Sentences) -> bool:
        """Accept a proof only if my own brain derives it again."""
        if not rederives(self.body, quote, self.bound, self.birth):
            return False
        self.add(self.not_banned(quote))
        self.settle()
        return True

    def suspicion(self) -> np.ndarray:
        """How much I would like to go and measure each sentence again."""
        if self.check == "random":
            return self._dice.random(len(self))
        effort = np.abs(self.multipliers)
        if self.check == "multiplier":
            return effort
        excess = np.abs(self.gram @ self.multipliers - self.target) - self.said.eps
        excess = np.maximum(excess, 0.0)
        if self.check == "quote":  # residuals, but only of sentences doing work
            return np.where(effort > 0, 1.0 + excess, 0.0)
        return excess
