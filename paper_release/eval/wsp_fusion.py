"""Deterministic, reference-free decoding for frozen ASR streams."""
from __future__ import annotations

from difflib import SequenceMatcher
from statistics import fmean


def check_budget(sources):
    """Count all distinct parameters per stream, including selectively invoked ones."""
    total = sum(s["parameters"] for s in sources)
    if not 1 <= len(sources) <= 3 or any(s["parameters"] <= 0 for s in sources) or total > 5_000_000_000:
        raise ValueError(f"Invalid ensemble parameter count: {total}")
    if any(s["stream"].startswith("oruk") for s in sources):
        raise ValueError("Oruk Fourier is noncommercial; excluded from release recipes")
    return total


def needs_help(primary, threshold):
    text, costs = primary
    return not text or not costs or max(costs) >= threshold


def _keys(words):
    return ["".join(c for c in word.casefold() if c.isalnum()) or word for word in words]


def _cost(costs, start, end):
    # Include the next word: the first token after a deletion is where the
    # decoder made its decision to skip the missing word.
    region = costs[start:end + 1]
    return max(region, default=0.0) + 0.25 * fmean(costs)


def combine(primary, secondary, margin, witness=None):
    """Replace only disagreements backed by higher word confidence or consensus."""
    text, costs = primary
    other, other_costs = secondary
    if not text.strip():
        return other
    if not other.strip() or not costs or not other_costs:
        return text
    left, right = text.split(), other.split()
    a, b = _keys(left), _keys(right)
    if a == b or len(left) != len(costs) or len(right) != len(other_costs):
        return text
    third = _keys(witness[0].split()) if witness else None
    result = []
    for op, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        use_right = False
        if op != "equal":
            gap = _cost(costs, i, j) - _cost(other_costs, k, l)
            if third:
                # Require both boundary words for insertions/deletions.
                context = a[max(0, i - 1):i]
                tail = a[j:j + 1]
                def agrees(span):
                    phrase = context + span + tail
                    return bool(phrase) and any(
                        third[x:x + len(phrase)] == phrase for x in range(len(third) - len(phrase) + 1)
                    )
                gap += 0.8 * (agrees(b[k:l]) - agrees(a[i:j]))
            # Do not delete a long span just because the other system stopped early.
            use_right = gap > margin and abs((j - i) - (l - k)) <= 3
        result.extend(right[k:l] if use_right else left[i:j])
    return " ".join(result) or text


class Ensemble:
    """All streams reside on one device; inference receives only raw audio."""
    def __init__(self, streams, margin, threshold):
        self.streams = streams
        self.margin = margin
        self.threshold = threshold

    def parameters(self):
        """Expose the leaderboard's total count, not a routing-weighted active count."""
        for stream in self.streams:
            yield from stream.model.parameters()

    def transcribe(self, wavs):
        return self.predict(wavs)[0]

    def predict(self, wavs):
        """Also return the primary control and the number of secondary calls."""
        primary = self.streams[0].decode(wavs)
        original = [text for text, _ in primary]
        out = original.copy()
        if len(self.streams) == 1:
            return out, original, 0
        pending = [i for i, h in enumerate(primary) if needs_help(h, self.threshold)]
        if not pending:
            return out, original, 0
        selected = [wavs[i] for i in pending]
        secondary = self.streams[1].decode(selected)
        witnesses = {}
        if len(self.streams) == 3:
            different = [j for j, i in enumerate(pending)
                         if _keys(primary[i][0].split()) != _keys(secondary[j][0].split())]
            if different:
                votes = self.streams[2].decode([selected[j] for j in different])
                witnesses = dict(zip(different, votes, strict=True))
        for j, i in enumerate(pending):
            out[i] = combine(primary[i], secondary[j], self.margin, witnesses.get(j))
        return out, original, len(pending)
