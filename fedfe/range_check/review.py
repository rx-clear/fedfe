"""One review after submission validation, before any recovery or aggregate release."""
from numbers import Integral

from fedfe.range_check.fixed31 import MINIMUM, NO_FIT, SCALES


def scale_for(reports, members, *, roster_size=5):
    """Largest common scale supported by every listed report. IDs start at 1."""
    if type(roster_size) is not int or roster_size < MINIMUM:
        raise ValueError('Invalid roster size')
    if len(reports) != roster_size or any(isinstance(x, bool) or not isinstance(x, Integral)
                                or not 1 <= x <= NO_FIT for x in reports):
        raise ValueError('Expected one integer fit report per roster member')
    if (len(members) < MINIMUM or len(set(members)) != len(members) or
            any(type(i) is not int or i not in range(1,roster_size+1) or reports[i-1] == NO_FIT for i in members)):
        raise ValueError('Invalid or insufficient participants')
    return SCALES[max(reports[i-1] for i in members)-1]


class ScaleReview:
    """Single-round coordinator for a local simulation with a consistent report list.

    Retry only after a strict improvement in scale. A failed second attempt
    terminates the round. The coordinator cannot authorize two releases.
    """
    def __init__(self, reports, *, roster_size=5):
        self.roster_size = roster_size
        self.reports = tuple(reports)
        self.members = tuple(i for i, r in enumerate(self.reports, 1) if r != NO_FIT)
        self.scale = scale_for(self.reports, self.members, roster_size=self.roster_size)
        self.attempt = 1
        self.state = 'ready'
        self.previous = b''
        self._context = None

    def begin(self, context, scale):
        if self.state not in ('ready', 'retry') or self.scale != scale:
            raise ValueError('Wrong attempt state or scale')
        if self.attempt > 1 and self._context != context:
            raise ValueError('Changed round context')
        self._context = context
        self.state = 'checking'
        return self.attempt, self.members, self.previous

    def decide(self, accepted, evidence=b''):
        if self.state != 'checking':
            raise ValueError('No open attempt')
        accepted = tuple(accepted)
        self.state = 'abort'
        if (any(type(i) is not int for i in accepted)
                or tuple(i for i in self.members if i in accepted) != accepted):
            raise ValueError('Acceptance list not an ordered subset')
        if len(accepted) < MINIMUM or (self.attempt == 2 and accepted != self.members):
            return self.state
        best = scale_for(self.reports, accepted, roster_size=self.roster_size)
        self.members = accepted
        if best == self.scale:
            self.state = 'release'
        elif self.attempt == 1 and best > self.scale:
            self.attempt = 2
            self.previous = evidence
            self.scale = best
            self.state = 'retry'
        return self.state
