"""Public PF-G1 regression plan. Five slots, no credentials or private data."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

from fedfe.paths import CONFIGS

HERE = Path(__file__).resolve().parent
CLIENTS = (1, 2, 3, 4, 5)
MEDICAL = ('BreastMNIST', 'PneumoniaMNIST', 'VesselMNIST3D')
FIXTURES = CONFIGS / 'fixtures.json'
PUBLIC = json.loads(FIXTURES.read_bytes())
SYNTHETIC = dict(q=[[v] for v in (-31, 0, 31, -4, 5)], w=list(CLIENTS),
                 model_hash='a'*64, scale=128, round=1)


def subsets(seq):
    for size in range(len(seq) + 1):
        yield from combinations(seq, size)


def ids(items):
    return ' '.join(map(str, items))


@dataclass(frozen=True)
class Case:
    dataset: str
    family: str
    label: str
    excluded: tuple = ()
    live: tuple = CLIENTS
    bad_reply: tuple = ()
    delayed: bool = False
    bad_repair: bool = False
    second: tuple = ()

    @property
    def name(self):
        return '/'.join((self.dataset, self.family, self.label))

    def fixture(self, attempt):
        if self.family == 'review':
            # Public updates in units of 1/512, alternating signs. Only the
            # client omitted on retry needs the coarser scale in attempt 1.
            q = []
            for i in CLIENTS:
                value = 49 if i in self.excluded else 2*i + 1
                rounded = round(value/2) if attempt == 1 else (0 if i in self.excluded else value)
                q.append([rounded, -rounded]*8)
            return dict(SYNTHETIC, q=q, scale=256 if attempt == 1 else 512)
        return SYNTHETIC if self.dataset == 'Scalar' else PUBLIC[self.dataset]


def cases():
    # I = fails admission, D = offline after freeze, B = preset rejected
    # response, V = valid response. Some later events are never reached.
    for states in product('IDBV', repeat=5):
        def subset(choices):
            return tuple(i for i, state in enumerate(states, 1) if state in choices)
        yield Case('Scalar', 'mixed', ''.join(states), subset('I'), subset('IBV'), subset('B'))
    for ds in MEDICAL:
        # 32 + 31 + 15 + 10 + 10 + 2 = 100 cases per public vector fixture.
        for absent in subsets(CLIENTS):
            yield Case(ds, 'proof', ids(absent) or 'none', excluded=absent)
        for live in subsets(CLIENTS):
            if live != CLIENTS:
                yield Case(ds, 'dropout', ids(live) or 'none', live=live)
        for senders in subsets(CLIENTS):
            if len(senders) in (1, 2):
                yield Case(ds, 'share', ids(senders), excluded=senders)
        for i in CLIENTS:
            peers = tuple(j for j in CLIENTS if j != i)
            for valid in (2, 3):
                live = tuple(sorted((i,) + peers[:valid]))
                yield Case(ds, 'reply', f'{i}-{valid}', live=live, bad_reply=(i,))
                yield Case(ds, 'filtered', f'{i}-{valid}', excluded=(i,), live=live)
        for bad in (False, True):
            yield Case(ds, 'repair', 'invalid' if bad else 'valid', live=(1, 2, 3),
                       delayed=True, bad_repair=bad)
        yield Case(ds, 'key', 'invalid')
    for i in CLIENTS:
        for j in (0,) + tuple(k for k in CLIENTS if k != i):
            yield Case('Vector', 'review', f'{i}-{j}', excluded=(i,), second=(j,) if j else ())


def digest(path):
    return sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
