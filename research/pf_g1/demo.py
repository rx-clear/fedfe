"""One public synthetic PF-G1 round. Reuse cached updates, verify the final integer sum."""
from hashlib import sha256
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from fedfe.range_check import fixed31
from fedfe.range_check.review import ScaleReview
from parallel.pf_parallel import identities, pairing_guard, require, run


def main():
    updates = np.array([[0.0018], [0.013], [-0.009], [0.004], [0.100]])
    updates.setflags(write=False)
    weights = [1, 2, 3, 4, 5]
    review = ScaleReview(fixed31.encode_round(updates, proof=True).reports)
    signers = identities()
    model_hash = sha256(b"PF-G1 public demo").hexdigest()
    sessions = set()
    for attempt, expected in enumerate(("retry", "release"), 1):
        scale = review.scale
        # The lab uses global client indices. Only members submit an update.
        rows = [fixed31.encode(x, scale).tolist() if i in review.members else [0]
                for i, x in enumerate(updates, 1)]
        fx = dict(q=rows, w=weights, model_hash=model_hash, round=1, scale=scale)
        with pairing_guard():
            value, stats = run(fx, signers, invalid=(5,) if attempt == 1 else (), review=review)
        require(stats["session"] not in sessions, "session reused")
        sessions.add(stats["session"])
        require(review.state == expected and stats["admitted"] == "1 2 3 4", "review outcome")
        print(f"attempt={attempt} scale={scale} q1={rows[0][0]} "
              f"decision={review.state} responses={stats['sent']}")
        if expected == "retry":
            require(scale == 256 and value is None and stats["sent"] == 0, "early release")
        else:
            direct = fixed31.encode_round(updates[:4], proof=True)
            target = tuple(map(int, weights[:4] @ direct.values))
            require(scale == direct.scale == 512 and value == target, "weighted sum")
            require(stats["mass"] == sum(weights[:4]) and stats["key_rows"] == 2, "recovery")
            print(f"PASS | weighted integer sum={value[0]} | weight={stats['mass']}")


if __name__ == "__main__":
    main()
