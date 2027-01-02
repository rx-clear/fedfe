"""Optional native RiseFL experiment. Only honest bounded aggregates; no policy equivalence."""

import base64
import math
import secrets

import numpy as np


def sum_l2(rows, maximum_weight):
    import risefl_interface as r

    n = len(rows)
    d = len(rows[0])
    # Power-of-two public norm limit keeps integer inputs on the library's grid.
    shift = max(15, math.ceil(math.log2(31 * maximum_weight * math.sqrt(d) + 1)))
    if shift > 23:
        raise ValueError("RiseFL needs exact float32 representation")
    bits = shift + 1
    params = (n, 1, d, 1, bits, 24, 1000, bits + 28, 2 * (bits + 24) + 20, r.CHECK_TYPE_L2NORM)
    rule = r.CheckParamFloat(r.CHECK_TYPE_L2NORM)
    rule.l2_param.bound = float(2**shift)
    token = base64.b64encode(secrets.token_bytes(64)).decode("ascii")
    server = r.ServerInterface(*params, False)
    server.initialize_from_seed(token)
    server.initialize_new_iteration(rule)
    public = r.VecSignPubKeys(n + 1)
    keys = [r.gen_sign_key_pair() for _ in range(n + 1)]
    for j, pair in enumerate(keys):
        public[j] = pair.first
    users = {j: r.ClientInterface(*params, j, public, keys[j].second) for j in range(1, n + 1)}
    size = 0

    def relay(i, k, message):
        nonlocal size
        size += len(message)
        getattr(server, "receive_" + str(k))(message, i)

    for j, user in users.items():
        user.initialize_from_seed(token)
        relay(j, 1, user.send_1(rule, r.VecFloat(np.asarray(rows[j - 1], dtype=np.float64))))
    broadcast = server.send_2()
    for j, user in users.items():
        relay(j, 2, user.receive_and_send_2(broadcast))
    for k in (3, 4, 5):
        getattr(server, ("concurrent_" if k == 3 else "") + "process_before_send_" + str(k))()
        for j, user in users.items():
            request = getattr(server, "send_" + str(k))(j)
            relay(j, k, getattr(user, "receive_and_send_" + str(k))(request))
    server.finish_iteration()
    z = np.array([server.final_update_float[i] for i in range(d)])
    if not np.array_equal(np.rint(z), z):
        raise ValueError("noninteger aggregate")
    return z.astype(np.int64), size
