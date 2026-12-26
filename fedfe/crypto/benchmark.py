"""第二轮第一个客户端的实测。使用首轮聚合后的同一测试样本。"""

from dataclasses import replace
from time import process_time, perf_counter
from statistics import median
import numpy as np
from fedfe.core.model import make_data, initial, local_updates, quantize, check, SCALE
from fedfe.core.output_data import save
from fedfe.crypto import block_proof as bp


def watch(func, *args):
    t = process_time()
    w = perf_counter()
    out = func(*args)
    return out, (process_time() - t, perf_counter() - w)


def fixture(ds):
    loc = make_data(ds, "iid", 11)
    H, pr = initial(loc, ds, 11)
    weights = np.array([len(site[1]) for site in loc])
    changes, pr = local_updates(loc, H, pr)
    z = weights @ quantize(changes)
    H = H + (z / (SCALE * weights.sum())).reshape(H.shape)
    x = tuple(quantize(local_updates(loc, H, pr)[0])[0].tolist())
    return x


def run_blocks(folder, datasets, widths, repeat):
    """只比较同一组密文与坐标范围约束。"""
    measurements = []
    summaries = []
    for dataset in datasets:
        values = fixture(dataset)
        d = len(values)
        layouts = [("coord", 1)]
        for width in widths:
            layouts.extend([("linear", width), ("joint", width)])
        for rep in range(1, repeat + 1):
            # 顺序轮转，避免总由同一种布局承担第一次执行的开销。
            offset = (rep - 1) % len(layouts)
            for mode, width in layouts[offset:] + layouts[:offset]:
                print(dataset, mode, width, "trial", rep, flush=True)
                public, secret = bp.new_example(d, width, mode)
                public = replace(public, client=1)
                (ct, proof), generation = watch(bp.prove, public, secret, values)
                ok, checking = watch(bp.verify, public, ct, proof)
                check(ok and len(proof) == bp.length(mode, d, width), "分块验证或长度不符")
                measurements.append(
                    dict(
                        dataset=dataset,
                        round=2,
                        client=1,
                        seed=11,
                        trial=rep,
                        mode=mode,
                        block_width=width,
                        dimensions=d,
                        blocks=(d + width - 1) // width,
                        ciphertext_bytes=len(ct),
                        proof_bytes=len(proof),
                        saving_vs_coord_pct=100 * (1 - len(proof) / bp.length("coord", d, 1)),
                        generation_cpu_s=generation[0],
                        generation_wall_s=generation[1],
                        verification_cpu_s=checking[0],
                        verification_wall_s=checking[1],
                        verified=ok,
                    )
                )
                save(folder, "block_trials.csv", measurements)
        for mode, width in layouts:
            trials = [
                row
                for row in measurements
                if (row["dataset"], row["mode"], row["block_width"]) == (dataset, mode, width)
            ]
            cover = {
                key: value
                for key, value in trials[0].items()
                if key != "trial" and not key.endswith("_s")
            }
            for key in (
                "generation_cpu_s",
                "generation_wall_s",
                "verification_cpu_s",
                "verification_wall_s",
            ):
                cover["median_" + key] = median(item[key] for item in trials)
            summaries.append(dict(**cover, repeats=repeat))
        save(folder, "block_summary.csv", summaries)
