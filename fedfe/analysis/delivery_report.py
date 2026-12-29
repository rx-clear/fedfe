"""Self-contained bilingual metric labels and Chinese interpretation for audited runs."""

import json
from pathlib import Path
from string import Template
from html import escape

from fedfe.analysis.cohort_report import options


def render(cfg, meta, summary, rows):
    main = [r for r in summary if r["mode"] == "both"]
    sizes = [r["n"] for r in main]
    last = main[-1]
    template = Template(Path(__file__).with_name("delivery_report.html").read_text(encoding="utf8"))
    fields = (
        "dataset",
        "n",
        "trial",
        "mode",
        "share_packets",
        "selected_B",
        "sharing_s",
        "deposit_B",
        "directory_digest_down_B",
        "sealed_both_B",
        "paths_B",
        "upload_up_B",
        "other_B",
        "online_s",
        "responder_ids",
        "holder_ids",
        "responses",
        "spare",
        "accepted_samples",
        "excluded_samples",
        "final_scale",
    )
    data = [{k: r[k] for k in fields} for r in rows]
    raw = json.dumps([main, data], separators=(",", ":")).replace("<", r"\u003c")
    return template.substitute(
        data=raw,
        tasks=options(cfg["datasets"], cfg["datasets"][0]),
        sizes=options(sizes, sizes[-1]),
        trials=options(range(1, cfg["repeat"] + 1), 1),
        n=last["n"],
        saving=f"{last['saving_pct_selected_B']:.2f}",
        before=f"{last['original_selected_B']:,}",
        after=f"{last['selected_B']:,}",
        workers=cfg["workers"],
        sessions=meta["sessions"],
        matched=meta["matched_coordinates"],
        checked=meta["checked"],
        accepted=meta["accepted"],
        excluded=meta["excluded"],
        keys=meta["verified_key_rows"],
        pairs=meta["main_pairs"],
        retries=meta["retries"],
        per_n=last["pairs"],
        task_count=len(cfg["datasets"]),
        repeat=cfg["repeat"],
        environment=escape(
            " · ".join(
                (
                    cfg["system"],
                    cfg["machine"],
                    cfg["cpu"],
                    "Python " + cfg["python"],
                    "py_ecc " + cfg["py_ecc"],
                )
            )
        ),
    )
