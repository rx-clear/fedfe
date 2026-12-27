"""Independent byte accounting for the two multi-client directory layouts."""
from fedfe.analysis.analyse import check


def array_header(n):
    # MessagePack fixarray or array16 for our supported rosters.
    return 1 if n <= 15 else 3


def component_sizes(n, compact, gaps):
    """Independent MessagePack byte counts, excluding outer message and TLS headers."""
    # A row holds a 1-byte array header, two arrays with 5 bin8 points, and a bin8 signature.
    fixed = 1 + 2 + 5 * (2 + 48) + (2 + 64)
    peers = n - 1
    # Each packet pair is [one-byte ID, bin8(188)]. Repair delays one first delivery.
    packets = n * (array_header(peers) + peers * 192)
    delayed = gaps * (192 + array_header(peers) - array_header(peers - 1))
    if compact:
        # Sum path lengths over all recipients of one origin. At each level, all
        # leaves except those in a lone final subtree receive one sibling.
        siblings, span = 0, 1
        while span < peers:
            tail = peers % (2 * span)
            siblings += peers - (tail if tail <= span else 0)
            span *= 2
        up = 0
        down = n * (peers * (2 + 32) + 32 * siblings)
        count = peers
    else:
        # Full list of [one-byte ID, bin8(32)] pairs in every row.
        up = n * (array_header(peers) + peers * 36)
        down = n * up
        count = n
    return dict(directory_up_app_B=n * fixed + up,
                directory_down_app_B=n * (array_header(count) + count * fixed) + down,
                manifest_up_app_B=up, manifest_down_app_B=down,
                packets_up_app_B=packets, packets_down_app_B=packets - delayed)


def check_components(row, cfg):
    mode = cfg.get("directory", "full")
    check(mode in ("full", "compact") and row.get("directory", "full") == mode, "Directory mode")
    sizes = component_sizes(int(row["clients"]), mode == "compact", row["gap_count"])
    # The original full-directory archive predates component-level instrumentation.
    if "directory" in cfg or "directory" in row:
        check(all(row[k] == v for k, v in sizes.items()), "Directory or packet length")
    n = int(row["clients"])
    for side in ("up", "down"):
        key = f"_{side}_app_B"
        check(sizes["directory" + key] + sizes["packets" + key] < row["preparation" + key],
              "Components exceed preparation traffic")
        # With the supported roster sizes only a full directory can span multiple
        # 16 KiB records. Its message contains one array header, a bin8 signature,
        # the directory, the first deliveries and a four-byte length prefix.
        frames = row[f"preparation_{side}_frames"]
        extra = 0
        if side == "down" and mode == "full":
            for j in range(n):
                first = n - 1 - int(j < row["gap_count"])
                length = 4 + 1 + 66 + sizes["directory_down_app_B"] // n
                length += array_header(first) + first * 192
                extra += (length - 1) // 16384
        check(row[f"preparation_{side}_B"] == row["preparation" + key] + 22 * (frames + extra),
              "Preparation TLS record overhead")
    return sizes
