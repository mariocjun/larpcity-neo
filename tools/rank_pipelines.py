"""Generate an optional startup plan using only earlier draw history.

Build the pipeline_index target and run this tool with Neo closed. The model
needs NumPy and scikit-learn. --wait-log uses the standard library and
an earlier log from this installation. Use a fresh output path. To load the
plan place ranked-pipelines.txt in the private pipelines directory and set
LARP_PIPELINE_NEIGHBORS=ranked. No shader or driver binaries are copied.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def encode(values):
    import numpy as np

    ids = {}
    return np.fromiter((ids.setdefault(v, len(ids)) for v in values), dtype=np.int32)


def snapshot(index, names, count):
    import numpy as np

    ages = np.zeros(len(index), np.float32)
    for position, name in enumerate(names[:count], 1):
        if name in index:
            ages[index[name]] = position
    return ages


def features(groups, quad, drawn, masked, counts):
    """Only use a prefix of the histories for each training snapshot."""
    import numpy as np

    state, pixel, first = groups[:3]
    size = len(quad)
    ix = np.arange(size)
    columns = [quad, drawn / counts[0], masked / counts[1]]
    for group in groups:
        total = np.bincount(group)[group]
        columns.append(total)
        for ages, count in zip((drawn, masked), counts):
            used = np.bincount(group, ages > 0)[group]
            latest = np.zeros(group.max() + 1)
            np.maximum.at(latest, group, ages)
            columns.extend((used, used / total, latest[group] / count))
    for ages, count in zip((drawn, masked), counts):
        known = ages > 0
        left = ix - np.maximum.accumulate(np.where(known, ix, -size))
        right = np.minimum.accumulate(np.where(known, ix, size * 2)[::-1])[::-1] - ix
        columns.extend((np.minimum(left, right), np.maximum(left, right)))
        prefix = np.concatenate(([0], np.cumsum(known)))
        for width in (1, 3, 8, 32, 128, 512):
            left = prefix[ix] - prefix[np.maximum(ix - width, 0)]
            right = prefix[np.minimum(ix + width + 1, size)] - prefix[ix + 1]
            columns.extend((np.minimum(left, right), np.maximum(left, right)))
        for offset in (-1, 1):
            j = np.clip(ix + offset, 0, size - 1)
            columns.append(ages[j] / count)
            columns.extend((g[j] == g) & known[j] for g in (state, pixel, first))
    return np.column_stack(columns).astype(np.float32)


def rank(pool, histories, limit):
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier

    if not pool or min(map(len, histories)) < 32:
        raise ValueError("More draw and mask history is needed")
    index = {name: i for i, name in enumerate(pool)}
    quad = np.array([row[0] == "1" for row in pool.values()])
    state = encode(row[1] for row in pool.values())
    pixel = encode(next((s for s in row[2:] if s.startswith("pixel=")), "-") for row in pool.values())
    first = encode(row[2] for row in pool.values())
    groups = (state, pixel, first, encode(row[2:] for row in pool.values()),
              encode(zip(state, pixel)), encode(zip(state, first)))
    # The two logs do not share timestamps. Pair equal fractions of their
    # records, never using either suffix to compute features for its prefix.
    cuts = [tuple(len(h) * pct // 100 for h in histories) for pct in (24, 36, 48, 60, 75, 90, 100)]
    rng = np.random.default_rng(656)
    train = [[], []]
    for number, counts in enumerate(cuts):
        drawn, masked = (snapshot(index, h, n) for h, n in zip(histories, counts))
        x = features(groups, quad, drawn, masked, counts)
        candidates = (drawn == 0, (masked == 0) & quad)
        if number == len(cuts) - 1:
            break
        for i, eligible in enumerate(candidates):
            later = snapshot(index, histories[i], cuts[number + 1][i])
            y = (later > 0) & eligible
            keep = eligible & ((rng.random(len(index)) < 0.18) | y)
            train[i].append((x[keep], y[keep]))
    ids = list(index)
    for i, eligible in enumerate(candidates):
        xx, yy = zip(*train[i])
        labels = np.concatenate(yy)
        if labels.sum() < 16 or labels.all():
            yield []
            continue
        model = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.07, max_leaf_nodes=12,
                                               l2_regularization=2, early_stopping=False, random_state=42)
        model.fit(np.vstack(xx), labels)
        scores = model.predict_proba(x)[:, 1]
        valid = np.flatnonzero(eligible)
        order = valid[np.argsort(-scores[valid], kind="stable")[:limit]]
        yield [ids[j] for j in order]


# A wait log can be the only record of the first world transition after
# an abnormal exit. Never pair adjacent records from different threads.
IDENTITY = "gpu: pipeline wait identity "
PSO = re.compile(r'(?:^|\s)pso=("?)([0-9a-f]{32})\1(?=\s|$)')
LEGACY = re.compile(
    r'\bgpu: pipeline: a draw or dispatch waited for its pipeline in play '
    r'ms=\d+ made_by_this_thread=(?:true|false) compute=false lasting=false '
    r'shaders="\[(vertex|mesh) ([0-9a-f]{16}), pixel ([0-9a-f]{16})\]" nth=[1-9]\d*(?=\s|$)')
SGR = re.compile(r"\x1b\[[0-9;]*m")
# Earlier builds logged the exact graphics key in the same line as its
# shader names. Verify both against the local index before reusing it.
INLINE_HEAD = "larp_gpu::pipeline::make: pipeline: a draw or dispatch waited for its pipeline in play "
INLINE = re.compile(
    r'ms=\d+ made_by_this_thread=(?:true|false) compute=false lasting=false '
    r'shaders=\[(vertex|mesh) ([0-9a-f]{16}), pixel ([0-9a-f]{16})\] '
    r'nth=[1-9]\d* frame=\d+ pso=([0-9a-f]{32}) quad=false(?=\s|$)')
PAIR = re.compile(r'(vertex|mesh)=([0-9a-f]{1,16}) pixel=([0-9a-f]{1,16})')


def rank_waits(pool, drawn, lines, limit):
    """Return only unseen base keys in the local index, ordered by first observation."""
    known = set(drawn)
    if not 1 <= limit <= 64 or known.isdisjoint(pool):
        raise ValueError("Require a limit of 1-64 and a matching local draw history")
    exact, groups = {}, {}
    identities = False
    for line in lines:
        if "\x1b" in line:
            line = SGR.sub("", line)
        if IDENTITY in line:
            identities = True
            match = PSO.search(line.partition(IDENTITY)[2])
            if match and len(exact) < limit and match[2] in pool and match[2] not in known:
                exact[match[2]] = None
        elif INLINE_HEAD in line and " pso=" in line:
            identities = True
            match = INLINE.match(line.partition(INLINE_HEAD)[2])
            if not match or len(exact) >= limit:
                continue
            stage, shader, pixel, key = match.groups()
            if key not in known and key in pool:
                pair = PAIR.fullmatch(" ".join(pool[key][2:]))
                if pair and (pair[1], pair[2].zfill(16), pair[3].zfill(16)) == (stage, shader, pixel):
                    exact[key] = None
        elif not identities and (match := LEGACY.search(line)):
            groups.setdefault(match.groups(), [])
    if identities:
        # A missing or unmatched identity must not widen an exact plan.
        return list(exact), "exact"

    # R2 names the ordered shaders, but omits graphics state. Keep small
    # groups whole and never infer a quad variant from the following line.
    for key, fields in pool.items():
        pair = PAIR.fullmatch(" ".join(fields[2:]))
        if pair:
            signature = pair[1], pair[2].zfill(16), pair[3].zfill(16)
            if signature in groups and len(groups[signature]) <= 8:
                groups[signature].append(key)  # Retain the ninth as the oversize marker.
    bases = []
    for group in groups.values():
        if len(group) > 8:
            continue
        unseen = [key for key in group if key not in known]
        if len(bases) + len(unseen) <= limit:
            bases.extend(unseen)
    return bases, "shader groups"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indexer", type=Path)
    parser.add_argument("pipelines", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--wait-log", type=Path, help="plan from a single earlier run's sampled graphics waits")
    parser.add_argument("--refused-targets", help="pass the source device's known format refusals to pipeline_index")
    args = parser.parse_args()
    if not 1 <= args.limit <= 64:
        parser.error("Use 1 through 64 predictions per type")
    if args.output.exists():
        parser.error("Choose a new file")
    command = [args.indexer.resolve(), args.pipelines]
    if args.refused_targets is not None:
        command.append(f"--refused-targets={args.refused_targets}")
    rows = subprocess.check_output(command, text=True).splitlines()
    pool = {k: tuple(fields) for k, *fields in map(str.split, rows)}
    if not all(re.fullmatch("[0-9a-f]{32}", k) and len(v) >= 3 for k, v in pool.items()):
        parser.error("Invalid pipeline index")
    drawn = (args.pipelines / "drawn-pipelines.txt").read_text(encoding="ascii").split()
    if args.wait_log is not None:
        with args.wait_log.open(encoding="utf-8-sig", errors="replace") as lines:
            try:
                bases, source = rank_waits(pool, drawn, lines, args.limit)
            except ValueError as exc:
                parser.error(str(exc))
        variants = []
        print(f"Using {source} from the wait log")
    else:
        masked = (args.pipelines / "quad-pipelines.txt").read_text(encoding="ascii").split()
        bases, variants = rank(pool, [drawn, masked], args.limit)
    if not bases and not variants:
        parser.error("Insufficient evidence to rank unseen pipelines")
    data = "".join(f"{kind} {name}\n" for kind, names in zip("BQ", (bases, variants)) for name in names)
    with args.output.open("xb") as f:
        f.write(data.encode("ascii"))
    print(f"Planned {len(bases)} base pipelines and {len(variants)} mask variants")


if __name__ == "__main__":
    main()
