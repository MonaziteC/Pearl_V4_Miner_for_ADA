#!/usr/bin/env python3
"""Read the last ADA_TOTAL_CENSUS summary in a verified production log."""
import argparse
import ast
import re
from pathlib import Path


def read_summary(path):
    latest = None
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if "[ADA_TOTAL_CENSUS]" in line:
                latest = line.split("[ADA_TOTAL_CENSUS]", 1)[1]
    if latest is None:
        raise ValueError(f"{path.name}: no total-census summary; exit the diagnostic host normally")
    fields = {}
    for key, value in re.findall(r"(\w+)=(\[[^\]]*\]|\S+)", latest):
        if value.startswith("["):
            fields[key] = ast.literal_eval(value)
        elif value.isdecimal():
            fields[key] = int(value)
        elif re.fullmatch(r"\d+/\d+", value):
            fields[key] = tuple(map(int, value.split("/")))
        else:
            fields[key] = value
    if fields.get("ref") != 319 or fields.get("applied") != 0 or fields.get("timing") != "none":
        raise ValueError(f"{path.name}: unexpected census identity")
    tiles = fields["tiles"]
    if (fields["strips"] != tiles * 512 or fields["warp_queues"] != tiles * 1024 or
            len(fields["d"]) != 23 or sum(fields["d"]) != tiles * 65536):
        raise ValueError(f"{path.name}: incompatible or incomplete census counters")
    return fields


def percentage(n, d):
    return f"{100 * n / d:.3f}%" if d else "n/a"


def report(data):
    tiles, strips, queues = (data[k] for k in ("tiles", "strips", "warp_queues"))
    rounds = data["replay_rounds"]
    print(f"Certified tiles {tiles}; rejected shadow tiles {data['shadow_rejected']}; "
          f"16x8 strips {strips}; dual-column warp queues {queues}; baseline rounds {rounds}")
    if not tiles:
        print("No accepted shadow sample. Zero coverage cannot be inferred.")
        return
    print("d histogram:", " ".join(f"{i}:{n}" for i, n in enumerate(data["d"])))
    print("Replay candidates | changed queues | removed baseline rounds | ideal slots/K32*")
    for key in ("d06", "d7_bulk", "d8_bulk", "d7_two", "d17_tn", "same_k", "combined", "old_d14_16", "interval"):
        hit, saved = data[key]
        if hit > queues or saved > rounds:
            raise ValueError(f"invalid replay totals: {key}")
        slots = saved * 26 / (tiles * 128)
        print(f"{key}: {hit}/{queues} ({percentage(hit, queues)}); "
              f"{saved}/{rounds} ({percentage(saved, rounds)}); {slots:.2f}")
    print("Whole-strip eligibility | model / oracle only")
    for key in ("pin_full", "anchor_skip", "rank2", "rank1", "affine_b_strips", "anchor9_strips", "pin_row_bound_strips"):
        raw = data[key]
        hit = raw[0] if isinstance(raw, tuple) else raw
        if hit > strips:
            raise ValueError(f"invalid strip total: {key}")
        print(f"{key}: {hit}/{strips} ({percentage(hit, strips)})")
    print("* Static screen: 26 slots per removed original round, before replacement costs. "
          "Do not sum candidates or convert into throughput.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    args = cli.parse_args()
    try:
        report(read_summary(args.log))
    except (ValueError, OSError, KeyError, SyntaxError) as exc:
        cli.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
