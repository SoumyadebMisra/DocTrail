"""Exercise passage limits and repeated index builds inside the deployment container."""

import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic

from askmydocs.ingestion import PassageLimit
from askmydocs.service.api import app
from askmydocs.service.rag import Indexes
from askmydocs.service.snapshots import Version


def memory():
    cgroup = Path("/sys/fs/cgroup")
    names = ("current", "peak")
    if not all((cgroup / f"memory.{name}").is_file() for name in names):
        return {}
    return {f"{name}_mib": round(int((cgroup / f"memory.{name}").read_text()) / 2**20, 1) for name in names}


async def stress(snapshots, passages):
    assert app is not None
    indexes = Indexes()
    plan = indexes.default_plan()
    print(json.dumps({"stage": "startup", **memory()}), flush=True)
    dense = {"dense.txt": "a " * (2**20)}
    try:
        await indexes.build(Version("memory-probe:oversized", 1, ""), dense, plan=plan)
    except PassageLimit:
        print(json.dumps({"stage": "oversized index rejected", **memory()}), flush=True)
    else:
        raise AssertionError("Expected rejection at the passage limit")
    del dense

    filler = "log row bin job key end " * ((224 * passages + 5) // 6)
    for number in range(1, snapshots + 1):
        version = Version(f"memory-probe:v{number}", number, "")
        documents = {"policy.txt": "International returns are allowed within 30 days.\n" + filler}
        started = monotonic()
        hits = await indexes.retrieve(version, documents, "International returns within 30 days", plan=plan)
        assert any("30 days" in hit["text"] and hit["version_id"] == version.id for hit in hits)
        print(json.dumps({"stage": "snapshot indexed and queried", "version": version.label,
                          "seconds": round(monotonic() - started, 2), **memory()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=int, default=6)
    parser.add_argument("--passages", type=int, default=40)
    args = parser.parse_args()
    asyncio.run(stress(args.snapshots, args.passages))
