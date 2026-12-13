import argparse
import json
from pathlib import Path
from urllib.request import urlopen, urlretrieve

REPO = "AgentRisk/agentrisk-data-2027"


def download(dest):
    with urlopen(f"https://huggingface.co/api/datasets/{REPO}") as response:
        revision = json.load(response)["sha"]
    dest.mkdir(exist_ok=True, parents=True)
    for filename in ("data/train.jsonl","data/dev.jsonl","metadata/split_manifest.jsonl"):
        target = dest/Path(filename).name
        tmp = target.with_suffix(".download")
        urlretrieve(f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{filename}", tmp)
        tmp.replace(target)
    (dest/"revision.txt").write_text(revision)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    download(p.parse_args().data)
