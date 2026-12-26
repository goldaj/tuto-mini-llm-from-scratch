import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

PIN = "6f062ab9cd5f95a2b392f852193d694fb3625d2d"
ROOT = Path(__file__).resolve().parents[1]
TOOLKIT = os.environ.get("AGENT_TOOLKIT_DIR")


def blob(path):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", TOOLKIT, "cat-file", "blob", PIN + ":" + path],
        env={**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"},
    )


def entry(capability, path):
    catalog = json.loads(blob("catalog/capabilities.json"))
    if not any(item["id"] == capability and item["status"] == "available"
               and path in item["entrypoints"] for item in catalog["capabilities"]):
        raise ValueError(f"Missing pinned entry: {capability}")
    return blob(path)

# Read reviewed sources as Git stored them. Refuse unreviewed working copies.
SOURCES = [
    "mini_llm/corpus.py",
    "mini_llm/evaluation.py",
    "pretrained_llm/assessment.py"
]


def verify_sources(root):
    for name in SOURCES:
        data = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(ROOT), "cat-file", "blob", "HEAD:" + name],
            env={**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"},
        )
        if (ROOT / name).read_bytes().replace(b"\r\n", b"\n") != data.replace(b"\r\n", b"\n"):
            raise ValueError(f"Local changes to {name}")
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def compare(work, sources, key, folder, module, arguments):
    prefix = f"tools/ai/{folder}/"
    target = work / folder
    tests = target / "tests"
    tests.mkdir(parents=True)
    (target / (module + ".py")).write_bytes(entry(key, prefix + module + ".py"))
    for name in arguments:
        (tests / name).write_bytes(blob(prefix + "tests/" + name))
    script = tests / "compare_source.py"
    script.write_bytes(blob(prefix + "tests/compare_source.py"))
    subprocess.run([sys.executable, "-B", "-E", "-s", str(script), *sources], cwd=work, check=True)


def main():
    if not TOOLKIT:
        sys.exit("Set AGENT_TOOLKIT_DIR to a trusted local clone")
    with TemporaryDirectory() as directory:
        work = Path(directory)
        root = work / "sources"
        verify_sources(root)
        compare(work, [root], "ai-paired-human-review",
                "human-review", "human_review", ["test_human_review.py"])
        compare(work, [root], "ai-corpus-contamination-audit",
                "corpus-audit", "corpus_audit", ["test_corpus_audit.py"])


if __name__ == "__main__":
    main()
