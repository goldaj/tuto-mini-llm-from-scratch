"""Télécharger explicitement des poids et vérifier un modèle local."""
import argparse
import json
from pretrained_llm.artifacts import download, verify

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    get = sub.add_parser("download")
    get.add_argument("repo")
    get.add_argument("output")
    get.add_argument("--revision", default="main")
    check = sub.add_parser("verify")
    check.add_argument("path")
    a = p.parse_args()
    try:
        data = download(a.repo,a.output,a.revision) if a.action == "download" else verify(a.path)
        print(json.dumps(data, ensure_ascii=False, indent=2))
    except (ValueError, OSError) as exc:
        p.error(str(exc))

if __name__ == "__main__":
    main()
