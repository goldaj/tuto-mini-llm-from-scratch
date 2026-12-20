"""Ajouter et consulter des faits locaux sans toucher aux poids."""
import argparse
import json
from pretrained_llm.memory import Memory

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("database")
    sub=p.add_subparsers(dest="action",required=True)
    add=sub.add_parser("add")
    add.add_argument("id")
    add.add_argument("text")
    add.add_argument("--source",required=True)
    find=sub.add_parser("search")
    find.add_argument("query")
    drop=sub.add_parser("remove")
    drop.add_argument("id")
    sub.add_parser("list")
    a=p.parse_args()
    memory=Memory(a.database)
    if a.action=="add": memory.add(a.id,a.text,a.source)
    elif a.action=="remove": print(memory.remove(a.id))
    else: print(json.dumps(memory.search(a.query) if a.action=="search" else memory.list(),ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
