"""Chargement et sauvegarde des checkpoints locaux."""
from pathlib import Path
import os
import tempfile
from typing import Any
import torch
from .model import Model
from .tokenizer import BPE

def save_checkpoint(data: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=target.name+".", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(data, name)
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)

def load_model(path: str | Path) -> tuple[Model, BPE, dict[str, Any]]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format_version") != 3:
        raise ValueError("Version de checkpoint non prise en charge")
    tok = BPE(ck["pairs"])
    if ck.get("stage") not in ("pretrain", "dialogue") or ck["config"]["vocab"] != tok.model_vocab:
        raise ValueError("Checkpoint : tokenizer ou étape incompatible")
    m = Model(**ck["config"])
    m.load_state_dict(ck["weights"])
    return m, tok, ck

