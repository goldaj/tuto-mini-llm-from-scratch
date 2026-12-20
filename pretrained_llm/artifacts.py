"""Provenance et contrôle d'intégrité des modèles locaux."""
import hashlib
import json
from pathlib import Path
import re
import tempfile
from .catalog import CANDIDATES

MANIFEST = "model-manifest.json"

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def inventory(path):
    root = Path(path)
    files = {}
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root)
        if ".cache" in relative.parts or relative.as_posix() == MANIFEST:
            continue
        if item.is_symlink():
            raise ValueError(f"Lien non autorisé : {relative}")
        if item.is_file():
            files[relative.as_posix()] = {"bytes": item.stat().st_size, "sha256": sha256(item)}
    return files

def write_manifest(path, repo, revision, license_name="Apache-2.0"):
    root = Path(path)
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Révision complète immuable requise")
    files = inventory(root)
    if "config.json" not in files or "tokenizer_config.json" not in files or not any(k.endswith(".safetensors") for k in files):
        raise ValueError("Configuration, tokenizer et poids safetensors requis")
    if any(k.endswith((".bin", ".pt", ".pkl", ".py")) for k in files):
        raise ValueError("Artefact exécutable ou pickle non autorisé")
    data = {"version": 1, "repo": repo, "revision": revision, "license": license_name, "files": files}
    with (root / MANIFEST).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
    return data

def verify(path):
    root = Path(path)
    data = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if data.get("version") != 1 or not re.fullmatch(r"[a-f0-9]{40}", data.get("revision", "")):
        raise ValueError("Manifeste invalide")
    if data.get("files") != inventory(root):
        raise ValueError("Les fichiers locaux ne correspondent pas au manifeste")
    return data

def download(repo, output, revision="main"):
    """Réseau uniquement sur demande explicite ; ne pas charger de code distant."""
    from huggingface_hub import HfApi, snapshot_download
    if repo not in {c.repo for c in CANDIDATES}:
        raise ValueError("Choisir un dépôt du catalogue de la leçon 14")
    output = Path(output)
    if output.exists():
        raise ValueError("Choisir un nouveau dossier")
    info = HfApi().model_info(repo, revision=revision, token=False)
    pin = info.sha
    if not isinstance(pin, str) or not re.fullmatch(r"[a-f0-9]{40}", pin):
        raise ValueError("Révision complète non résolue")
    card = info.card_data
    if card is None or str(card.get("license", "")).lower() != "apache-2.0":
        raise ValueError("Licence inattendue : vérifier la fiche du modèle")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "model"
        snapshot_download(repo_id=repo, revision=pin, local_dir=staging, token=False,
                          allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt", "*.md", "LICENSE*"])
        data = write_manifest(staging, repo, pin)
        if output.exists():
            raise ValueError("Dossier de sortie déjà créé")
        staging.rename(output)
    return data
