"""Personnalité explicite, distincte des poids et de la mémoire."""
import json
from pathlib import Path

DEFAULT_PROFILE=Path(__file__).resolve().parents[1]/"examples"/"personality_demo.json"

def load_profile(path=DEFAULT_PROFILE):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    validate_profile(data)
    return data

def validate_profile(profile):
    if not isinstance(profile,dict):
        raise ValueError("Profil invalide")
    for key in ("name","language","scope"):
        if not isinstance(profile.get(key),str) or not profile[key].strip():
            raise ValueError(f"Champ requis : {key}")
    for key in ("style","principles"):
        if not isinstance(profile.get(key),list) or not profile[key] or any(
                not isinstance(s,str) or not s.strip() for s in profile[key]):
            raise ValueError(f"Liste requise : {key}")
    return profile

def system_prompt(profile):
    p=validate_profile(profile)
    return (f"Tu joues le rôle de {p['name']}, en {p['language']}. {p['scope']}\n"
            f"Style : {', '.join(p['style'])}.\n"
            "Principes :\n"+"\n".join("- "+rule for rule in p["principles"]))

def conversation(profile,user,history=()):
    if not isinstance(user,str) or not user.strip():
        raise ValueError("Message utilisateur requis")
    if len(history)%2:
        raise ValueError("Historique incomplet")
    for i,turn in enumerate(history):
        if (not isinstance(turn,dict) or turn.get("role") != ("user" if i%2==0 else "assistant")
                or not isinstance(turn.get("content"),str)):
            raise ValueError("Historique invalide")
    return [{"role":"system","content":system_prompt(profile)},*history,{"role":"user","content":user}]
