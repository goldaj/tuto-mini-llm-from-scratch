"""Historique conversationnel borné, sans outil externe ni mémoire persistante."""
from dataclasses import dataclass, field
from .tokenizer import BPE

@dataclass
class Conversation:
    tokenizer: BPE
    context: int
    turns: list[list[int]] = field(default_factory=list)

    def __post_init__(self):
        if self.context <= 2:
            raise ValueError("Contexte conversationnel trop petit")

    def prompt(self, user: str) -> list[int]:
        if not isinstance(user,str) or not user.strip():
            raise ValueError("Message utilisateur vide")
        current=self.tokenizer.prompt(user)
        if len(current)>self.context:
            raise ValueError("Message trop long pour le contexte")
        selected=[]
        available=self.context-len(current)
        for turn in reversed(self.turns):
            if len(turn)>available: break
            selected.append(turn)
            available-=len(turn)
        return [token for turn in reversed(selected) for token in turn]+current

    def remember(self, user: str, response: list[int]) -> None:
        turn=self.tokenizer.prompt(user)+list(response)+[self.tokenizer.end_token]
        if len(turn)>self.context:
            self.turns.clear()
            return
        self.turns.append(turn)
        while sum(map(len,self.turns))>self.context:
            self.turns.pop(0)

    def reset(self):
        self.turns.clear()


def messages(row):
    """Accepter l'ancien couple ou une liste de tours alternés."""
    if not isinstance(row,dict):
        raise ValueError("Dialogue invalide")
    turns = row.get("messages")
    if turns is None:
        turns=[dict(role="user",content=row.get("user")),dict(role="assistant",content=row.get("assistant"))]
    if not isinstance(turns,list) or not turns or len(turns)%2:
        raise ValueError("Dialogue doit contenir des paires de tours")
    for i,turn in enumerate(turns):
        if (not isinstance(turn,dict) or turn.get("role") != ("user" if i%2==0 else "assistant")
                or not isinstance(turn.get("content"),str) or not turn["content"].strip()):
            raise ValueError("Tour invalide ou vide")
    return turns

def supervised_tokens(tok, row, context):
    ids, targets=[],[]
    turns=messages(row)
    for i in range(0,len(turns),2):
        prefix=tok.prompt(turns[i]["content"])
        response=tok.encode(turns[i+1]["content"])+[tok.end_token]
        ids.extend(prefix+response)
        targets.extend([-100]*len(prefix)+response)
    if len(ids)>context+1:
        raise ValueError("Dialogue trop long")
    return ids[:-1],targets[1:]
