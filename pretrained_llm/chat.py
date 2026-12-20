"""Contrat conversationnel portable, indépendant de toute application externe."""
from .persona import conversation
from .memory import add_context

class ChatEngine:
    def __init__(self,backend,profile,memory=None,max_turns=4,max_tokens=64):
        if not 0<=max_turns<=20 or max_tokens<1:
            raise ValueError("Historique ou budget invalide")
        self.backend=backend
        self.profile=profile
        self.memory=memory
        self.max_turns=max_turns
        self.max_tokens=max_tokens
        self.history=[]
    def reset(self):
        self.history.clear()
    def reply(self,user,state=None):
        messages=conversation(self.profile,user,self.history)
        facts=self.memory.search(user) if self.memory else []
        if facts or state:
            messages=add_context(messages,facts,state)
        answer=self.backend.reply(messages,self.max_tokens)
        if not isinstance(answer,str): raise ValueError("Réponse textuelle requise")
        self.history.extend([{"role":"user","content":user},{"role":"assistant","content":answer}])
        self.history=self.history[-2*self.max_turns:] if self.max_turns else []
        return answer
    def request(self,row):
        if not isinstance(row,dict): raise ValueError("Requête JSON objet requise")
        action=row.get("action","reply")
        if action=="reset":
            self.reset()
            return {"ok":True,"action":"reset"}
        if action!="reply": raise ValueError("Action non reconnue")
        if row.get("state") is not None and not isinstance(row["state"],dict): raise ValueError("État objet requis")
        return {"ok":True,"answer":self.reply(row.get("message"),row.get("state"))}

class MiniBackend:
    """Notre modèle 01–13 : démo pédagogique ; pas de rôle système appris."""
    def __init__(self,path):
        from mini_llm.checkpoint import load_model
        self.model,self.tok,_=load_model(path)
    def reply(self,messages,max_tokens=64):
        from mini_llm.conversation import Conversation
        from mini_llm.generation import generate_ids
        c=Conversation(self.tok,self.model.context)
        history=[m for m in messages if m["role"]!="system"]
        for user,assistant in zip(history[:-1:2],history[1:-1:2]):
            c.remember(user["content"],self.tok.encode(assistant["content"]))
        return generate_ids(self.model,self.tok,c.prompt(history[-1]["content"]),max_tokens)
