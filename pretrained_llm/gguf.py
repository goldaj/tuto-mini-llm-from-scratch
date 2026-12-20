"""Export GGUF via llama.cpp installé explicitement ; client HTTP local."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlparse
from urllib.request import build_opener, ProxyHandler, HTTPRedirectHandler, Request
from .artifacts import sha256, verify, MANIFEST

def commands(model,converter,quantizer,intermediate,output,kind="Q4_K_M"):
    if kind not in ("Q4_K_M","Q5_K_M","Q8_0"): raise ValueError("Type de quantification invalide")
    return [[sys.executable,str(converter),str(model),"--outfile",str(intermediate),"--outtype","f16"],
            [str(quantizer),str(intermediate),str(output),kind]]

def convert(model,converter,quantizer,output,kind="Q4_K_M"):
    verify(model)
    output=Path(output)
    meta=Path(str(output)+".json")
    if output.suffix.lower()!=".gguf" or output.exists() or meta.exists():
        raise ValueError("Destination GGUF nouvelle requise")
    if not Path(converter).is_file() or not Path(quantizer).is_file():
        raise ValueError("Installer llama.cpp et indiquer les exécutables locaux")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        middle=Path(tmp)/"f16.gguf"
        final=Path(tmp)/"quant.gguf"
        for command in commands(model,converter,quantizer,middle,final,kind):
            subprocess.run(command,check=True)
        if not final.is_file() or final.stat().st_size==0: raise ValueError("Export absent")
        result=dict(model_manifest_sha256=sha256(Path(model)/MANIFEST),kind=kind,
                    bytes=final.stat().st_size,sha256=sha256(final),
                    converter_sha256=sha256(converter),quantizer_sha256=sha256(quantizer))
        if output.exists() or meta.exists(): raise ValueError("Destination déjà créée")
        final.rename(output)
        with meta.open("x",encoding="utf-8") as file: json.dump(result,file,indent=2)
    return result

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

class LocalServerBackend:
    def __init__(self,url="http://127.0.0.1:8080",model="local-llm"):
        parsed=urlparse(url)
        if (parsed.scheme!="http" or parsed.hostname not in ("127.0.0.1","::1")
                or parsed.username or parsed.password or parsed.path not in ("","/")
                or parsed.query or parsed.fragment or not parsed.port):
            raise ValueError("Serveur HTTP loopback explicite requis (127.0.0.1 ou ::1)")
        self.url=url.rstrip("/")+"/v1/chat/completions"
        self.model=model
        self.opener=build_opener(ProxyHandler({}),NoRedirect())
    def reply(self,messages,max_tokens=64):
        if max_tokens<1: raise ValueError("Budget positif requis")
        payload=dict(model=self.model,messages=messages,max_tokens=max_tokens,temperature=0,stream=False)
        request=Request(self.url,data=json.dumps(payload).encode("utf-8"),headers={"Content-Type":"application/json"})
        with self.opener.open(request,timeout=120) as response:
            result=json.load(response)
        answer=result["choices"][0]["message"]["content"]
        if not isinstance(answer,str): raise ValueError("Réponse locale non textuelle")
        return answer
