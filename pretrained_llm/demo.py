"""Fixture Transformers miniature créée de zéro, uniquement pour tests hors ligne."""
def tiny_fixture(path,seed=7):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from lecon16 import tiny_model
    from .artifacts import write_manifest
    vocab={"[UNK]":0,"[PAD]":1,"[EOS]":2,"user":3,"assistant":4,"system":5,
           "Bonjour":6,"Salut":7,"Assistant":8,"!":9,":":10,".":11}
    raw=Tokenizer(WordLevel(vocab,unk_token="[UNK]"))
    raw.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
    tokenizer.chat_template="{% for m in messages %}{{ m['role'] + ': ' + m['content'] + ' [EOS] ' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    model=tiny_model(seed,context=128)
    model.config.eos_token_id=2
    model.config.pad_token_id=1
    model.generation_config.eos_token_id=2
    model.generation_config.pad_token_id=1
    model.save_pretrained(path,safe_serialization=True)
    tokenizer.save_pretrained(path)
    write_manifest(path,"synthetic-tiny-fixture",f"{seed:040x}","fixture")
