# Mesures de performance

`python benchmark_inference.py adapted_mini.pt --tokens 32 --repeats 5 --device cpu`
produit un JSON de mesures avec/sans cache KV (échauffement exclu, mêmes graines, nombre de tokens réellement émis et durée). Rien ne garantit que le cache gagne, notamment quand la fenêtre glisse et doit être reconstruite. Ne pas comparer des mesures de machines ou de contextes différents sans le signaler.

`python lecon10.py examples/corpus_demo.jsonl --steps 10 --context 128 --target cpu --metrics bench.jsonl` rapporte un débit de tokens incluant validation et sauvegardes. Pour GPU compatible : `--target cuda --precision bf16` dans un environnement CUDA séparé. CUDA est refusé si absent ; BF16 est refusé si non supporté. Les mesures GPU synchronisent les opérations et rapportent le pic des allocations PyTorch (pas toute la VRAM). Le CPU est le profil CI ; aucune mesure GPU sans matériel réel. Comparer CPU/GPU FP32 puis BF16 à configuration/seed égaux et contrôler les pertes avant d'adopter BF16. Les débits sur le corpus jouet ne sont pas représentatifs d'un entraînement à grande échelle.

## Mesures CI vérifiées
Run [50546274878](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50546274878), révision b94f95989acd5a426704f49620febeee93b90427 : 16 tokens maximum et 3 répétitions. Médianes (tokens/s) : Ubuntu 24.04 sans cache 4 243, avec cache 4 720 ; Windows Server 2025 sans cache 4 641, avec cache 5 091. Ce petit checkpoint de démonstration tient en contexte et ne représente pas les grands modèles. GPU et BF16 non exécutés. Ne pas transformer ces mesures en garantie de performance.
