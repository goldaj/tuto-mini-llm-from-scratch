"""Analyse comparative, après notation réelle uniquement."""
from mini_llm.evaluation import CRITERIA,score,MIN_SCENARIOS

def paired_report(rows,key,baseline,candidate,min_scenarios=MIN_SCENARIOS):
    report=score(rows,key,min_scenarios=min_scenarios)
    models=report["human_scores"]
    if baseline==candidate or baseline not in models or candidate not in models:
        raise ValueError("Référence et candidat distincts et présents requis")
    delta={c:models[candidate]["means"][c]-models[baseline]["means"][c] for c in CRITERIA}
    enough=report["scenarios"]>=min_scenarios
    return dict(report,baseline=baseline,candidate=candidate,delta=delta,
                review_gate=bool(enough and models[candidate]["threshold_met"] and
                                 all(v>=0 for v in delta.values()) and any(v>0 for v in delta.values())),
                caveat="Critère pédagogique provisoire : pas de preuve statistique ni de décision automatique.")
