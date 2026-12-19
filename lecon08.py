"""Lots, périphérique et boucle d'entraînement réutilisable."""
from mini_llm.batching import batch, device, loss_for

if __name__ == "__main__":
    import random
    from lecon06 import Model
    m = Model(256, context=8).to(device())
    x,y = batch([list(range(30))], 8, 2, random.Random(7), device())
    print("Entrées :", x.tolist(), "\nCibles décalées :", y.tolist())
    loss = loss_for(m,x,y)
    loss.backward()
    print(device(), loss.item())
