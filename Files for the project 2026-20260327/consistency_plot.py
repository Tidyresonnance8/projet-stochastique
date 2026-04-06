import numpy as np
import matplotlib.pyplot as plt

mu_vrai = 1
b_vrai = 2

N_value = [10, 50, 200, 1000] # je choisis N = 10 pour le moment
M = 500

# Génération des données suivant Laplace(mu_vrai,b_vrai)
np.random.seed(42)

resultat_mu = []
resultat_b = []
for N in N_value:
    mu_hats = []
    b_hats = []
    for _ in range(M):
        echantillon = np.random.laplace(loc=mu_vrai, scale=b_vrai, size=N) # correspond à wi
        mu_hat = np.median(echantillon)
        b_hat = np.mean(abs(echantillon - mu_hat))
        mu_hats.append(mu_hat)
        b_hats.append(b_hat)
    resultat_mu.append(mu_hats)
    resultat_b.append(b_hats)

print(f"--- Simulation avec N = {N} ---")
print(f"Vrai mu = {mu_vrai}, Vrai b = {b_vrai}")
print(f"Voici les {N} premières rafales de vent générées :")
print(echantillon)
print(f"voici le resultat de mu : {resultat_mu}, et le resultat de b : {resultat_b}")

# ------------ Traçage du Graphique ------------
plt.figure(figsize=(12,5))

#Graphique pour mu
plt.subplot(1,2,1)
plt.boxplot(resultat_mu, labels=N_value)
plt.axhline(y=mu_vrai, color='r', linestyle='--')
plt.title("Convergence de mu_hat")

#Graphique pour b
plt.subplot(1,2,2)
plt.boxplot(resultat_b, labels=N_value)
plt.axhline(y=b_vrai, color='r', linestyle='--')
plt.title("Convergence de b_hat")

plt.show()