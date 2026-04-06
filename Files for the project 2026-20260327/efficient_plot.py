import numpy as np
import matplotlib.pyplot as plt


mu_vrai = 1
b_vrai = 2

N_values = [10, 50, 200, 1000]
M = 10000

np.random.seed(42)

liste_var_mu = []
liste_var_b = []
liste_var_crlb = []

for N in N_values:
    mu_hats = []
    b_hats = []
    for _ in range(M):
        echantillon = np.random.laplace(loc=mu_vrai, scale=b_vrai, size=N) # correspond à wi
        mu_hat = np.median(echantillon)
        b_hat = np.mean(abs(echantillon - mu_hat))
        mu_hats.append(mu_hat)
        b_hats.append(b_hat)

    variance_mu = np.var(mu_hats)
    variance_b = np.var(b_hats)
    crlb = (b_vrai)**2/N

    liste_var_mu.append(variance_mu)
    liste_var_b.append(variance_b)
    liste_var_crlb.append(crlb)

print(f"--- Simulation avec N = {N} ---")
print(f"Vrai mu = {mu_vrai}, Vrai b = {b_vrai}")
print(f"Voici les {N} premières rafales de vent générées :")
print(echantillon)
print(f"N={N:5d} | Var(μ̂) = {variance_mu:.5f} | Var(b̂) = {variance_b:.5f} | CRLB = {crlb:.5f}")

# ------------ Traçage du Graphique ------------
plt.figure(figsize=(12,5))

#Graphique pour mu
plt.subplot(1,2,1)
plt.plot(N_values, liste_var_mu, 'bo-', label="Var(μ̂)")
plt.plot(N_values, liste_var_crlb, 'r--', label="CRLB")
plt.xlabel("N")
plt.ylabel("Variance")
plt.title("Convergence de μ̂ vers la CRLB")
plt.legend()

#Graphique pour b
plt.subplot(1,2,2)
plt.plot(N_values, liste_var_b, 'go-', label="Var(b^)")
plt.plot(N_values, liste_var_crlb, 'r--', label="CRLB")
plt.xlabel("N")
plt.ylabel("Variance")
plt.title("Convergence de b^ vers la CRLB")

plt.show()     