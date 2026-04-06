import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

mu_vrai = 1
b_vrai = 2
N = np.array([10, 20, 500, 1000])  # tableau NumPy au lieu d'une liste

x = np.linspace(-10, 12, 1000)

# PDF loi de Laplace
pdf_laplace = stats.laplace.pdf(x, loc=mu_vrai, scale=b_vrai)

# Traçage
plt.plot(x, pdf_laplace, label="Laplace", linewidth=2, color="black")

# Une courbe normale par valeur de N
sigma = np.sqrt(2*(b_vrai**2))  # division scalaire, pas de problème
pdf_normale = stats.norm.pdf(x, loc=mu_vrai, scale=sigma)
plt.plot(x, pdf_normale, label="Normale", linestyle="--")

# Décorations
plt.legend()
plt.xlabel("x")
plt.ylabel("Densité de probabilité")
plt.title("Comparaison Laplace vs Normale")
plt.ylim(0, None)
plt.show()