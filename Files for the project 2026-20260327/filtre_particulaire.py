import numpy as np
import matplotlib.pyplot as plt
import random


def filtre_particulaire(dt, N_Iter, Np, mu_w, b_w, sigma_v2, mu_pos_init, var_pos_init, mu_vel_init, Y, var_vel_init, u):
    # Echantillonnage de la position et de la vitesse chacun de taille N(10,50) et N(10,10)
    positions = np.random.normal(loc=mu_pos_init, scale=np.sqrt(var_pos_init), size=(Np,2))
    vitesses = np.random.normal(loc=mu_vel_init, scale=np.sqrt(var_vel_init), size=(Np,2))

    # Construction de la matrice des particules
    particules = np.hstack((positions, vitesses))

    # on initialise la position initiale
    x_hat = np.zeros((N_Iter,4))

    for k in range(N_Iter):
        # prédiction
        wind = np.random.laplace(loc=mu_w, scale=b_w, size=(Np,2))
        acc_pos = 0.5 * (dt**2) * (wind + u[k])
        acc_vit = dt * (wind + u[k])

        particules[:, 0:2] += particules[:, 2:4] * dt + acc_pos
        particules[:, 2:4] += acc_vit
        
        # on utilise la mésure spécifique à l'instant k
        residus = particules[:, 0:2] - Y[k]
        pdf = (1/np.sqrt(2*np.pi*sigma_v2)) * np.exp(-0.5 * residus**2 / sigma_v2)

        weights = pdf[:, 0] * pdf[:, 1]

        # on normalise les poids
        weights /= np.sum(weights)

        # On réechantillonne
        indices = random.choices(range(Np), weights=weights, k=Np)
        particules = particules[indices]

        # on enregistre la moyeene des particules
        x_hat[k] = particules.mean(axis=0)

    return x_hat

# Appel des différents fichiers
data_vrai = np.loadtxt('True_data.txt')
data_obs = np.loadtxt('Observation.txt')
data_input = np.loadtxt('Input.txt')

Y_mesures = data_obs
u_commandes = data_input
positions_reelles = data_vrai[:, :2]  # uniquement x et y pour le calcul du MSE

# Constantes imposées par l'énoncé
dt_val= 0.1
N_Iter_val= 100
Np_val = 1000

# Paramètres de Laplace (Vent)
mu_w_val = 1
b_w_val = 1

# Paramètres GPS (Mesure)
sigma_v2_val = 1

# Paramètres d'initialisation (Loi Normale)
mu_pos_init_val = 10
var_pos_init_val = 50
mu_vel_init_val = 10
var_vel_init_val = 10

# Exécution du filtre 
etat_estime = filtre_particulaire(
    dt = dt_val,
    N_Iter = N_Iter_val,
    Np = Np_val,
    mu_w = mu_w_val,
    b_w = b_w_val,
    sigma_v2 = sigma_v2_val,
    mu_pos_init=mu_pos_init_val,
    var_pos_init=var_pos_init_val,
    mu_vel_init=mu_vel_init_val,
    var_vel_init=var_vel_init_val,
    Y = Y_mesures,
    u=u_commandes
)

plt.figure(figsize=(10,6))

# Vérité terrain ( colonnes 0 et 1 de True_data)
plt.plot(positions_reelles[:, 0], positions_reelles[:, 1], 'k-', label="Trajectoire Réelle")

# Observations GPS (très bruitées)
plt.scatter(Y_mesures[:, 0], Y_mesures[:, 1], c='red', s=5, alpha=0.3, label="GPS bruité")

# Estimation de votre Filtre Particulaire
plt.plot(etat_estime[:, 0], etat_estime[:, 1], 'g--', label="Filtre Particulaire")

plt.xlabel("Position X (m)")
plt.ylabel("Position Y (m)")
plt.title("Suivi du bateau : Réalité vs Estimation")
plt.legend()
plt.grid(True)
plt.show()