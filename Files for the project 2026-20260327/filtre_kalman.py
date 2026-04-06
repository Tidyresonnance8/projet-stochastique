import numpy as np
import matplotlib.pyplot as plt


# chargement de fichier
true_data = np.loadtxt('True_data.txt')
observations = np.loadtxt('Observation.txt')
inputs = np.loadtxt('Input.txt')


def filtre_de_kalman(Y, u, dt, mu, b, sigma_v, X_init, P_init):
    """
    Implémente le Filtre de Kalman avec bruit de Laplace sur l'accélération.
    """

    N = len(Y) 
    
    # Traduit s_k+1 = s_k + derivé(s_k)dt
    A = np.array([               
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]])
    # applique l'accélération sur x,y (avec 1/2 dt^2) et sur dev(x) et dev(y) avec dt
    B = np.array([
        [0.5*(dt)**2, 0],
        [0, 0.5*(dt)**2],
        [dt, 0],
        [0, dt]])
    G = B
    # Extrait juste x et y
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]])
    # Bruit de mesure GPS (R): La variance est sigma_v^2 sur x et y 
    R = (sigma_v**2) * np.eye(2) 
    # Bruit de processus Laplace(Q)
    Q = 2 * (b**2) * (G @ np.transpose(G))
    # ça c'est la matrice identitaire
    I = np.eye(4)

    # initialise les tableaux d'historique
    x_hat = np.zeros((N,4,1))
    p = np.zeros((N,4,4))

    # On place les conditions intiales au temps k = 0
    x_hat[0]= X_init
    p[0] = P_init

    
    
    
    for k in range(1,N):
        # prédiction
        x_hat_pred= A @ x_hat[k-1] + B @ u[k].reshape(2,1) + G @ np.array([[mu],[mu]])
        p_pred = A @ p[k-1] @ np.transpose(A) + Q

        # Correction
        K_gain = p_pred @ np.transpose(H) @ np.linalg.inv((H @ p_pred @ np.transpose(H) + R))
        x_hat[k]= x_hat_pred + K_gain @ (Y[k].reshape(2,1) - H @ x_hat_pred)
        p[k] = (I - K_gain @ H) @ p_pred

    # Retournons l'historique complet pour pouvoir tracer tes graphiques
    return x_hat

# On définit les constantes et données
dt_val = 0.1
# Calcule de sigma_v à partir des fichiers
sigma_v_val = np.std(observations - true_data[:, :2])
mu_val = 1.0    # paramètre de Laplace
b_val = 2.0     # paramètre de Laplace


#Conditions initiales
X0 = true_data[0].reshape(4,1)  # Position et vitesse de départ
P0 = np.eye(4) * 0.1  # Petite incertitude initiale


# Appel de la fonction
historique_etats = filtre_de_kalman(
    Y = observations,
    u = inputs,
    dt = dt_val,
    mu = mu_val,
    b = b_val,
    sigma_v = sigma_v_val,
    X_init = X0,
    P_init = P0
)

# Résultat : Positions estimées (X et Y)
pos_estim_x = historique_etats[:, 0, 0]
pos_estim_y = historique_etats[:, 1, 0]

# Extraction des positions
# s_vrai contient les colonnes 0 et 1 de True_data 
s_vrai = true_data[:, :2]
s_estim = historique_etats[:, :2, 0]

# calcule du MSE
erreurs = s_vrai - s_estim

# On clacule la norme
dist_au_carre = np.sum(erreurs**2, axis=1)
mse = np.mean(dist_au_carre)

print(f"Erreur Quadratique Moyenne (MSE) du Filtre de kalman: {mse:.4f}")


# Calcul de l'erreur brute à chaque instant
norme_erreur = np.sqrt(dist_au_carre)

plt.figure(figsize=(10,4))
plt.plot(norme_erreur, label="Erreur de position (m)")
plt.axhline(y=np.sqrt(mse), color='r', linestyle='--', label="RMSE Moyenne")
plt.xlabel("Temps (itérations)")
plt.ylabel("Erreur (mètres)")
plt.title("Évolution de l'erreur d'estimation au cours du temps")
plt.legend()
plt.grid(True)
plt.show()