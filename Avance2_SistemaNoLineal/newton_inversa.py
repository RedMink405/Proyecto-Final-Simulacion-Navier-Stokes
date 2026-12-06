"""
SCRIPT 1 - Avance 2: Newton-Raphson con la INVERSA de la Jacobiana (solo vx, vy = 0)

Propósito : resolver el sistema no lineal de 250 ecuaciones sin métodos lineales:
            V_{k+1} = V_k - J(V_k)^{-1} F(V_k).
Salida     : tabla de convergencia en pantalla y el mapa de calor mapa_vx_inversa_log.png (vx en escala logarítmica)
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# 1. PARÁMETROS
Nx, Ny = 50, 5 
N_total = Nx * Ny 
V_IN = 1.0 
H = 1.0 
C = H / 8.0 
TOL_NEWTON = 1e-6 
MAX_NEWTON = 50 
EN_COLAB = "google.colab" in sys.modules 
MOSTRAR_GRAFICAS = EN_COLAB 
VMIN_LOG, VMAX_LOG = 1e-6, 1.0 

def mapeo(i, j):
    """Numeración de nodos: m = i*Ny + j (vecinos verticales a +-1, horizontales a +-Ny)."""
    return i * Ny + j

# 2. CLASIFICACIÓN DE LOS 9 TIPOS DE NODO
VECINOS_ESQUINA = {
    "esq_inf_izq": ((1, 0), (0, 1)),
    "esq_inf_der": ((-1, 0), (0, 1)),
    "esq_sup_izq": ((1, 0), (0, -1)),
    "esq_sup_der": ((-1, 0), (0, -1)),
}


def tipo_nodo(i, j):
    """Devuelve el tipo del nodo (i, j). j = 0 es la fila inferior y j = Ny-1 la superior."""
    izq, der = (i == 0), (i == Nx - 1)
    inf, sup = (j == 0), (j == Ny - 1)
    if inf and izq:
        return "esq_inf_izq"
    if inf and der:
        return "esq_inf_der"
    if sup and izq:
        return "esq_sup_izq"
    if sup and der:
        return "esq_sup_der"
    if izq:
        return "entrada"
    if der:
        return "salida"
    if inf:
        return "pared_inf"
    if sup:
        return "pared_sup"
    return "interior"

# 3. RESIDUO F Y JACOBIANA J 
def construir_sistema_vx(Vx, Vy):
    """Devuelve F (250,) y J (250x250) evaluados en el campo actual."""
    F = np.zeros(N_total)
    J = np.zeros((N_total, N_total))
    for i in range(Nx):
        for j in range(Ny):
            m = mapeo(i, j)
            tipo = tipo_nodo(i, j)

            if tipo == "interior":
                vx, vy = Vx[i, j], Vy[i, j]
                R, L = Vx[i + 1, j], Vx[i - 1, j] 
                U, D = Vx[i, j + 1], Vx[i, j - 1] 
                F[m] = (vx - 0.25 * (R + L + U + D)
                        + C * vx * (R - L) + C * vy * (U - D))
                J[m, m] = 1.0 + C * (R - L)
                J[m, mapeo(i + 1, j)] = -0.25 + C * vx
                J[m, mapeo(i - 1, j)] = -0.25 - C * vx
                J[m, mapeo(i, j + 1)] = -0.25 + C * vy
                J[m, mapeo(i, j - 1)] = -0.25 - C * vy

            elif tipo == "entrada": 
                F[m] = Vx[i, j] - V_IN
                J[m, m] = 1.0

            elif tipo in ("pared_inf", "pared_sup"): 
                F[m] = Vx[i, j]
                J[m, m] = 1.0

            elif tipo == "salida": 
                F[m] = Vx[i, j] - Vx[i - 1, j]
                J[m, m] = 1.0
                J[m, mapeo(i - 1, j)] = -1.0

            else: 
                (di1, dj1), (di2, dj2) = VECINOS_ESQUINA[tipo]
                F[m] = Vx[i, j] - 0.5 * (Vx[i + di1, j + dj1] + Vx[i + di2, j + dj2])
                J[m, m] = 1.0
                J[m, mapeo(i + di1, j + dj1)] = -0.5
                J[m, mapeo(i + di2, j + dj2)] = -0.5
    return F, J

# MAPAS DE CALOR (vx en escala logarítmica; gris = paredes con vx = 0) 
def dibujar_vx_log(ax, campo, extent, paredes_grises):
    """vx en escala logarítmica. Gris solo en las filas de pared (si paredes_grises)."""
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#cfcfcf")
    datos = np.ma.masked_array(np.clip(campo, VMIN_LOG, None)) 
    if paredes_grises:
        pared = np.zeros(campo.shape, dtype=bool)
        pared[:, [0, -1]] = campo[:, [0, -1]] <= 1e-12 
        datos = np.ma.masked_array(datos, mask=pared)
    return ax.imshow(datos.T, cmap=cmap, norm=LogNorm(VMIN_LOG, VMAX_LOG), origin="lower",
                     aspect="auto", extent=extent, interpolation="nearest")


def guardar(fig, archivo):
    fig.savefig(archivo, dpi=250)
    if MOSTRAR_GRAFICAS:
        plt.show()
    plt.close(fig)
    print(f"Mapa guardado: {archivo}")


def mapa_reducido(campo, titulo, archivo):
    """Mapa 50x5."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    im = dibujar_vx_log(ax, campo, [0, Nx, 0, Ny], paredes_grises=True)
    fig.colorbar(im, ax=ax).set_label("Vx (escala logarítmica)", fontsize=9)
    ax.set_title(titulo, fontsize=11, fontweight="bold")
    ax.set_xlabel("Dirección X (celdas)", fontsize=9)
    ax.set_ylabel("Dirección Y (celdas)", fontsize=9)
    ax.tick_params(labelsize=9)
    fig.text(0.01, 0.01, "gris = paredes (Vx = 0)", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    guardar(fig, archivo)


def main():
    # APROXIMACIÓN INICIAL Y FRONTERAS 
    Vx = np.full((Nx, Ny), 0.5)
    Vy = np.zeros((Nx, Ny))              # vy = 0: dato conocido
    Vx[0, :] = V_IN                      # entrada
    Vx[:, 0] = 0.0                       # pared inferior
    Vx[:, -1] = 0.0                      # pared superior

    # BUCLE DE NEWTON-RAPHSON CON LA INVERSA 
    print(f"{'k':>3s} {'||F||':>12s} {'||dV||':>12s}")
    for k in range(MAX_NEWTON):
        F, J = construir_sistema_vx(Vx, Vy)
        norma_F = np.linalg.norm(F)
        if norma_F < TOL_NEWTON:
            print(f"{k:3d} {norma_F:12.3e} {'---':>12s}")
            print("Newton-Raphson convergió.")
            break
        dV = -np.linalg.inv(J) @ F       # corrección: dV = -J^{-1} F
        print(f"{k:3d} {norma_F:12.3e} {np.linalg.norm(dV):12.3e}")
        Vx += dV.reshape(Nx, Ny)         # V_{k+1} = V_k + dV

    print(f"\nPasos de Newton: {k}  |  ||F|| final = {norma_F:.2e}")

    # MAPA DE CALOR 
    mapa_reducido(Vx, "Vx con la inversa de J (Avance 2)", "mapa_vx_inversa_log.png")



if __name__ == "__main__":
    main()
