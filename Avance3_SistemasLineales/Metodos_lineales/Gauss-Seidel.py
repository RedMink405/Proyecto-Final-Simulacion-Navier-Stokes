"""
Gauss-Seidel (Q = parte triangular inferior) aplicado al paso lineal de Newton-Raphson (Avance 3)
MÉTODO ELEGIDO: es el único de los cinco que además genera los mapas de calor y la comparación
con el Avance 2.

Propósito : resolver J dV = -F en cada paso de Newton con Gauss-Seidel y contar las
            iteraciones del método lineal. Sistema de 500 incógnitas (vx y vy).
Nota       : Condición de convergencia: radio espectral de T = I - TL^{-1}A menor que 1 (aquí 0,701,
             el menor de los tres métodos de este tipo). Es el método elegido para el proyecto.
             Se implementa con la inversa de TL (matriz densa); una versión por sustitución hacia
             adelante (scipy.linalg.solve_triangular) es más eficiente.
Salida     : tabla por paso de Newton (||F|| e iteraciones lineales), caudal Q(x), comparación con el
            Avance 2 (inversa de J: pasos, diferencia máxima y costo estimado) y los mapas de calor
            mapa_vx_gauss_seidel_log.png y mapa_vy_gauss_seidel.png.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# 1. PARÁMETROS 
Nx, Ny = 50, 5 
N_NODOS = Nx * Ny 
N = 2 * N_NODOS 
N_total = N_NODOS 
V_IN = 1.0 
H = 1.0 
C = H / 8.0 
TOL_NEWTON = 1e-6 
MAX_NEWTON = 50
TOL_LINEAL = 1e-8 
MAX_LINEAL = 20000 
VY_INICIAL = 0.01 
EN_COLAB = "google.colab" in sys.modules 
MOSTRAR_GRAFICAS = EN_COLAB 
VMIN_LOG, VMAX_LOG = 1e-6, 1.0 


def nodo(i, j):
    return i * Ny + j


def ix(i, j):
    """Posición de vx del nodo (i,j) en el vector V (vx y vy van intercaladas)."""
    return 2 * nodo(i, j)


def iy(i, j):
    """Posición de vy del nodo (i,j) en el vector V."""
    return 2 * nodo(i, j) + 1


# 2. LOS 9 TIPOS DE NODO 
VECINOS_ESQUINA = {
    "esq_inf_izq": ((1, 0), (0, 1)),
    "esq_inf_der": ((-1, 0), (0, 1)),
    "esq_sup_izq": ((1, 0), (0, -1)),
    "esq_sup_der": ((-1, 0), (0, -1)),
}


def tipo_nodo(i, j):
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


# 3. RESIDUO F (500) Y JACOBIANA J (500x500) 
def construir_sistema(Vx, Vy):
    F = np.zeros(N)
    J = np.zeros((N, N))
    for i in range(Nx):
        for j in range(Ny):
            rx, ry = ix(i, j), iy(i, j) 
            tipo = tipo_nodo(i, j)

            if tipo == "interior":
                vx, vy = Vx[i, j], Vy[i, j]
                # ecuación en x (4.60) 
                R, L, U, D = Vx[i + 1, j], Vx[i - 1, j], Vx[i, j + 1], Vx[i, j - 1]
                F[rx] = vx - 0.25 * (R + L + U + D) + C * vx * (R - L) + C * vy * (U - D)
                J[rx, ix(i, j)] = 1.0 + C * (R - L)
                J[rx, ix(i + 1, j)] = -0.25 + C * vx
                J[rx, ix(i - 1, j)] = -0.25 - C * vx
                J[rx, ix(i, j + 1)] = -0.25 + C * vy
                J[rx, ix(i, j - 1)] = -0.25 - C * vy
                J[rx, iy(i, j)] = C * (U - D) 
                # ecuación en y (4.61) 
                R, L, U, D = Vy[i + 1, j], Vy[i - 1, j], Vy[i, j + 1], Vy[i, j - 1]
                F[ry] = vy - 0.25 * (R + L + U + D) + C * vx * (R - L) + C * vy * (U - D)
                J[ry, iy(i, j)] = 1.0 + C * (U - D)
                J[ry, iy(i + 1, j)] = -0.25 + C * vx
                J[ry, iy(i - 1, j)] = -0.25 - C * vx
                J[ry, iy(i, j + 1)] = -0.25 + C * vy
                J[ry, iy(i, j - 1)] = -0.25 - C * vy
                J[ry, ix(i, j)] = C * (R - L) 

            elif tipo == "entrada": 
                F[rx] = Vx[i, j] - V_IN
                J[rx, rx] = 1.0
                F[ry] = Vy[i, j]
                J[ry, ry] = 1.0

            elif tipo in ("pared_inf", "pared_sup"): 
                F[rx] = Vx[i, j]
                J[rx, rx] = 1.0
                F[ry] = Vy[i, j]
                J[ry, ry] = 1.0

            elif tipo == "salida": 
                F[rx] = Vx[i, j] - Vx[i - 1, j]
                J[rx, rx] = 1.0
                J[rx, ix(i - 1, j)] = -1.0
                F[ry] = Vy[i, j] - Vy[i - 1, j]
                J[ry, ry] = 1.0
                J[ry, iy(i - 1, j)] = -1.0

            else: 
                (di1, dj1), (di2, dj2) = VECINOS_ESQUINA[tipo]
                a, b = (i + di1, j + dj1), (i + di2, j + dj2)
                F[rx] = Vx[i, j] - 0.5 * (Vx[a] + Vx[b])
                J[rx, rx] = 1.0
                J[rx, ix(*a)] = -0.5
                J[rx, ix(*b)] = -0.5
                F[ry] = Vy[i, j] - 0.5 * (Vy[a] + Vy[b])
                J[ry, ry] = 1.0
                J[ry, iy(*a)] = -0.5
                J[ry, iy(*b)] = -0.5
    return F, J


def campos_a_vector(Vx, Vy):
    V = np.zeros(N)
    for i in range(Nx):
        for j in range(Ny):
            V[ix(i, j)], V[iy(i, j)] = Vx[i, j], Vy[i, j]
    return V


def vector_a_campos(V):
    Vx, Vy = np.zeros((Nx, Ny)), np.zeros((Nx, Ny))
    for i in range(Nx):
        for j in range(Ny):
            Vx[i, j], Vy[i, j] = V[ix(i, j)], V[iy(i, j)]
    return Vx, Vy


def aproximacion_inicial():
    Vx = np.full((Nx, Ny), 0.5)
    Vy = np.full((Nx, Ny), VY_INICIAL)
    Vx[0, :] = V_IN
    Vx[:, 0] = 0.0
    Vx[:, -1] = 0.0
    Vy[0, :] = 0.0
    Vy[:, 0] = 0.0
    Vy[:, -1] = 0.0
    return Vx, Vy


# 4. MÉTODO LINEAL: Gauss-Seidel (Q = parte triangular inferior) 
def metodo_lineal(A, b):
    """Gauss-Seidel: x_{k+1} = x_k + Q^{-1}(b - A x_k) con Q = parte triangular inferior de A."""
    Q_inv = np.linalg.inv(np.tril(A)) 
    x = np.zeros_like(b)
    for k in range(MAX_LINEAL):
        r = b - A @ x
        if np.linalg.norm(r) < TOL_LINEAL:
            return x, k, True
        x = x + Q_inv @ r
    return x, MAX_LINEAL, False


# 5. NEWTON-RAPHSON CON GAUSS-SEIDEL 
def newton_gauss_seidel(imprimir=True):
    """Devuelve Vx, Vy, pasos de Newton, ||F|| final, iteraciones lineales por paso."""
    Vx, Vy = aproximacion_inicial()
    if imprimir:
        print(f"Gauss-Seidel (Q = parte triangular inferior) | tolerancia lineal {TOL_LINEAL:g} | x0 = 0 | vy inicial = {VY_INICIAL}")
        print(f"{'k':>3s} {'||F||':>12s} {'iteraciones lineales':>22s}")
    iters = []
    for k in range(MAX_NEWTON):
        F, J = construir_sistema(Vx, Vy)
        norma_F = np.linalg.norm(F)
        if norma_F < TOL_NEWTON:
            if imprimir:
                print(f"{k:3d} {norma_F:12.3e} {'---':>22s}")
                print(f"\nNewton-Raphson convergió en {k} pasos | iteraciones lineales en total: {sum(iters)}")
            return Vx, Vy, k, norma_F, iters
        dV, it, ok = metodo_lineal(J, -F) 
        if not ok:
            raise RuntimeError("El método lineal no converge")
        if imprimir:
            print(f"{k:3d} {norma_F:12.3e} {it:22d}")
        iters.append(it)
        Vx, Vy = vector_a_campos(campos_a_vector(Vx, Vy) + dV) 
    return Vx, Vy, MAX_NEWTON, norma_F, iters


# AVANCE 2 (solo para comparar): Newton con la inversa de J, 250 incógnitas (solo vx) 
def mapeo(i, j):
    """Numeración de nodos: m = i*Ny + j (vecinos verticales a +-1, horizontales a +-Ny)."""
    return i * Ny + j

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


def newton_avance2():
    """Newton con la inversa de J (sin método lineal)."""
    Vx = np.full((Nx, Ny), 0.5)
    Vy = np.zeros((Nx, Ny))
    Vx[0, :], Vx[:, 0], Vx[:, -1] = V_IN, 0.0, 0.0
    for k in range(MAX_NEWTON):
        F, J = construir_sistema_vx(Vx, Vy)
        if np.linalg.norm(F) < TOL_NEWTON:
            break
        Vx += (-np.linalg.inv(J) @ F).reshape(Nx, Ny)
    return Vx, k, np.linalg.norm(F)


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


def mapa_vy(campo, titulo, archivo):
    m = np.abs(campo).max()
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    im = ax.imshow(campo.T, cmap="coolwarm", vmin=-m, vmax=m, origin="lower", aspect="auto",
                   extent=[0, Nx, 0, Ny], interpolation="nearest")
    fig.colorbar(im, ax=ax).set_label(f"Vy (escala ±{m:.0e})", fontsize=9)
    ax.set_title(titulo, fontsize=11, fontweight="bold")
    ax.set_xlabel("Dirección X (celdas)", fontsize=9)
    ax.set_ylabel("Dirección Y (celdas)", fontsize=9)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    guardar(fig, archivo)



def main():
    # NEWTON + GAUSS-SEIDEL 
    Vx, Vy, pasos, norma, iters = newton_gauss_seidel()
    print(f"max |Vy| final = {np.abs(Vy).max():.1e}")
    print("Caudal Q(x) = suma_j Vx(x, j):", {x: round(float(Vx[x, :].sum()), 4) for x in (0, 1, 2, 4, 8, 16)})

    # COMPARACIÓN CON Y SIN MÉTODO LINEAL (Avance 2 frente a Avance 3) 
    Vx2, pasos2, norma2 = newton_avance2()
    print("\n=== CON Y SIN MÉTODO LINEAL ===")
    print(f"{'':28s} {'Avance 2 (inversa)':>20s} {'Avance 3 (Gauss-Seidel)':>25s}")
    print(f"{'Incógnitas':28s} {N_NODOS:20d} {N:25d}")
    print(f"{'Pasos de Newton':28s} {pasos2:20d} {pasos:25d}")
    print(f"{'Norma final de F':28s} {norma2:20.1e} {norma:25.1e}")
    print(f"Diferencia máxima en Vx entre ambos: {np.max(np.abs(Vx2 - Vx)):.1e}")
    
    # Costo estimado por paso (orden de magnitud, NO es una medición de tiempo)
    rng = np.random.default_rng(1)
    _, J_generica = construir_sistema(rng.uniform(0.1, 1, (Nx, Ny)), rng.uniform(0.01, 0.1, (Nx, Ny)))
    nnz = np.count_nonzero(J_generica)
    it_por_paso = sum(iters) / len(iters)
    print("Costo estimado por paso (estimación, no medición):")
    print(f"   inversa de J (500x500)  ~ n^3 = {N ** 3:.1e} operaciones")
    print(f"   Gauss-Seidel            ~ {it_por_paso:.0f} iteraciones x 3*nnz ({nnz}) = {it_por_paso * 3 * nnz:.1e} operaciones")

    # MAPAS DE CALOR 
    print()
    mapa_reducido(Vx, "Vx con Gauss-Seidel (Avance 3)", "mapa_vx_gauss_seidel_log.png")
    mapa_vy(Vy, "Vy con Gauss-Seidel (Avance 3)", "mapa_vy_gauss_seidel.png")


if __name__ == "__main__":
    main()
