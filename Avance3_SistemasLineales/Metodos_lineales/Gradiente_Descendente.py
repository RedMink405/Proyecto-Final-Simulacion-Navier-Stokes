"""
Gradiente descendente aplicado al paso lineal de Newton-Raphson (Avance 3)

Propósito : resolver J dV = -F en cada paso de Newton con Gradiente descendente y contar las
            iteraciones del método lineal. Sistema de 500 incógnitas (vx y vy).
Nota       : Condición teórica: A simétrica y definida positiva (minimiza la forma cuadrática
             (1/2) x^T A x - b^T x). La Jacobiana de este problema NO es simétrica, así que aquí
             no hay garantía teórica: la convergencia observada es un resultado empírico.
Salida     : tabla por paso de Newton (Gradiente descendente): ||F|| y número de iteraciones lineales.
Mapa       : no genera mapa de calor: converge a la misma solución que Gauss-Seidel (método elegido);
            su mapa está en Gauss-Seidel.py. Aquí solo interesa el número de iteraciones.
Ejecutar   : python Gradiente_Descendente.py
"""
import numpy as np

# 1. PARÁMETROS 
Nx, Ny = 50, 5 
N_NODOS = Nx * Ny 
N = 2 * N_NODOS 
V_IN = 1.0 
H = 1.0 
C = H / 8.0 
TOL_NEWTON = 1e-6 
MAX_NEWTON = 50
TOL_LINEAL = 1e-8 
MAX_LINEAL = 20000 
VY_INICIAL = 0.01 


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


# 4. MÉTODO LINEAL: Gradiente descendente 
def metodo_lineal(A, b):
    """Gradiente descendente: x_{k+1} = x_k + alfa_k r_k con el paso óptimo alfa_k."""
    x = np.zeros_like(b)
    r = b - A @ x
    for k in range(MAX_LINEAL):
        if np.linalg.norm(r) < TOL_LINEAL:
            return x, k, True
        Ar = A @ r
        alfa = (r @ r) / (r @ Ar) 
        x = x + alfa * r
        r = r - alfa * Ar
    return x, MAX_LINEAL, False


# 5. NEWTON-RAPHSON CON GRADIENTE DESCENDENTE 
def main():
    Vx, Vy = aproximacion_inicial()
    print(f"Gradiente descendente | tolerancia lineal {TOL_LINEAL:g} | x0 = 0 | vy inicial = {VY_INICIAL}")
    print(f"{'k':>3s} {'||F||':>12s} {'iteraciones lineales':>22s}")
    total = 0
    for k in range(MAX_NEWTON):
        F, J = construir_sistema(Vx, Vy)
        norma_F = np.linalg.norm(F)
        if norma_F < TOL_NEWTON:
            print(f"{k:3d} {norma_F:12.3e} {'---':>22s}")
            print(f"\nNewton-Raphson convergió en {k} pasos | iteraciones lineales en total: {total}")
            return
        dV, it, ok = metodo_lineal(J, -F)             # resolver J dV = -F
        if not ok:
            print(f"{k:3d} {norma_F:12.3e} {'no converge':>22s}")
            print("\nEl método lineal no converge en este paso: Newton se detiene.")
            return
        print(f"{k:3d} {norma_F:12.3e} {it:22d}")
        total += it
        Vx, Vy = vector_a_campos(campos_a_vector(Vx, Vy) + dV)   # V_{k+1} = V_k + dV


if __name__ == "__main__":
    main()