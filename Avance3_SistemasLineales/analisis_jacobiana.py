"""
SCRIPT 2 - Análisis de la Jacobiana de 500x500

Propósito : verificar los requisitos de los métodos lineales sobre J: simetría, dominancia
            diagonal, norma infinito y radio espectral de I - Q^-1 J, y número de condición. Además comprueba
            que las derivadas escritas a mano coinciden con derivadas numéricas.
Salida     : solo cifras en pantalla (no genera archivos).
Ejecutar   : python 02_analisis_jacobiana.py
"""
import numpy as np

# 1. PARÁMETROS 
Nx, Ny = 50, 5 
N_NODOS = Nx * Ny 
N = 2 * N_NODOS 
V_IN = 1.0 
H = 1.0 
C = H / 8.0 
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


# 4. ANÁLISIS (la J se evalúa en la aproximación inicial) 
def norma_inf(M):
    """Norma infinito: la mayor suma de valores absolutos por filas."""
    return np.abs(M).sum(axis=1).max()


def verificar_jacobiana(Vx, Vy, delta=1e-6):
    """Compara la J escrita a mano con una J numérica (diferencias hacia adelante)."""
    F0, J = construir_sistema(Vx, Vy)
    V0 = campos_a_vector(Vx, Vy)
    J_num = np.zeros_like(J)
    for n in range(N):
        Vp = V0.copy()
        Vp[n] += delta
        Fp, _ = construir_sistema(*vector_a_campos(Vp))
        J_num[:, n] = (Fp - F0) / delta
    return np.max(np.abs(J - J_num))


def radio_espectral(T):
    """Mayor valor absoluto de los valores propios de T."""
    return np.max(np.abs(np.linalg.eigvals(T)))


def main():
    Vx, Vy = aproximacion_inicial()
    F, J = construir_sistema(Vx, Vy)
    n = J.shape[0]
    print("=== ANÁLISIS DE LA JACOBIANA (evaluada en la aproximación inicial) ===")
    print(f"Dimensión: {J.shape} | entradas no nulas: {np.count_nonzero(J)}")
    print(f"Diferencia máxima |J analítica - J numérica| = {verificar_jacobiana(Vx, Vy):.1e}")

    print("\n1) Simetría")
    asim = np.linalg.norm(J - J.T, "fro") / np.linalg.norm(J, "fro")
    print(f"   ||J - J^T||_F / ||J||_F = {asim:.3f}  ({'simétrica' if np.allclose(J, J.T) else 'NO es simétrica'})")

    print("\n2) Dominancia diagonal (|a_ii| frente a la suma del resto de la fila)")
    d = np.abs(np.diag(J))
    fuera = np.abs(J).sum(axis=1) - d
    estricta, igualdad, no_dom = d > fuera + 1e-12, np.abs(d - fuera) <= 1e-12, d < fuera - 1e-12
    print(f"   Total: estricta {estricta.sum()}, igualdad {igualdad.sum()}, no dominante {no_dom.sum()} (de {n})")
    tipos = np.array([tipo_nodo(i, j) for i in range(Nx) for j in range(Ny) for _ in (0, 1)])
    for nombre, mascara in (("frontera", tipos != "interior"), ("interior", tipos == "interior")):
        print(f"   {nombre:9s}: estricta {estricta[mascara].sum():3d}, igualdad {igualdad[mascara].sum():3d}, "
              f"no dominante {no_dom[mascara].sum():3d}  ({mascara.sum()} filas)")

    print("\n3) Norma infinito de I - Q^-1 J  (debe ser < 1 para garantizar convergencia)")
    I = np.eye(n)
    print(f"   Richardson   (Q = I)  : {norma_inf(I - J):.3f}")
    print(f"   Jacobi       (Q = D)  : {norma_inf(I - np.linalg.inv(np.diag(np.diag(J))) @ J):.3f}")
    print(f"   Gauss-Seidel (Q = T_L): {norma_inf(I - np.linalg.inv(np.tril(J)) @ J):.3f}")

    print("\n4) Radio espectral de T = I - Q^-1 J  (mayor |valor propio|; debe ser < 1 para que converja)")
    for nombre, Q in (("Richardson   (Q = I)  ", I), ("Jacobi       (Q = D)  ", np.diag(np.diag(J))),
                      ("Gauss-Seidel (Q = T_L)", np.tril(J))):
        print(f"   {nombre}: {radio_espectral(I - np.linalg.inv(Q) @ J):.3f}")

    print("\n5) Número de condición = (mayor valor singular) / (menor valor singular)")
    print(f"   en norma 2 = {np.linalg.cond(J, 2):.2f} | en norma 1 = {np.linalg.cond(J, 1):.2f} | "
          f"en norma infinito = {np.linalg.cond(J, np.inf):.2f}")

    print("\n6) Ejemplo: fila 12 de J (ecuación en x del nodo (1,1), junto a la entrada)")
    fila = 12
    for col in np.nonzero(J[fila])[0]:
        print(f"   columna {col:3d}: {J[fila, col]: .5f}")
    resto = np.abs(J[fila]).sum() - abs(J[fila, fila])
    print(f"   diagonal = {J[fila, fila]:.4f}  |  suma del resto = {resto:.4f}  ->  "
          f"{'dominante' if J[fila, fila] > resto else 'NO dominante'}")


if __name__ == "__main__":
    main()