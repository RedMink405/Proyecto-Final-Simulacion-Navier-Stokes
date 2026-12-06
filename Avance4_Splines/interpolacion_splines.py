"""
SCRIPT 3 - Avance 4: interpolación con splines para recuperar el tamaño original (400 x 40)

Propósito : resolver el problema con Newton-Raphson + Gauss-Seidel en la malla reducida 50x5 y
            luego interpolar la solución (Vx y Vy) a la malla original de 400x40 con splines
            cúbicos naturales (scipy.interpolate.CubicSpline, bc_type='natural').
Método    : interpolación en dos etapas (producto tensorial):
            1) a lo largo de x, para cada una de las 5 filas  (50 puntos -> 400)
            2) a lo largo de y, para cada una de las 400 columnas (5 puntos -> 40)
Ubicación : los 50x5 nodos reducidos se colocan de borde a borde del canal
            (x de 0 a 399, y de 0 a 39), así solo se interpola, sin extrapolar,
            y la entrada y las paredes quedan en los bordes.
Salida    : verificaciones en pantalla (rangos, sobrepaso, comparación con interpolación lineal) y los
            mapas de calor mapa_vx_reducida_log.png y mapa_vx_interpolada_log.png
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.interpolate import CubicSpline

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


# 4. GAUSS-SEIDEL (método lineal elegido) 
def gauss_seidel(A, b):
    Q_inv = np.linalg.inv(np.tril(A)) 
    x = np.zeros_like(b)
    for k in range(MAX_LINEAL):
        r = b - A @ x
        if np.linalg.norm(r) < TOL_LINEAL:
            return x, k, True
        x = x + Q_inv @ r
    return x, MAX_LINEAL, False

# 5. NEWTON-RAPHSON EN LA MALLA REDUCIDA (igual que en Gauss-Seidel.py) 
def resolver_malla_reducida():
    Vx, Vy = aproximacion_inicial()
    for k in range(MAX_NEWTON):
        F, J = construir_sistema(Vx, Vy)
        if np.linalg.norm(F) < TOL_NEWTON:
            break
        dV, it, ok = gauss_seidel(J, -F) 
        if not ok:
            raise RuntimeError("Gauss-Seidel no convergió")
        Vx, Vy = vector_a_campos(campos_a_vector(Vx, Vy) + dV)
    print(f"Malla reducida resuelta: {k} pasos de Newton, ||F|| = {np.linalg.norm(F):.2e}")
    return Vx, Vy


# 6. INTERPOLACIÓN CON SPLINE CÚBICO NATURAL 
NX_ORIG, NY_ORIG = 400, 40       # tamaño original


def interpolar(campo):
    """Lleva un campo (50x5) a (400x40): spline natural en x y luego en y."""
    x_nodos = np.linspace(0, NX_ORIG - 1, Nx) 
    y_nodos = np.linspace(0, NY_ORIG - 1, Ny) 
    x_fino = np.arange(NX_ORIG) 
    y_fino = np.arange(NY_ORIG) 
    paso_x = CubicSpline(x_nodos, campo, axis=0, bc_type="natural")(x_fino) 
    paso_y = CubicSpline(y_nodos, paso_x, axis=1, bc_type="natural")(y_fino) 
    return paso_y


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


def mapa_400x40(campo, titulo, archivo, ancho_fig=9.0, alto_fig=3.2):
    fig, ax = plt.subplots(figsize=(ancho_fig, alto_fig))
    im = dibujar_vx_log(ax, campo, [0, NX_ORIG, 0, NY_ORIG], paredes_grises=False)
    fig.colorbar(im, ax=ax).set_label("Vx (escala logarítmica)", fontsize=9)
    ax.set_title(titulo, fontsize=11, fontweight="bold")
    ax.set_xlabel("x (cm)", fontsize=9)
    ax.set_ylabel("y (cm)", fontsize=9)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    guardar(fig, archivo)



def main():
    Vx, Vy = resolver_malla_reducida()
    Vx_fino, Vy_fino = interpolar(Vx), interpolar(Vy)

    # 7a. VERIFICACIONES 
    print(f"\nTamaño: reducida {Vx.shape} -> interpolada {Vx_fino.shape}")
    print(f"Vx reducida   : mín {Vx.min():.4f}  máx {Vx.max():.4f}")
    print(f"Vx interpolada: mín {Vx_fino.min():.4f}  máx {Vx_fino.max():.4f}")
    print(f"Valores negativos de Vx tras interpolar: {(Vx_fino < 0).sum()} de {Vx_fino.size}")
    print(f"Vx en la entrada (x=0), centro del canal: {Vx_fino[0, NY_ORIG // 2]:.4f}")
    print(f"Vx en las paredes (y=0 y y=39), máx |Vx|: {max(abs(Vx_fino[:, 0]).max(), abs(Vx_fino[:, -1]).max()):.2e}")

    x_n = np.linspace(0, NX_ORIG - 1, Nx)
    y_n = np.linspace(0, NY_ORIG - 1, Ny)
    cs_x = CubicSpline(x_n, Vx, axis=0, bc_type="natural")
    en_nodos = CubicSpline(y_n, cs_x(x_n), axis=1, bc_type="natural")(y_n)
    print(f"Error máximo en los nodos reducidos (debe ser ~0): {np.abs(en_nodos - Vx).max():.1e}")

    # 7b. SOBREPASO DEL SPLINE 
    print("\nSobrepaso del spline:")
    print(f"Valores de Vx mayores que 1: {(Vx_fino > 1).sum()}")
    diminutos = (Vx_fino < 0) & (Vx_fino >= -1e-6) 
    grandes = Vx_fino < -1e-6 
    print(f"Negativos con |Vx| < 1e-6: {diminutos.sum()}  (desde x = {np.where(diminutos)[0].min()})")
    xg, yg = np.where(grandes)
    print(f"Negativos por debajo de -1e-6: {grandes.sum()}  (x de {xg.min()} a {xg.max()}, filas y = {sorted(set(yg.tolist()))})")
    imax = tuple(int(v) for v in np.unravel_index(Vx_fino.argmax(), Vx_fino.shape))
    imin = tuple(int(v) for v in np.unravel_index(Vx_fino.argmin(), Vx_fino.shape))
    print(f"Máximo {Vx_fino.max():.4f} en (x, y) = {imax}; mínimo {Vx_fino.min():.4f} en (x, y) = {imin}")
    print(f"Vy interpolada: mín {Vy_fino.min():.1e}  máx {Vy_fino.max():.1e}")
    
    # Comparación con interpolación lineal (no se pasa del rango)
    from scipy.interpolate import RegularGridInterpolator
    lineal = RegularGridInterpolator((x_n, y_n), Vx, method="linear")
    X, Y = np.meshgrid(np.arange(NX_ORIG), np.arange(NY_ORIG), indexing="ij")
    Vx_lineal = lineal(np.stack([X.ravel(), Y.ravel()], axis=1)).reshape(NX_ORIG, NY_ORIG)
    print(f"Interpolación lineal: mín {Vx_lineal.min():.1e}  máx {Vx_lineal.max():.4f}; "
          f"diferencia máxima con el spline: {np.abs(Vx_fino - Vx_lineal).max():.3f}")

    # 8. MAPAS DE CALOR 
    print()
    reducida = np.kron(Vx, np.ones((NX_ORIG // Nx, NY_ORIG // Ny))) 
    mapa_400x40(reducida, "Malla reducida 50×5 (cada bloque = un nodo)", "mapa_vx_reducida_log.png")
    mapa_400x40(Vx_fino, "Interpolada 400×40 (spline cúbico natural)", "mapa_vx_interpolada_log.png")


if __name__ == "__main__":
    main()