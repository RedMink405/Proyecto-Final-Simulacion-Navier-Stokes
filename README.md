# Simulación numérica de flujo con Navier-Stokes (Grupo 10)

Simulación 2D estacionaria de un flujo incompresible en un canal simple de 400×40 cm, por
diferencias finitas, sobre una malla reducida de 50×5 nodos (250 nodos, 500 incógnitas: vx y vy).

## Requisitos
Python 3 con `numpy`, `scipy` y `matplotlib`.

## Contenido

### Avance2_SistemaNoLineal

#### newton_inversa.py
Newton-Raphson con la inversa de la Jacobiana (solo vx, 250 incógnitas). Muestra la tabla de ‖F‖ y ‖ΔV‖ por paso y el mapa de calor de vx.

### Avance3_SistemasLineales

#### analisis_jacobiana.py
Analiza la Jacobiana: simetría, dominancia diagonal, normas, radio espectral y número de condición.

#### Metodos_lineales/Gauss-Seidel.py
**Método elegido.** Newton con Gauss-Seidel (500 incógnitas). Muestra la convergencia, el caudal Q(x) y la comparación con y sin método lineal (pasos, diferencia máxima y costo estimado), y genera los mapas de vx y vy.

#### Metodos_lineales/Richardson.py, Jacobi.py, Gradiente_Descendente.py y Gradiente_Conjugado.py
Cada uno se aplica al paso lineal de Newton y solo imprime la convergencia y las iteraciones. No dibujan mapa: su solución coincide con la de Gauss-Seidel (o, en el gradiente conjugado, no existe porque no converge).

### Avance4_Splines

#### interpolacion_splines.py
Interpolación con splines cúbicos naturales de 50×5 a 400×40. Muestra las cifras del sobrepaso y genera los mapas de calor de la malla reducida y la interpolada.