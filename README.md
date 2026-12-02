# Efecto de la Decoherencia en el Algoritmo de Grover
### Modelado con Operadores de Kraus y Matrices de Densidad

[![Versión](https://img.shields.io/badge/release-v1.0-A6192E?style=for-the-badge)](#)
[![Python](https://img.shields.io/badge/Python-3.14.7-F47721?style=for-the-badge&logo=python&logoColor=white)](#)
[![Curso](https://img.shields.io/badge/F%C3%ADsica%20Moderna-NRC%2013844-414141?style=for-the-badge)](#)
[![Formato](https://img.shields.io/badge/Estilo-APA%207-1f6feb?style=for-the-badge)](#)

> **Autoras:** Ximena Díaz Ortega (`00546506`) · [`ximena.diaz21@anahuac.mx`](mailto:ximena.diaz21@anahuac.mx)  
> Ana Sofía Calvo Padierna (`00550143`) · [`acalvo@anahuac.mx`](mailto:acalvo@anahuac.mx)  
> **Institución:** Facultad de Ingeniería, Universidad Anáhuac México Norte  
> **Asignatura:** Física Moderna (NRC 13844) — *Prof. Dr. Enrique Zamora Gallardo*

---

> [!IMPORTANT]
> **Resumen del hallazgo principal:** Al introducir decoherencia local por qubit tras cada iteración de Grover, la ventaja cuántica no desaparece de golpe, sino en dos regímenes distintos: la probabilidad de éxito en una sola corrida ($P_1 \ge 0.5$) cae rápido ($p^{\ast}_{1/2} \approx 0.030$ en $N=64$), mientras que el costo esperado reiniciando con parada temprana ($k^{\ast} < k_1$) sigue superando a la búsqueda clásica hasta ruídos mucho mayores ($p_c \approx 0.418$).

---

## ¿Qué hace este proyecto?

En un sistema cuántico aislado, el algoritmo de Grover encuentra un elemento marcado en una base de datos de $N$ estados con $O(\sqrt{N})$ consultas en lugar de $O(N)$. Sin embargo, en procesadores **NISQ** reales, cada iteración acumula ruido que mezcla el estado y debilita la interferencia constructiva.

Este repositorio implementa una **simulación determinista en Python** (sin ruido estadístico de muestreo Monte Carlo) que evoluciona la matriz de densidad $\rho_k$ de tamaño $N \times N$ ($N = 2^n$) y evalúa:

1. **Evolución de la probabilidad de éxito $P(k)$:** Cómo decae el primer pico $(k_1, P_1)$ y cómo se adelanta el punto óptimo de parada para minimizar el costo esperado $C(k) = k / P(k)$.
2. **Degradación estructural del estado:** Caída de la **pureza** $\gamma(\rho_k) = \mathrm{Tr}(\rho_k^2)$ hacia $1/N$ y pérdida de **coherencia** $\mathcal{C}(\rho_k) = \sum_{i \neq j} |\rho_{ij}|$ en la base computacional.
3. **Fronteras operativas y escalamiento ($N = 16$ hasta $N = 1024$):** Cálculo por bisección de los umbrales $p^{\ast}$ y $p_c$ (con y sin consulta de verificación $C_v$) y ajuste de exponentes aparentes de escalamiento.
4. **Contraste multi-canal ($T_1$ vs. $T_2$ vs. Despolarizante):** Comparación entre el canal despolarizante simétrico, el **desfasamiento puro ($T_2$)** y el **amortiguamiento de amplitud ($T_1$)**, demostrando cómo el canal no unital $T_1$ castiga más a estados excitados como $|111111\rangle$ que a $|000000\rangle$ según su peso de Hamming.

---

## Requisitos e instalación

Probado en **Python 3.14.7**, **NumPy 2.5.4** y **Matplotlib 3.11.2**.

```bash
git clone [https://github.com/Ximenadiaz21/grover_fs.git](https://github.com/Ximenadiaz21/grover_fs.git)
cd grover_fs
pip install -r requirements.txt
```