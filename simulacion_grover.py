"""
Simulación del algoritmo de Grover con canal despolarizante local y comparativa multi-canal
(operadores de Kraus) - Versión v1.2.
Genera las 5 tablas (CSV) y las 5 figuras en PDF para el reporte de Física Moderna.

Uso:
    python simulacion_grover.py
"""

import csv
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

# Matrices de Pauli e identidad de 1 qubit (para validación y canales de Kraus)
I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def aplicar_grover(rho, marcado=-1):
    """Aplica una iteración ideal G * rho * G^dagger. Por defecto el marcado es |1...1>."""
    N = rho.shape[0]
    r = rho.copy()
    # 1. Oráculo Uw: invierte el signo de la fila y columna del elemento marcado
    r[marcado, :] *= -1.0
    r[:, marcado] *= -1.0
    # 2. Difusión Us = (2/N)J - I: inversión respecto a la media
    r = (2.0 / N) * np.sum(r, axis=0, keepdims=True) - r
    r = (2.0 / N) * np.sum(r, axis=1, keepdims=True) - r
    return r


def canal_despolarizante_local(rho, n, p):
    """Aplica el canal despolarizante a cada qubit mediante traza parcial."""
    if p == 0.0:
        return rho
    lam = 1.0 - (4.0 * p / 3.0)
    N = 2**n
    tensor = rho.reshape([2] * (2 * n))
    for q in range(n):
        idx00 = [slice(None)] * (2 * n)
        idx11 = [slice(None)] * (2 * n)
        idx01 = [slice(None)] * (2 * n)
        idx10 = [slice(None)] * (2 * n)
        idx00[q], idx00[n + q] = 0, 0
        idx11[q], idx11[n + q] = 1, 1
        idx01[q], idx01[n + q] = 0, 1
        idx10[q], idx10[n + q] = 1, 0

        b00 = tensor[tuple(idx00)]
        b11 = tensor[tuple(idx11)]
        traza_q = b00 + b11

        nuevo = np.empty_like(tensor)
        nuevo[tuple(idx00)] = lam * b00 + 0.5 * (1.0 - lam) * traza_q
        nuevo[tuple(idx11)] = lam * b11 + 0.5 * (1.0 - lam) * traza_q
        nuevo[tuple(idx01)] = lam * tensor[tuple(idx01)]
        nuevo[tuple(idx10)] = lam * tensor[tuple(idx10)]
        tensor = nuevo
    return tensor.reshape(N, N)


def aplicar_canal_kraus_local(rho, n, kraus_ops):
    """Aplica operadores de Kraus 2x2 arbitrarios a cada qubit usando tensores de 2n índices."""
    N = 2**n
    tensor = rho.reshape([2] * (2 * n))
    for q in range(n):
        nuevo = np.zeros_like(tensor)
        for K in kraus_ops:
            t1 = np.tensordot(K, tensor, axes=([1], [q]))
            t1 = np.moveaxis(t1, 0, q)
            t2 = np.tensordot(t1, K.conj(), axes=([n + q], [1]))
            t2 = np.moveaxis(t2, -1, n + q)
            nuevo += t2
        tensor = nuevo
    return tensor.reshape(N, N)


def validar_kraus_completitud(kraus_ops):
    """Verifica la relación de completitud sum(K^dagger K) = I."""
    suma = sum(K.conj().T @ K for K in kraus_ops)
    err = float(np.max(np.abs(suma - I2)))
    assert err < 1e-12, f"Falló completitud de Kraus: error={err:.2e}"


def verificar_kraus_1qubit(p=0.15):
    """Comprueba que la suma de los 4 operadores de Kraus coincide con lambda*rho + (1-lambda)*I/2."""
    psi = np.array([np.sqrt(0.3), np.sqrt(0.7) * 1j], dtype=np.complex128)
    rho = np.outer(psi, psi.conj())
    kraus = [np.sqrt(1.0 - p) * I2] + [np.sqrt(p / 3.0) * M for M in (X, Y, Z)]
    rho_kraus = sum(K @ rho @ K.conj().T for K in kraus)
    lam = 1.0 - 4.0 * p / 3.0
    rho_canal = lam * rho + (1.0 - lam) * (I2 / 2.0)
    return float(np.max(np.abs(rho_kraus - rho_canal)))


def simular(n, p, k_max, validar=False):
    """Evoluciona rho_k durante k_max iteraciones y devuelve P(k), pureza, coherencia y errores."""
    N = 2**n
    rho = np.full((N, N), 1.0 / N, dtype=np.float64)
    probs = [rho[-1, -1]]
    purezas = [np.sum(rho * rho)]
    coherencias = [np.sum(np.abs(rho)) - np.sum(np.abs(np.diag(rho)))]
    err_traza = 0.0
    err_herm = 0.0
    min_eval = 1.0

    for _ in range(k_max):
        rho = aplicar_grover(rho)
        rho = canal_despolarizante_local(rho, n, p)
        if validar:
            err_traza = max(err_traza, abs(np.trace(rho) - 1.0))
            err_herm = max(err_herm, np.max(np.abs(rho - rho.T)))
            min_eval = min(min_eval, float(np.min(np.linalg.eigvalsh(rho))))
        probs.append(rho[-1, -1])
        purezas.append(np.sum(rho * rho))
        coherencias.append(np.sum(np.abs(rho)) - np.sum(np.abs(np.diag(rho))))

    return (
        np.array(probs),
        np.array(purezas),
        np.array(coherencias),
        rho,
        err_traza,
        err_herm,
        min_eval,
    )


def metricas_resumen(n, p):
    """Calcula (k1, P1, k*, C*, k_v*, C_v*) para un registro de n qubits y ruido p."""
    N = 2**n
    k_max = int(np.ceil(1.6 * (np.pi / 4.0) * np.sqrt(N))) + 2
    probs, _, _, _, _, _, _ = simular(n, p, k_max)

    k1 = k_max
    for k in range(1, k_max):
        if probs[k] >= probs[k - 1] and probs[k] >= probs[k + 1]:
            k1 = k
            break
    P1 = float(probs[k1])

    ks = np.arange(1, k_max + 1)
    C = ks / probs[1:]
    Cv = (ks + 1) / probs[1:]
    idx_c = int(np.argmin(C))
    idx_v = int(np.argmin(Cv))
    return k1, P1, int(ks[idx_c]), float(C[idx_c]), int(ks[idx_v]), float(Cv[idx_v])


def biseccion(funcion, a, b, iteraciones=14):
    """Bisección para una función decreciente en [a, b] con verificación de cambio de signo."""
    fa, fb = funcion(a), funcion(b)
    assert fa > 0 and fb < 0, f"Sin cambio de signo en [{a}, {b}]: f(a)={fa}, f(b)={fb}"
    for _ in range(iteraciones):
        medio = 0.5 * (a + b)
        if funcion(medio) > 0:
            a = medio
        else:
            b = medio
    return 0.5 * (a + b)


def kraus_canales(p):
    """Operadores de Kraus de 1 qubit: despolarizante, desfasamiento puro y amortiguamiento de amplitud."""
    return {
        "Despolarizante": [np.sqrt(1.0 - p) * I2] + [np.sqrt(p / 3.0) * M for M in (X, Y, Z)],
        "Desfasamiento puro": [np.sqrt(1.0 - p) * I2, np.sqrt(p) * Z],
        "Amortiguamiento de amplitud": [
            np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - p)]], dtype=np.complex128),
            np.array([[0.0, np.sqrt(p)], [0.0, 0.0]], dtype=np.complex128),
        ],
    }


def metricas_canal(n, ops, marcado, max_k=14):
    """Devuelve (k1, P1, k*, C*) para un canal de Kraus local y un elemento marcado dado."""
    validar_kraus_completitud(ops)
    N = 2**n
    rho = np.full((N, N), 1.0 / N, dtype=np.complex128)
    probs = [float(np.real(rho[marcado, marcado]))]
    for _ in range(max_k):
        rho = aplicar_grover(rho, marcado)
        rho = aplicar_canal_kraus_local(rho, n, ops)
        assert abs(np.trace(rho) - 1.0) < 1e-12, "Falló preservación de traza en Kraus"
        assert np.max(np.abs(rho - rho.conj().T)) < 1e-12, "Falló hermiticidad en Kraus"
        probs.append(float(np.real(rho[marcado, marcado])))
    probs = np.array(probs)

    k1 = max_k
    for k in range(1, max_k):
        if probs[k] >= probs[k - 1] and probs[k] >= probs[k + 1]:
            k1 = k
            break
    costos = np.arange(1, max_k + 1) / probs[1:]
    idx = int(np.argmin(costos))
    return k1, float(probs[k1]), idx + 1, float(costos[idx])


def ejecutar_comparativa_canales(n=6, p=0.05, max_k=14):
    """Compara despolarizante, desfasamiento puro (T2) y amortiguamiento de amplitud (T1)."""
    N = 2**n
    canales = [
        ("Despolarizante", kraus_canales(p)["Despolarizante"]),
        ("Desfasamiento puro ($T_2$)", kraus_canales(p)["Desfasamiento puro"]),
        ("Amortiguamiento de amplitud ($T_1$)", kraus_canales(p)["Amortiguamiento de amplitud"]),
    ]
    filas_t4 = []
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ks = np.arange(max_k + 1)
    print(f"\n--- Comparativa multi-canal (N={N}, p={p}) ---")
    for nombre, ops in canales:
        validar_kraus_completitud(ops)
        rho = np.full((N, N), 1.0 / N, dtype=np.complex128)
        probs = [float(np.real(rho[-1, -1]))]
        for _ in range(max_k):
            rho = aplicar_grover(rho)
            rho = aplicar_canal_kraus_local(rho, n, ops)
            assert abs(np.trace(rho) - 1.0) < 1e-12, "Falló preservación de traza en Kraus"
            assert np.max(np.abs(rho - rho.conj().T)) < 1e-12, "Falló hermiticidad en Kraus"
            probs.append(float(np.real(rho[-1, -1])))
        probs = np.array(probs)
        k1 = max_k
        for k in range(1, max_k):
            if probs[k] >= probs[k - 1] and probs[k] >= probs[k + 1]:
                k1 = k
                break
        P1 = float(probs[k1])
        costos = np.arange(1, max_k + 1) / probs[1:]
        idx_c = int(np.argmin(costos))
        k_star, C_star = idx_c + 1, float(costos[idx_c])
        filas_t4.append([nombre, k1, round(P1, 3), k_star, round(C_star, 2)])
        print(f"{nombre:38s} | k1={k1} | P1={P1:.3f} | k*={k_star} | C*={C_star:.2f}")
        ax.plot(ks, probs, marker="o", ms=3.5, lw=1.5, label=nombre)

    ax.axhline(1.0 / N, color="black", ls="--", lw=1.0, label="$1/N$")
    ax.set_xlabel("Iteraciones $k$")
    ax.set_ylabel("Probabilidad de éxito $P(k)$")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("figura5_canales.pdf")
    plt.close()

    with open("tabla4_canales.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Canal", "k1", "P1", "k_star", "C_star"])
        w.writerows(filas_t4)


def ejecutar_comparativa_blancos(n=6, p=0.05, max_k=14):
    """Compara canales por peso de Hamming, línea base T1 sin Grover (G=I) e igual coherencia."""
    N = 2**n
    marcados = [0, 2 ** (n // 2) - 1, N - 1]
    filas = []
    print(f"\n--- Dependencia del elemento marcado (N={N}, p={p}) ---")
    for m in marcados:
        etiqueta = format(m, f"0{n}b")
        peso = bin(m).count("1")
        for nombre, ops in kraus_canales(p).items():
            k1, P1, k_star, C_star = metricas_canal(n, ops, m, max_k)
            filas.append([etiqueta, peso, nombre, p, k1, round(P1, 3), k_star, round(C_star, 2)])
            print(f"|{etiqueta}> | {nombre:28s} | k1={k1} | P1={P1:.3f} | k*={k_star} | C*={C_star:.2f}")

    # Línea base T1 sin iteraciones de Grover (G = I) sobre |0...0>
    p0_k5 = (1.0 - 0.5 * (1.0 - p) ** 5) ** n
    p0_k14 = (1.0 - 0.5 * (1.0 - p) ** 14) ** n
    print(f"\nLínea base T1 sin Grover (|{'0'*n}>): k=5 -> {p0_k5:.3f} | k=14 -> {p0_k14:.3f}")

    # Igual factor de coherencia lambda = 1 - 4p/3
    lam = 1.0 - 4.0 * p / 3.0
    p_equiv = {
        "Despolarizante": p,
        "Desfasamiento puro": (1.0 - lam) / 2.0,
        "Amortiguamiento de amplitud": 1.0 - lam**2,
    }
    print(f"\n--- Igual factor de coherencia lambda={lam:.4f} (marcado |{'1'*n}>) ---")
    for nombre, p_eq in p_equiv.items():
        ops = kraus_canales(p_eq)[nombre]
        k1, P1, k_star, C_star = metricas_canal(n, ops, N - 1, max_k)
        filas.append(
            ["1" * n, n, nombre + " (lambda igual)", round(p_eq, 4), k1, round(P1, 3), k_star, round(C_star, 2)]
        )
        print(f"{nombre:28s} | p'={p_eq:.4f} | k1={k1} | P1={P1:.3f} | k*={k_star} | C*={C_star:.2f}")

    with open("tabla5_blancos.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["marcado", "peso_hamming", "canal", "p", "k1", "P1", "k_star", "C_star"])
        w.writerows(filas)


def main():
    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy: {np.__version__} | Matplotlib: {matplotlib.__version__}")
    print(f"Validación Kraus 1 qubit (p=0.15): error = {verificar_kraus_1qubit():.2e}")

    _, _, _, rho_mix, _, _, _ = simular(4, 0.75, 1)
    err_mix = np.max(np.abs(rho_mix - np.eye(16) / 16.0))
    assert err_mix < 1e-15, f"Falló límite p=3/4 -> I/N: error={err_mix:.2e}"
    print(f"Validación p=3/4 -> I/N (N=16): error = {err_mix:.2e}\n")

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 11,
        "legend.fontsize": 8,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    ps_lista = [0, 0.01, 0.05, 0.1, 0.2]

    # Tabla 1 y Figura 1 (Figura 3 en el artículo)
    filas_t1 = []
    max_err_tr, max_err_h, global_min_eval = 0.0, 0.0, 1.0
    fig, ejes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, (n, kmax) in zip(ejes, [(4, 8), (6, 14)]):
        N = 2**n
        ks = np.arange(kmax + 1)
        for p in ps_lista:
            P, _, _, _, err_tr, err_h, min_ev = simular(n, p, kmax, validar=True)
            assert err_tr < 1e-12 and err_h < 1e-12 and min_ev >= -1e-12, "Falló validación física de rho"
            max_err_tr = max(max_err_tr, err_tr)
            max_err_h = max(max_err_h, err_h)
            global_min_eval = min(global_min_eval, min_ev)
            if p == 0:
                theta = np.arcsin(1.0 / np.sqrt(N))
                err_ideal = np.max(np.abs(P - np.sin((2 * ks + 1) * theta) ** 2))
                print(f"Validación ideal N={N}: error máx = {err_ideal:.2e}")
            k1, P1, k_star, C_star, _, _ = metricas_resumen(n, p)
            filas_t1.append([N, p, k1, round(P1, 3), k_star, round(C_star, 2), (N + 1) / 2])
            ax.plot(ks, P, marker="o", ms=3.5, lw=1.4, label=f"$p={p}$")
        ax.axhline(1.0 / N, color="black", ls="--", lw=1.0, label="$1/N$")
        ax.set_title(f"$N={N}$ ($n={n}$)")
        ax.set_xlabel("Iteraciones $k$")
        ax.set_ylabel("$P(k)$")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    print(f"Validaciones base (N=16,64): err_tr={max_err_tr:.2e}, err_h={max_err_h:.2e}, min_eval={global_min_eval:.2e}")
    plt.tight_layout()
    plt.savefig("figura1_probabilidad.pdf")
    plt.close()

    with open("tabla1_principal.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "p", "k1", "P1", "k_star", "C_star", "clasico"])
        w.writerows(filas_t1)

    # Figura 2: Pureza y coherencia (Figura 4 en el artículo)
    fig, ejes = plt.subplots(2, 2, figsize=(9.2, 6.0))
    for fila, (n, kmax) in enumerate([(4, 8), (6, 14)]):
        N = 2**n
        ks = np.arange(kmax + 1)
        coh_max = 0.0
        for p in ps_lista:
            _, pur, coh, _, _, _, _ = simular(n, p, kmax)
            coh_max = max(coh_max, float(np.max(coh)))
            ejes[fila, 0].plot(ks, pur, lw=1.5, label=f"$p={p}$")
            ejes[fila, 1].plot(ks, coh, lw=1.5, label=f"$p={p}$")
        ejes[fila, 1].set_ylim(0, coh_max * 1.18)
        ejes[fila, 0].axhline(1.0 / N, color="gray", ls=":", lw=1.0, label="$1/N$")
        ejes[fila, 0].set_title(f"Pureza ($N={N}$)")
        ejes[fila, 0].set_ylabel(r"$\gamma(\rho_k) = \mathrm{Tr}(\rho_k^2)$")
        ejes[fila, 1].set_title(f"Coherencia ($N={N}$)")
        ejes[fila, 1].set_ylabel(r"$\mathcal{C}_{l_1}(\rho_k)$")
        for col in range(2):
            ejes[fila, col].set_xlabel("Iteraciones $k$")
            ejes[fila, col].grid(alpha=0.25)
            loc = "center right" if col == 0 else "upper right"
            ejes[fila, col].legend(frameon=False, ncol=2, loc=loc, fontsize=7.5)
    plt.tight_layout()
    plt.savefig("figura2_pureza_coherencia.pdf")
    plt.close()

    # Figura 3: Costo esperado mínimo C* y C_v* vs p (Figura 5 en el artículo)
    p_grid = np.linspace(0.0, 0.6, 61)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for n, color in [(4, "tab:blue"), (6, "tab:orange")]:
        N = 2**n
        res = [metricas_resumen(n, p) for p in p_grid]
        costos = [r[3] for r in res]
        costos_v = [r[5] for r in res]
        ax.plot(p_grid, costos, color=color, lw=1.8, label=rf"Grover $C^*$ ($N={N}$)")
        ax.plot(p_grid, costos_v, color=color, ls="-.", lw=1.4, label=rf"Grover $C_v^*$ c/verif. ($N={N}$)")
        ax.axhline(
            (N + 1) / 2.0,
            color=color,
            ls="--",
            lw=1.2,
            alpha=0.8,
            label=rf"Clásico $N={N}$ ($(N+1)/2={(N+1)/2:.1f}$)",
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_yticks([2, 5, 10, 20, 30, 50, 100])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(top=150)
    ax.set_xlabel("Probabilidad de error $p$ por qubit y por iteración")
    ax.set_ylabel(r"Consultas esperadas mínimas ($C^*$ y $C_v^*$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=7.5)
    plt.tight_layout()
    plt.savefig("figura3_costo.pdf")
    plt.close()

    # Tabla 2: Umbrales por bisección (N=8 a 256) con verificación numérica de monotonía (31 pts)
    filas_t2 = []
    malla_mono = np.linspace(0.0, 0.75, 31)
    for n in range(3, 9):
        N = 2**n
        clasico = (N + 1) / 2.0
        res_m = [metricas_resumen(n, p) for p in malla_mono]
        P_m = [r[1] for r in res_m]
        C_m = [r[3] for r in res_m]
        Cv_m = [r[5] for r in res_m]
        assert all(P_m[i] >= P_m[i + 1] - 1e-12 for i in range(len(P_m) - 1)), f"P_max no monótona en N={N}"
        assert all(C_m[i] <= C_m[i + 1] + 1e-12 for i in range(len(C_m) - 1)), f"C* no monótona en N={N}"
        assert all(Cv_m[i] <= Cv_m[i + 1] + 1e-12 for i in range(len(Cv_m) - 1)), f"C_v* no monótona en N={N}"

        pc = biseccion(lambda p: clasico - metricas_resumen(n, p)[3], 0.0, 0.75)
        pc_v = biseccion(lambda p: clasico - metricas_resumen(n, p)[5], 0.0, 0.75)
        p_50 = biseccion(lambda p: metricas_resumen(n, p)[1] - 0.5, 0.0, 0.3)
        p_67 = biseccion(lambda p: metricas_resumen(n, p)[1] - 2.0 / 3.0, 0.0, 0.3)
        filas_t2.append([N, round(pc, 3), round(pc_v, 3), round(p_50, 4), round(p_67, 4)])

    with open("tabla2_umbrales.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "p_c", "p_c_verif", "p_star_1/2", "p_star_2/3"])
        w.writerows(filas_t2)

    # Tabla 3 (con C* y C_v*) y Figura 4 (Figura 6 en el artículo): Escalamiento N=16 a 1024
    ns_escala = [4, 5, 6, 7, 8, 9, 10]
    Ns_escala = np.array([2**n for n in ns_escala], dtype=float)
    filas_t3 = []
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for p in ps_lista:
        c_vals = []
        fila_c = [p, "C* (k*)"]
        fila_cv = [p, "Cv* (kv*)"]
        for n in ns_escala:
            _, _, k_star, C_star, kv_star, Cv_star = metricas_resumen(n, p)
            c_vals.append(C_star)
            fila_c.append(f"{C_star:.2f} ({k_star})")
            fila_cv.append(f"{Cv_star:.2f} ({kv_star})")
        filas_t3.append(fila_c)
        filas_t3.append(fila_cv)
        alpha = np.polyfit(np.log(Ns_escala), np.log(c_vals), 1)[0]
        ax.loglog(
            Ns_escala,
            c_vals,
            marker="o",
            ms=4,
            lw=1.5,
            label=f"$p={p}$ ($\\alpha\\approx{alpha:.2f}$)",
        )
    ax.loglog(Ns_escala, (Ns_escala + 1) / 2.0, "k--", lw=1.4, label="Clásico $(N+1)/2$")
    ax.loglog(Ns_escala, np.sqrt(Ns_escala), "k:", lw=1.1, label=r"Referencia $\sqrt{N}$")
    ax.set_xlabel("Tamaño de la base de datos $N$")
    ax.set_ylabel("Consultas esperadas mínimas $C^*$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig("figura4_escalamiento.pdf")
    plt.close()

    with open("tabla3_escalamiento.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p", "metrica"] + [f"N={2**n}" for n in ns_escala])
        w.writerows(filas_t3)

    # Tabla 4 y Figura 5 (Figura 7 en el artículo): Comparativa multi-canal
    ejecutar_comparativa_canales(n=6, p=0.05, max_k=14)

    # Validación cruzada entre ruta cerrada (Tabla 1) y Kraus general (Tabla 4) en N=64, p=0.05
    k1_c, P1_c, ks_c, Cs_c, _, _ = metricas_resumen(6, 0.05)
    k1_k, P1_k, ks_k, Cs_k = metricas_canal(6, kraus_canales(0.05)["Despolarizante"], 63, max_k=14)
    assert (k1_c, round(P1_c, 6), ks_c, round(Cs_c, 6)) == (k1_k, round(P1_k, 6), ks_k, round(Cs_k, 6))
    print("Validación cruzada Tabla 1 vs. Kraus general (N=64, p=0.05): OK")

    # Tabla 5: dependencia del elemento marcado, línea base sin Grover e igual coherencia
    ejecutar_comparativa_blancos(n=6, p=0.05, max_k=14)

    print("\nListo (v1.2): se generaron las 5 tablas CSV y las 5 figuras en PDF.")


if __name__ == "__main__":
    main()