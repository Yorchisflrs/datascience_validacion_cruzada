"""
Genera las figuras del informe (PDF vectorial) y de la presentación (PNG 16:9,
letra grande) a partir de los resultados del repositorio (carpeta resultados/).
Ejecutar después de ejecutar_todo.py:

    python docs/figuras_informe.py

Las figuras se guardan en docs/figuras_informe/ y docs/figuras_presentacion/.
Usa la fuente Fira Sans si está instalada; si no, matplotlib usa su fuente por defecto.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

REPO = Path(__file__).resolve().parent.parent
OUT_INF = REPO / "docs" / "figuras_informe"; OUT_INF.mkdir(parents=True, exist_ok=True)
OUT_PPT = REPO / "docs" / "figuras_presentacion"; OUT_PPT.mkdir(parents=True, exist_ok=True)
R = REPO / "resultados"

VERDE, NARANJA, GRIS, TINTA, SUAVE = "#009A8C", "#C97A10", "#8A8A8A", "#2B2B2B", "#D9D9D9"
FUENTE = "Fira Sans"


def estilo(modo):
    base = 8.5 if modo == "inf" else (16 if modo == "ppt3" else 17)
    plt.rcParams.update({
        "font.family": FUENTE, "font.size": base,
        "axes.titlesize": base, "axes.labelsize": base, "xtick.labelsize": base * 0.92,
        "ytick.labelsize": base * 0.92, "legend.fontsize": base * 0.92,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#AAAAAA", "axes.linewidth": 0.8 if modo == "inf" else 1.2,
        "axes.labelcolor": TINTA, "xtick.color": TINTA, "ytick.color": TINTA, "text.color": TINTA,
        "axes.grid": True, "grid.color": "#ECECEC", "grid.linewidth": 0.6 if modo == "inf" else 1.0,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "lines.linewidth": 1.6 if modo == "inf" else 3.0,
        "lines.markersize": 4.5 if modo == "inf" else 10,
    })


def tam(modo, ancho_inf, alto_inf, ancho_ppt=11.5, alto_ppt=5.6):
    if modo == "ppt3":
        return (5.6, 4.9)
    return (ancho_inf, alto_inf) if modo == "inf" else (ancho_ppt, alto_ppt)


def guardar(fig, nombre, modo):
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    for ax in fig.axes:
        for eje in (ax.xaxis, ax.yaxis):
            if isinstance(eje.get_major_formatter(), ScalarFormatter) and eje.get_scale() == "linear":
                eje.set_major_formatter(FuncFormatter(lambda v, _: ("%g" % round(v, 6)).replace(".", ",")))
    if modo == "inf":
        fig.savefig(OUT_INF / f"{nombre}.pdf")
    else:
        suf = "_p3" if modo == "ppt3" else ""
        fig.savefig(OUT_PPT / f"{nombre}{suf}.png", dpi=200, transparent=False, facecolor="white")
    plt.close(fig)


def coma(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


# ---------------------------------------------------------------------------
def esquema_kfold(modo):
    errores = pd.read_csv(R / "03_cv5_por_pliegue.csv")["brier"].to_numpy()
    k = len(errores)
    fig, ax = plt.subplots(figsize=tam(modo, 4.5, 2.1, 11.5, 5.4))
    ax.set_axis_off()
    w, h, gap = 1.0, 0.62, 0.08
    for fila in range(k):
        y = (k - 1 - fila) * (h + 0.22)
        ax.text(-0.25, y + h / 2, f"Ronda {fila + 1}", ha="right", va="center")
        for col in range(k):
            x = col * (w + gap)
            color = NARANJA if col == fila else VERDE
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=color, edgecolor="white", lw=1))
        ax.annotate("", xy=(k * (w + gap) + 0.55, y + h / 2), xytext=(k * (w + gap) + 0.05, y + h / 2),
                    arrowprops=dict(arrowstyle="->", color=GRIS, lw=1))
        ax.text(k * (w + gap) + 0.65, y + h / 2, f"Brier = {coma(errores[fila])}", va="center")
    for col in range(k):
        ax.text(col * (w + gap) + w / 2, k * (h + 0.22) - 0.05, f"P{col + 1}",
                ha="center", va="bottom", color=GRIS)
    ax.text(-0.25, k * (h + 0.22) - 0.05, "Pliegue →", ha="right", va="bottom", color=GRIS)
    ax.text(k * (w + gap) + 0.65, -0.55,
            f"CV(5) = promedio = {coma(errores.mean())}", fontweight="bold", color=VERDE)
    ax.add_patch(Rectangle((0, -0.62), 0.32, 0.3, color=VERDE))
    ax.text(0.45, -0.47, "entrenamiento", va="center")
    ax.add_patch(Rectangle((3.5, -0.62), 0.32, 0.3, color=NARANJA))
    ax.text(3.95, -0.47, "validación", va="center")
    ax.set_xlim(-1.6, k * (w + gap) + 3.4)
    ax.set_ylim(-0.8, k * (h + 0.22) + 0.35)
    guardar(fig, "f01_esquema_kfold", modo)


def holdout_vs_cv(modo):
    ho = pd.read_csv(R / "02_holdout_20_particiones.csv")["brier"].to_numpy()
    cv = pd.read_csv(R / "04b_cv5_20_repeticiones.csv")["brier_cv5"].to_numpy()
    fig, ax = plt.subplots(figsize=tam(modo, 4.4, 1.85, 11.5, 4.8))
    rng = np.random.default_rng(3)
    for y, vals, col, nom in [(1, ho, GRIS, "Holdout 70/30\n(20 particiones)"),
                              (0, cv, NARANJA, "Validación cruzada\nk = 5 (20 repeticiones)")]:
        ax.scatter(vals, y + rng.uniform(-0.13, 0.13, len(vals)), color=col, s=18 if modo == "inf" else 80,
                   alpha=0.9, zorder=3, edgecolor="white", linewidth=0.4)
        ax.plot([vals.min(), vals.max()], [y + 0.3, y + 0.3], color=col, lw=1 if modo == "inf" else 2)
        ax.text(vals.max(), y + 0.3, f"  rango {coma(vals.min())}–{coma(vals.max())} · DE {coma(vals.std(ddof=1), 4)}",
                va="center", fontsize=plt.rcParams["font.size"] * 0.9, color=TINTA)
    ax.set_yticks([0, 1], ["Validación cruzada\nk = 5", "Holdout\n70/30"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlim(min(ho.min(), cv.min()) - 0.002, max(ho.max(), cv.max()) + 0.018)
    ax.set_xlabel("Error estimado (puntaje de Brier); más bajo es mejor")
    ax.grid(axis="y", visible=False)
    guardar(fig, "f02_holdout_vs_cv", modo)


def eleccion_k(modo):
    t = pd.read_csv(R / "05_eleccion_de_k.csv")
    etiquetas = [f"k={x}" if not str(x).startswith("n=") else f"LOOCV\n({x.replace('n=', 'n = ')})" for x in t.k]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=tam(modo, 4.9, 2.1, 12, 5.0))
    x = np.arange(len(t))
    a1.errorbar(x, t.error_cv, yerr=t.desv_entre_repeticiones, fmt="o-", color=NARANJA,
                capsize=3 if modo == "inf" else 6, ecolor=GRIS)
    for i, v in enumerate(t.error_cv):
        a1.annotate(coma(v, 4), (i, v), xytext=(5, 4), textcoords="offset points", ha="left",
                    fontsize=plt.rcParams["font.size"] * 0.85)
    a1.set_xticks(x, etiquetas)
    a1.set_ylabel("Error CV (Brier)")
    a1.set_title("Error estimado (± DE)", loc="left")
    a1.set_ylim(t.error_cv.min() - 0.002, t.error_cv.max() + 0.003)
    a2.bar(x, t.segundos, color=[GRIS] * (len(t) - 1) + [NARANJA], width=0.6)
    a2.set_yscale("log")
    for i, s in enumerate(t.segundos):
        a2.annotate(f"{coma(s, 2)} s" if s < 1 else f"{coma(s, 1)} s", (i, s), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=plt.rcParams["font.size"] * 0.85)
    a2.set_xticks(x, etiquetas)
    a2.set_ylabel("Segundos (escala log)")
    a2.set_title("Costo de cómputo", loc="left")
    a2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2)
    guardar(fig, "f03_eleccion_k", modo)


def estratificada(modo):
    t = pd.read_csv(R / "06_estratificada_proporciones.csv")
    tasa = pd.read_csv(REPO / "data" / "processed" / "hogares_puno.csv")
    tasa = tasa[tasa.anio == tasa.anio.max()]["pobre"].mean()
    fig, ax = plt.subplots(figsize=tam(modo, 3.1, 2.3, 6.4, 5.0))
    ax.axhline(tasa, color=TINTA, lw=0.8 if modo == "inf" else 1.5, ls="--")
    ax.plot(t.pliegue - 0.12, t.kfold_normal, "o", color=GRIS, label="k-fold normal")
    ax.plot(t.pliegue + 0.12, t.estratificada, "o", color=NARANJA, label="Estratificada")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f} %")
    ax.set_xticks(t.pliegue)
    ax.set_xlabel("Pliegue (k = 10)")
    ax.set_ylabel("Hogares pobres en el pliegue")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    guardar(fig, "f04_estratificada", modo)


def mancuerna(ax, nombres, a, b, col_a, col_b, et_a, et_b, modo):
    """Gráfico de mancuerna: dos estimaciones del error por fila, unidas por una línea."""
    y = np.arange(len(nombres))
    for i in range(len(nombres)):
        ax.plot([a[i], b[i]], [i, i], color=SUAVE, lw=3 if modo == "inf" else 6, zorder=1,
                solid_capstyle="round")
    ax.scatter(a, y, color=col_a, s=40 if modo == "inf" else 200, zorder=3, label=et_a)
    ax.scatter(b, y, color=col_b, s=40 if modo == "inf" else 200, zorder=3, label=et_b)
    fs = plt.rcParams["font.size"] * 0.85
    for i in range(len(nombres)):
        if abs(a[i] - b[i]) < 5e-5:
            ax.annotate(f"{coma(a[i], 4)} (igual)", (b[i], i), xytext=(8, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=fs)
            continue
        izq, der = (a[i], b[i]) if a[i] <= b[i] else (b[i], a[i])
        sep = 6 if modo == "inf" else 13
        ax.annotate(coma(izq, 4), (izq, i), xytext=(-sep, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=fs)
        ax.annotate(coma(der, 4), (der, i), xytext=(sep, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=fs)
    ax.set_yticks(y, nombres)
    ax.invert_yaxis()
    ax.set_ylim(len(nombres) - 0.4, -0.75)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2 if modo == "inf" else 1.17), ncol=2,
              handletextpad=0.2, columnspacing=1.0)


def agrupada(modo):
    t = pd.read_csv(R / "07_agrupada_vs_normal.csv").groupby("modelo")[["kfold_normal", "agrupada"]].mean()
    t = t.loc[["Regresión logística", "Bosque aleatorio"]]
    fig, ax = plt.subplots(figsize=tam(modo, 3.1, 1.9, 6.4, 5.0))
    mancuerna(ax, ["Regresión\nlogística", "Bosque\naleatorio"], t.kfold_normal.to_numpy(),
              t.agrupada.to_numpy(), GRIS, NARANJA, "k-fold normal", "Agrupada (conglomerado)", modo)
    ax.set_xlim(0.1805, 0.1945)
    ax.set_xlabel("Error CV (Brier)")
    guardar(fig, "f05_agrupada", modo)


def series(modo):
    t = pd.read_csv(R / "08_series_de_tiempo.csv")
    bar = pd.read_csv(R / "08b_kfold_barajando_anios.csv")["brier"].iloc[0]
    fig, ax = plt.subplots(figsize=tam(modo, 4.6, 2.0, 11.5, 4.8))
    ax.plot(t.valida_con, t.brier, "o-", color=NARANJA, label="Entrena con años anteriores, valida con el siguiente")
    ax.axhline(t.brier.mean(), color=NARANJA, lw=0.8 if modo == "inf" else 1.5, ls=":")
    ax.text(t.valida_con.max() + 0.15, t.brier.mean(), f"promedio {coma(t.brier.mean())}", va="bottom",
            color=NARANJA, fontsize=plt.rcParams["font.size"] * 0.88)
    ax.axhline(bar, color=GRIS, ls="--", label="k-fold barajando años (mezcla pasado y futuro)")
    ax.text(t.valida_con.max() + 0.15, bar, f"barajado {coma(bar)}", va="top", color=GRIS,
            fontsize=plt.rcParams["font.size"] * 0.88)
    ax.set_xticks(t.valida_con)
    ax.set_xlim(t.valida_con.min() - 0.3, t.valida_con.max() + 1.6)
    ax.set_xlabel("Año usado para validar")
    ax.set_ylabel("Error (Brier)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3 if modo == "inf" else -0.22),
              ncol=2 if modo == "ppt" else 1,
              fontsize=plt.rcParams["font.size"] * 0.85)
    guardar(fig, "f06_series_tiempo", modo)


def complejidad(modo):
    t = pd.read_csv(R / "09_complejidad_arbol.csv")
    m = t.loc[t.error_validacion.idxmin()]
    fig, ax = plt.subplots(figsize=tam(modo, 3.1, 2.4, 11, 5.2))
    ax.plot(t.profundidad, t.error_entrenamiento, "o-", color=VERDE)
    ax.plot(t.profundidad, t.error_validacion, "o-", color=NARANJA)
    ax.text(12.3, t.error_entrenamiento.iloc[-1], "entrenamiento", color=VERDE, va="center", fontweight="bold")
    ax.text(12.3, t.error_validacion.iloc[-1], "validación", color=NARANJA, va="center", fontweight="bold")
    ax.scatter([m.profundidad], [m.error_validacion], s=160 if modo == "inf" else 700, facecolors="none",
               edgecolors=TINTA, linewidths=1 if modo == "inf" else 2, zorder=4)
    ax.annotate(f"mínimo de validación:\nprofundidad {int(m.profundidad)} ({coma(m.error_validacion)})",
                (m.profundidad, m.error_validacion), xytext=(7.2, 0.168), textcoords="data",
                ha="left", va="center", fontsize=plt.rcParams["font.size"] * 0.85,
                arrowprops=dict(arrowstyle="->", color=TINTA, lw=0.8 if modo == "inf" else 1.5))
    ax.set_xticks(range(1, 13))
    ax.set_xlim(0.5, 15.8)
    ax.set_xlabel("Profundidad del árbol (complejidad)")
    ax.set_ylabel("Error (Brier)")
    guardar(fig, "f07_complejidad", modo)


def comparacion(modo):
    pp = pd.read_csv(R / "10b_comparacion_por_pliegue.csv").drop(columns="pliegue")
    comp = pd.read_csv(R / "10_comparacion_modelos.csv")
    orden = list(comp.modelo)
    fig, ax = plt.subplots(figsize=tam(modo, 3.1, 2.4, 11, 5.2))
    xmax = pp.max().max()
    for i, nom in enumerate(orden):
        v = pp[nom].to_numpy()
        ax.scatter(v, np.full(len(v), i), color=GRIS, s=14 if modo == "inf" else 70, zorder=2)
        ax.scatter([v.mean()], [i], color=NARANJA, marker="D", s=40 if modo == "inf" else 220, zorder=3)
        auc = comp.loc[comp.modelo == nom, "auc_cv"].iloc[0]
        ax.text(xmax + 0.0035, i, f"{coma(v.mean(), 4)}\nAUC {coma(auc)}", va="center",
                fontsize=plt.rcParams["font.size"] * 0.82)
    ax.set_yticks(range(len(orden)), [o.replace(" (", "\n(").replace("Regresión ", "Regresión\n") for o in orden])
    ax.set_ylim(len(orden) - 0.45, -0.5)
    ax.set_xlim(pp.min().min() - 0.003, xmax + 0.019)
    ax.set_xlabel("Brier por pliegue (puntos) y promedio (rombo)")
    ax.grid(axis="y", visible=False)
    guardar(fig, "f08_comparacion", modo)


def fuga(modo):
    t = pd.read_csv(R / "12_fuga_de_informacion.csv")
    fig, ax = plt.subplots(figsize=tam(modo, 3.1, 1.9, 11, 4.4))
    mancuerna(ax, ["Estandarizar\n(μ, σ)", "Tasa de pobreza\ndel distrito"], t.con_fuga.to_numpy(),
              t.sin_fuga.to_numpy(), GRIS, NARANJA, "Con fuga", "Sin fuga (Pipeline)", modo)
    ax.set_xlim(0.163, 0.192)
    ax.set_xlabel("Error CV (Brier)")
    guardar(fig, "f09_fuga", modo)


def pobreza_anio(modo):
    t = pd.read_csv(R / "00_pobreza_puno_por_anio.csv")
    fig, ax = plt.subplots(figsize=tam(modo, 3.1, 2.2, 11, 5.0))
    ax.plot(t.anio, t.pobreza_ponderada, "o-", color=NARANJA)
    for a, p in zip(t.anio, t.pobreza_ponderada):
        ax.annotate(f"{p * 100:.0f}", (a, p), xytext=(0, 5), textcoords="offset points", ha="center",
                    fontsize=plt.rcParams["font.size"] * 0.82)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f} %")
    ax.set_ylim(0, 0.45)
    ax.set_xticks(t.anio, [str(a)[2:] if modo == "inf" else str(a) for a in t.anio])
    ax.set_xlabel("Año (ENAHO)")
    ax.set_ylabel("Hogares pobres (ponderado)")
    guardar(fig, "f10_pobreza_anio", modo)


def pobreza_caract(modo):
    t = pd.read_csv(R / "01_pobreza_por_caracteristica.csv")
    piv = t.pivot(index="variable", columns="valor", values="tasa_pobreza")
    orden = ["Celular", "Electricidad", "Internet", "TV cable", "Zona rural"]
    piv = piv.loc[[o for o in orden if o in piv.index]]
    fig, ax = plt.subplots(figsize=tam(modo, 3.1, 2.3, 11, 5.0))
    y = np.arange(len(piv))
    ax.barh(y + 0.19, piv["Sí"], 0.36, color=VERDE, label="Sí")
    ax.barh(y - 0.19, piv["No"], 0.36, color=GRIS, label="No")
    for i, (s, n) in enumerate(zip(piv["Sí"], piv["No"])):
        ax.text(s, i + 0.19, f" {s * 100:.0f} %", va="center", fontsize=plt.rcParams["font.size"] * 0.8)
        ax.text(n, i - 0.19, f" {n * 100:.0f} %", va="center", fontsize=plt.rcParams["font.size"] * 0.8)
    ax.set_yticks(y, piv.index)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f} %")
    ax.set_xlim(0, 0.56)
    ax.set_xlabel("Hogares pobres (muestra 2025)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15 if modo == "inf" else 1.12), ncol=2,
              title=None)
    ax.grid(axis="y", visible=False)
    guardar(fig, "f11_pobreza_caracteristica", modo)


def flujo(modo):
    pasos = [("Datos\nENAHO", "Módulos 01 y 34\nPuno 2017–2025"),
             ("Pipeline", "imputar · one-hot\nestandarizar · modelo"),
             ("Validación\ncruzada", "estratificada y\nagrupada, k = 5"),
             ("Elegir", "menor error\npromedio"),
             ("Modelo\nfinal", "reentrenar con\ntodos los hogares")]
    fig, ax = plt.subplots(figsize=tam(modo, 6.3, 1.5, 12.5, 3.6))
    ax.set_axis_off()
    for i, (t1, t2) in enumerate(pasos):
        x = i * 2.6
        col = NARANJA if i == 2 else VERDE
        ax.add_patch(FancyBboxPatch((x, 0), 2.0, 1.3, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=col, edgecolor="none"))
        ax.text(x + 1.0, 0.65, t1, ha="center", va="center", color="white", fontweight="bold")
        ax.text(x + 1.0, -0.32, t2, ha="center", va="top", fontsize=plt.rcParams["font.size"] * 0.85,
                color=TINTA)
        if i < len(pasos) - 1:
            ax.annotate("", xy=(x + 2.55, 0.65), xytext=(x + 2.05, 0.65),
                        arrowprops=dict(arrowstyle="-|>", color=GRIS, lw=1.2 if modo == "inf" else 2.5))
    ax.set_xlim(-0.1, len(pasos) * 2.6 - 0.5)
    ax.set_ylim(-1.35, 1.45)
    guardar(fig, "f12_flujo", modo)


def variantes(modo):
    """Esquema conceptual de las tres variantes (solo para la presentación)."""
    fig, axs = plt.subplots(1, 3, figsize=tam(modo, 6.3, 2.0, 10.5, 4.2))
    for ax in axs:
        ax.set_axis_off()
    # Estratificada
    ax = axs[0]
    ax.set_title("Estratificada", loc="left", fontweight="bold")
    for g in range(4):
        x0 = g * 1.15
        ax.add_patch(Rectangle((x0, 0), 1.0, 1.6, facecolor="none", edgecolor=SUAVE, lw=1.5))
        for j in range(6):
            col = NARANJA if j == 0 else GRIS
            ax.scatter(x0 + 0.3 + (j % 2) * 0.4, 0.3 + (j // 2) * 0.5, color=col, s=110 if modo == "ppt" else 12)
    if modo == "inf":
        ax.text(0, -0.35, "cada pliegue con el mismo % de pobres", fontsize=plt.rcParams["font.size"] * 0.8)
    ax.set_xlim(-0.1, 4.7); ax.set_ylim(-0.6, 1.9)
    # Agrupada
    ax = axs[1]
    ax.set_title("Agrupada", loc="left", fontweight="bold")
    cols = [VERDE, NARANJA, "#5B6CB8", "#B8505B"]
    for g in range(4):
        x0 = g * 1.15
        ax.add_patch(Rectangle((x0, 0), 1.0, 1.6, facecolor="none", edgecolor=SUAVE, lw=1.5))
        for j in range(3):
            ax.scatter(x0 + 0.5, 0.35 + j * 0.45, color=cols[g], s=110 if modo == "ppt" else 12)
    if modo == "inf":
        ax.text(0, -0.35, "un conglomerado entero en un solo pliegue", fontsize=plt.rcParams["font.size"] * 0.8)
    ax.set_xlim(-0.1, 4.7); ax.set_ylim(-0.6, 1.9)
    # Temporal
    ax = axs[2]
    ax.set_title("Series de tiempo", loc="left", fontweight="bold")
    for r in range(4):
        y = 1.5 - r * 0.45
        for c in range(6):
            col = VERDE if c <= r else (NARANJA if c == r + 1 else "#EEEEEE")
            ax.add_patch(Rectangle((c * 0.75, y), 0.68, 0.32, color=col))
    ax.annotate("", xy=(4.4, -0.2), xytext=(0, -0.2), arrowprops=dict(arrowstyle="-|>", color=GRIS))
    ax.text(0, -0.55, "pasado → futuro", fontsize=plt.rcParams["font.size"] * (0.8 if modo == "inf" else 1.0))
    ax.set_xlim(-0.1, 4.7); ax.set_ylim(-0.75, 1.95)
    fig.tight_layout(w_pad=1.5)
    guardar(fig, "f13_variantes", modo)


def ilustracion_ajuste(modo):
    """Ilustración conceptual de subajuste, ajuste adecuado y sobreajuste (datos simulados)."""
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(0, 1, 18))
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.28, x.size)
    xx = np.linspace(x.min(), x.max(), 600)
    fig, axs = plt.subplots(1, 3, figsize=tam(modo, 6.3, 2.1, 12.4, 4.6), sharey=True)
    for ax, grado, titulo, col in zip(axs, [1, 3, 12], ["Subajuste (grado 1)", "Ajuste adecuado (grado 3)",
                                                       "Sobreajuste (grado 12)"], [GRIS, VERDE, NARANJA]):
        pass
    for ax, grado, titulo, col in zip(axs, [1, 3, 12], ["Subajuste (grado 1)", "Ajuste adecuado (grado 3)",
                                                       "Sobreajuste (grado 12)"], [GRIS, VERDE, NARANJA]):
        coef = np.polyfit(x, y, grado)
        ax.scatter(x, y, color=TINTA, s=10 if modo == "inf" else 45, zorder=3)
        yy = np.polyval(coef, xx)
        yy[(yy < -2.3) | (yy > 2.3)] = np.nan
        ax.plot(xx, yy, color=col, lw=1.8 if modo == "inf" else 3.5)
        ax.set_title(titulo, loc="left", fontweight="bold", color=col if col != GRIS else TINTA)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylim(-2.3, 2.3)
        ax.grid(False)
    fig.text(0.99, -0.02, "Ilustración con datos simulados", ha="right", va="top", color=GRIS,
             fontsize=plt.rcParams["font.size"] * 0.75)
    fig.tight_layout(w_pad=1.0)
    guardar(fig, "f14_ilustracion_ajuste", modo)


FIGURAS = [esquema_kfold, holdout_vs_cv, eleccion_k, estratificada, agrupada, series, complejidad,
           comparacion, fuga, pobreza_anio, pobreza_caract, flujo, variantes, ilustracion_ajuste]
for modo in ("inf", "ppt"):
    estilo(modo)
    for f in FIGURAS:
        f(modo)
estilo("ppt3")
for f in (estratificada, agrupada, series, fuga, comparacion):
    f("ppt3")
print("Figuras listas:", len(list(OUT_INF.glob("*.pdf"))), "PDF y", len(list(OUT_PPT.glob("*.png"))), "PNG")
