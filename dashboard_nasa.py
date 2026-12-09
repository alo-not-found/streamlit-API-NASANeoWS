# Tablero de Asteroides Cercanos a la Tierra (NASA NeoWs)
# Herramientas de Visualización · IDIA224 · Unidad III
#
# Local:
#     pip install -r requirements.txt
#     streamlit run dashboard_nasa.py
#
# El token NUNCA va en el código. Vive en:
#   · tu equipo ........ .streamlit/secrets.toml        (mi_token = "...")
#   · Streamlit Cloud .. configuración de la app > Secrets (la misma línea)

import os
import textwrap
from datetime import date, datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from matplotlib.ticker import FuncFormatter, LogFormatter

#COLORES

GRIS = "#B9C3D1"   
AZUL = "#1C4C9A"   
TEXTO = "#2B2F36"

NEOWS = "https://api.nasa.gov/neo/rest/v1/feed"
MAX_DIAS = 63      
VENTANA = 7        
MIN_REGISTROS = 200
TAMANOS = ["Menos de 50 m", "50 a 140 m", "Más de 140 m"]
ESTADOS = ["Todos", "Solo potencialmente peligrosos", "Solo no peligrosos"]


INICIO_DEFECTO = date(2026, 9, 26)
FIN_DEFECTO = date(2026, 11, 27)


st.set_page_config(page_title="Tablero NASA NeoWs", layout="wide")

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": GRIS,
    "axes.labelcolor": TEXTO,
    "xtick.color": TEXTO,
    "ytick.color": TEXTO,
    "figure.facecolor": "white",
})


class ErrorNASA(Exception):
    """Error con un mensaje listo para mostrarse. Nunca contiene el token."""


# ─── 2. El token ───────────────────────────────────────────────────────
def leer_token():
    """Busca el token en st.secrets ('mi_token', y 'nasa_token' de la versión
    anterior). Como último recurso, la variable de entorno NASA_API_KEY."""
    for nombre in ("mi_token", "nasa_token"):
        try:
            valor = str(st.secrets[nombre]).strip()
        except Exception:  
            continue
        if valor:
            return valor
    return os.environ.get("NASA_API_KEY", "").strip() or None


TOKEN = leer_token()

if not TOKEN or TOKEN == "AQUI_VA_TU_TOKEN":
    st.error("Falta el token de la NASA, por eso el tablero no puede consultar datos.")
    st.markdown(
        "**En tu equipo**\n"
        "1. Pide el token gratis en https://api.nasa.gov/ (*Generate API Key*).\n"
        "2. Crea la carpeta `.streamlit` junto a este archivo.\n"
        "3. Dentro, un archivo `secrets.toml` con la línea `mi_token = \"tu-token\"`.\n"
        "4. Vuelve a cargar esta página.\n\n"
        "**En Streamlit Cloud**\n"
        "En la configuración de la app, sección *Secrets*, pega la misma línea."
    )
    st.stop()

if TOKEN == "DEMO_KEY":
    st.error(
        "DEMO_KEY es una llave de prueba compartida y se agota enseguida. "
        "Pide tu token personal gratis en https://api.nasa.gov/"
    )
    st.stop()

if len(TOKEN) < 32:
    st.error(
        f"El token tiene {len(TOKEN)} caracteres y deberían ser 40. "
        "Revisa que esté completo y sin comillas ni espacios extra."
    )
    st.stop()


# ─── 3. La consulta (con caché) ────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def consultar_ventana(inicio: str, fin: str, _token: str) -> pd.DataFrame:
    """Una petición a la NASA (máx. 7 días) y el JSON aplanado a tabla.
    El token lleva guion bajo para que no forme parte de la llave de la caché."""
    try:
        respuesta = requests.get(
            NEOWS,
            params={"start_date": inicio, "end_date": fin, "api_key": _token},
            headers={"Accept": "application/json", "User-Agent": "UPQ-IDIA224/1.0"},
            timeout=60,
        )
    except requests.exceptions.Timeout:
        raise ErrorNASA("La NASA tardó demasiado en responder. Intenta de nuevo en un momento.")
    except requests.exceptions.RequestException:
        
        raise ErrorNASA("No se pudo conectar con la NASA. Revisa tu conexión e intenta de nuevo.")

    codigo = respuesta.status_code
    if codigo in (401, 403):
        raise ErrorNASA("La NASA no aceptó el token. Revisa que sea correcto y que no haya sido revocado.")
    if codigo == 429:
        raise ErrorNASA("Se alcanzó el límite de peticiones de tu token. Espera unos minutos.")
    if codigo == 400:
        raise ErrorNASA("La NASA rechazó la consulta. Prueba con otro rango de fechas.")
    if codigo >= 500:
        raise ErrorNASA("El servicio de la NASA tiene problemas en este momento. Intenta más tarde.")
    if codigo != 200:
        raise ErrorNASA(f"La NASA respondió con un error inesperado (código {codigo}).")
    if "json" not in (respuesta.headers.get("Content-Type") or ""):
        raise ErrorNASA("La NASA no devolvió JSON. Suele ser un problema con el token.")

    try:
        objetos = respuesta.json().get("near_earth_objects", {})
    except ValueError:
        raise ErrorNASA("La respuesta de la NASA no se pudo leer. Intenta de nuevo.")

    # Aplanar el JSON: una fila por asteroide y día. Lo que falte queda en None
    # y se resuelve en la limpieza (igual que en la práctica 12).
    filas = []
    for fecha, lista in objetos.items():
        for a in lista:
            aprox = a.get("close_approach_data") or []
            ap = next((x for x in aprox if x.get("close_approach_date") == fecha),
                      aprox[0] if aprox else {})
            diam = (a.get("estimated_diameter") or {}).get("meters") or {}
            filas.append({
                "id": a.get("id"),
                "fecha": fecha,
                "nombre": str(a.get("name", "")).strip("()"),
                "diametro_min_m": diam.get("estimated_diameter_min"),
                "diametro_max_m": diam.get("estimated_diameter_max"),
                "magnitud_h": a.get("absolute_magnitude_h"),
                "peligroso": a.get("is_potentially_hazardous_asteroid"),
                "velocidad_kms": (ap.get("relative_velocity") or {}).get("kilometers_per_second"),
                "distancia_km": (ap.get("miss_distance") or {}).get("kilometers"),
                "distancia_lunar": (ap.get("miss_distance") or {}).get("lunar"),
            })
    return pd.DataFrame(filas)


def clasificar_tamano(d):
    if d < 50:
        return TAMANOS[0]
    if d < 140:
        return TAMANOS[1]
    return TAMANOS[2]


#LIMPIEZA

def limpiar(crudo: pd.DataFrame):
    """Limpieza documentada. Devuelve la tabla utilizable y una bitácora."""
    df = crudo.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    bitacora = {"crudos": len(df)}

    
    numericas = ["diametro_min_m", "diametro_max_m", "magnitud_h",
                 "velocidad_kms", "distancia_km", "distancia_lunar"]
    perdidos = 0
    for col in numericas:
        antes = int(df[col].notna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        perdidos += antes - int(df[col].notna().sum())
    bitacora["sin_convertir"] = perdidos

    df["peligroso"] = df["peligroso"].map({True: "Peligroso", False: "No peligroso"})

    n0 = len(df)
    df = df.dropna(subset=["id"] + numericas + ["peligroso"])
    bitacora["faltantes"] = n0 - len(df)

    n0 = len(df)
    df = df.drop_duplicates(["id", "fecha"])
    bitacora["repetidos"] = n0 - len(df)

    n0 = len(df)
    df = df[(df["diametro_max_m"] > 0) & (df["velocidad_kms"] > 0) & (df["distancia_lunar"] > 0)]
    bitacora["no_positivos"] = n0 - len(df)

    df = df.copy()
    df["diametro_prom_m"] = (df["diametro_min_m"] + df["diametro_max_m"]) / 2
    df["tamano"] = df["diametro_max_m"].map(clasificar_tamano)
    bitacora["utilizables"] = len(df)
    return df.sort_values("fecha").reset_index(drop=True), bitacora


#CONSULTAS

def consultar(inicio: date, fin: date, token: str):
    """Pide el rango completo en ventanas de 7 días alineadas a una cuadrícula
    fija: mover las fechas un día reutiliza la caché y no gasta peticiones."""
    cursor = inicio - timedelta(days=inicio.toordinal() % VENTANA)
    partes = []
    while cursor <= fin:
        tope = cursor + timedelta(days=VENTANA - 1)
        partes.append(consultar_ventana(str(cursor), str(tope), token))
        cursor = tope + timedelta(days=1)

    partes = [p for p in partes if not p.empty]
    if not partes:
        raise ErrorNASA("La NASA no devolvió asteroides para ese rango de fechas.")

    crudo = pd.concat(partes, ignore_index=True)
    fechas = pd.to_datetime(crudo["fecha"])
    crudo = crudo[(fechas >= pd.Timestamp(inicio)) & (fechas <= pd.Timestamp(fin))]
    if crudo.empty:
        raise ErrorNASA("La NASA no devolvió asteroides para ese rango de fechas.")

    util, bitacora = limpiar(crudo)
    if util.empty:
        raise ErrorNASA("Los datos que devolvió la NASA vienen incompletos y no se pudieron usar.")
    return util, bitacora


# BARRA LATERAL
with st.sidebar:
    st.header("Qué mostrar")
    rango = st.date_input(
        f"Rango de fechas (máx. {MAX_DIAS} días)",
        value=(INICIO_DEFECTO, FIN_DEFECTO),
        max_value=date.today() + timedelta(days=60),
    )
    estado_sel = st.selectbox("Clasificación de la NASA", ESTADOS)
    tamanos_sel = st.multiselect("Tamaño (diámetro máximo)", TAMANOS, default=TAMANOS)
    vel_min = st.slider("Velocidad mínima (km/s)", 0.0, 40.0, 0.0, step=0.5)
    st.caption("Fuente: Near Earth Object Web Service (NASA)")

if not isinstance(rango, (tuple, list)) or len(rango) != 2:
    st.info("Elige también la fecha final del rango en la barra lateral.")
    st.stop()

inicio, fin = rango
if (fin - inicio).days + 1 > MAX_DIAS:
    st.warning(f"El rango es demasiado largo. Elige como máximo {MAX_DIAS} días.")
    st.stop()

with st.spinner("Consultando la API de la NASA..."):
    try:
        util, bitacora = consultar(inicio, fin, TOKEN)
    except ErrorNASA as e:
        st.error(str(e))
        st.stop()
    except Exception:
        st.error("Ocurrió un error inesperado al consultar los datos. Intenta de nuevo.")
        st.stop()

limpio = util[util["velocidad_kms"] >= vel_min]
limpio = limpio[limpio["tamano"].isin(tamanos_sel)]
if estado_sel == ESTADOS[1]:
    limpio = limpio[limpio["peligroso"] == "Peligroso"]
elif estado_sel == ESTADOS[2]:
    limpio = limpio[limpio["peligroso"] == "No peligroso"]
limpio = limpio.copy()

if limpio.empty:
    st.warning("Ningún asteroide cumple con los filtros seleccionados. Prueba con filtros menos estrictos.")
    st.stop()


# ─── 5. Encabezado e indicadores ───────────────────────────────────────
st.title("Tablero de Asteroides Cercanos a la Tierra")
st.caption(
    f"NASA NeoWs · del {inicio:%d/%m/%Y} al {fin:%d/%m/%Y} · "
    f"consultado el {datetime.now():%d/%m/%Y %H:%M}"
)

mas_cercano = limpio.loc[limpio["distancia_lunar"].idxmin()]
mas_grande = limpio.loc[limpio["diametro_max_m"].idxmax()]
peligrosos_n = int((limpio["peligroso"] == "Peligroso").sum())
vel = limpio["velocidad_kms"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Asteroides mostrados", f"{len(limpio):,}",
          delta=f"{peligrosos_n} potencialmente peligrosos", delta_color="off", delta_arrow="off")
c2.metric("Mayor diámetro estimado", f"{mas_grande['diametro_max_m']:,.0f} m",
          delta=mas_grande["nombre"], delta_color="off", delta_arrow="off")
c3.metric("Acercamiento más próximo", f"{mas_cercano['distancia_lunar']:,.2f} LD",
          delta=mas_cercano["nombre"], delta_color="off", delta_arrow="off")
c4.metric("Velocidad mediana", f"{vel.median():,.1f} km/s",
          delta=f"de {vel.min():,.1f} a {vel.max():,.1f} km/s", delta_color="off", delta_arrow="off")

st.divider()


# ─── 6. Gráficas ───────────────────────────────────────────────────────
def nueva_figura():
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="y", color="#E6EAF0", linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def titular(ax, texto):
    """El título de cada gráfica dice el hallazgo, no el nombre de la columna."""
    ax.set_title(textwrap.fill(texto, 62), loc="left", fontsize=10.5,
                 fontweight="bold", color=TEXTO)


def mostrar(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def eje_log(ax, eje="x"):
    """Escala logarítmica con números normales (1, 10, 100, 1000)."""
    formato = FuncFormatter(lambda v, _: f"{v:g}")
    # Si el rango es corto, también se rotulan marcas intermedias (200, 300...)
    # con números normales y no como 2 × 10².
    intermedias = LogFormatter(labelOnlyBase=False)
    if eje == "x":
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(formato)
        ax.xaxis.set_minor_formatter(intermedias)
    else:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(formato)
        ax.yaxis.set_minor_formatter(intermedias)


diam = limpio["diametro_max_m"]
col_izq, col_der = st.columns(2)

# 1 · DISTRIBUCIÓN ─ ¿Cómo se reparten los valores? ¿Hay casos extremos?
with col_izq:
    st.caption("**Distribución** · ¿Cómo se reparten los diámetros? ¿Hay casos extremos?")
    mediana, maximo = diam.median(), diam.max()
    if len(diam) > 1 and diam.min() < diam.max():
        cortes = np.logspace(np.log10(diam.min()), np.log10(diam.max()), 26)
    else:
        cortes = [diam.min() * 0.9, diam.min() * 1.1]

    fig, ax = nueva_figura()
    ax.hist(diam, bins=cortes, color=GRIS, edgecolor="white")
    eje_log(ax, "x")
    ax.axvline(mediana, color=AZUL, linewidth=2)
    ax.annotate(f"Mediana: {mediana:,.0f} m", (mediana, ax.get_ylim()[1]),
                textcoords="offset points", xytext=(5, -12), color=AZUL, fontweight="bold")
    ax.set_xlabel("Diámetro máximo estimado (m, escala log)")
    ax.set_ylabel("Número de asteroides")
    titular(ax, f"La mitad de los asteroides mide menos de {mediana:,.0f} m, "
                f"pero el mayor llega a {maximo:,.0f} m")
    mostrar(fig)

# 2 · COMPARACIÓN ─ ¿Qué grupo tiene más? ¿Cuál se comporta distinto?
with col_der:
    st.caption("**Comparación** · ¿Son más grandes los asteroides potencialmente peligrosos?")
    nop = limpio.loc[limpio["peligroso"] == "No peligroso", "diametro_max_m"]
    pel = limpio.loc[limpio["peligroso"] == "Peligroso", "diametro_max_m"]
    grupos = [(f"No peligrosos (n={len(nop)})", nop, GRIS),
              (f"Peligrosos (n={len(pel)})", pel, AZUL)]
    grupos = [g for g in grupos if len(g[1]) > 0]

    fig, ax = nueva_figura()
    bp = ax.boxplot([g[1] for g in grupos], patch_artist=True, widths=0.5,
                    medianprops={"color": TEXTO, "linewidth": 2},
                    flierprops={"markerfacecolor": GRIS, "markeredgecolor": GRIS, "markersize": 4})
    for caja, g in zip(bp["boxes"], grupos):
        caja.set_facecolor(g[2])
        caja.set_edgecolor(g[2])
    ax.set_xticks(range(1, len(grupos) + 1))
    ax.set_xticklabels([g[0] for g in grupos])
    eje_log(ax, "y")
    ax.set_ylabel("Diámetro máximo estimado (m, escala log)")
    if len(grupos) == 2:
        razon = pel.median() / nop.median()
        cola = (f"{razon:.1f} veces la de los demás" if razon >= 1
                else f"menos que la de los demás ({nop.median():,.0f} m)")
        titular(ax, f"Los peligrosos tienen una mediana de {pel.median():,.0f} m, {cola}")
    else:
        nombre = "peligrosos" if len(pel) else "no peligrosos"
        unico = pel if len(pel) else nop
        titular(ax, f"Solo hay asteroides {nombre} en esta selección; su mediana es {unico.median():,.0f} m")
    mostrar(fig)

abajo_izq, abajo_der = st.columns(2)

# 3 · RELACIÓN ─ ¿Estas dos variables se mueven juntas?
with abajo_izq:
    st.caption("**Relación** · ¿Los asteroides más grandes pasan más rápido?")
    x, y = limpio["diametro_max_m"], limpio["velocidad_kms"]
    fig, ax = nueva_figura()
    ax.scatter(x, y, s=22, color=GRIS, alpha=0.75, edgecolors="white", linewidth=0.4)
    eje_log(ax, "x")
    ax.set_xlabel("Diámetro máximo estimado (m, escala log)")
    ax.set_ylabel("Velocidad relativa (km/s)")

    lx = np.log10(x)
    if len(limpio) >= 3 and lx.nunique() > 1 and y.nunique() > 1:
        r = lx.corr(y)
        m, b = np.polyfit(lx, y, 1)
        xs = np.linspace(lx.min(), lx.max(), 100)
        ax.plot(10 ** xs, m * xs + b, color=AZUL, linewidth=2)
        ax.annotate("Tendencia", (10 ** xs[-1], m * xs[-1] + b), textcoords="offset points",
                    xytext=(-4, 8), ha="right", color=AZUL, fontweight="bold")
        fuerza = ("casi no se relacionan" if abs(r) < 0.2
                  else "se relacionan débilmente" if abs(r) < 0.5 else "se relacionan con claridad")
        sentido = ("" if abs(r) < 0.2 else
                   ": los más grandes tienden a pasar más rápido" if r > 0
                   else ": los más grandes tienden a pasar más lento")
        titular(ax, f"Diámetro y velocidad {fuerza}{sentido} (r = {r:.2f})")
    else:
        titular(ax, "Con tan pocos asteroides no se puede medir si diámetro y velocidad se relacionan")
    mostrar(fig)

# 4 · EVOLUCIÓN ─ ¿Cómo cambió esto con el tiempo?
with abajo_der:
    st.caption("**Evolución** · ¿Cómo cambió el número de acercamientos día a día?")
    dias = pd.date_range(inicio, fin, freq="D")
    por_dia = limpio.groupby("fecha").size().reindex(dias, fill_value=0)
    pico_dia, pico_n = por_dia.idxmax(), int(por_dia.max())

    fig, ax = nueva_figura()
    ax.plot(por_dia.index, por_dia.values, color=GRIS, linewidth=2, marker="o", markersize=4)
    ax.plot([pico_dia], [pico_n], marker="o", markersize=9, color=AZUL)
    # La etiqueta se acomoda según dónde caiga el pico para no chocar con el eje.
    posicion = list(por_dia.index).index(pico_dia) / max(len(por_dia) - 1, 1)
    alineacion = "left" if posicion < 0.2 else "right" if posicion > 0.8 else "center"
    desplazo = 8 if alineacion == "left" else -8 if alineacion == "right" else 0
    ax.annotate(f"Pico: {pico_n} ({pico_dia:%d/%m})", (pico_dia, pico_n), textcoords="offset points",
                xytext=(desplazo, 10), ha=alineacion, color=AZUL, fontweight="bold")
    ax.set_ylim(0, pico_n * 1.2 + 1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
    ax.set_xlabel("Fecha de máxima aproximación (día/mes)")
    ax.set_ylabel("Asteroides por día (número)")
    titular(ax, f"Cada día se acercan entre {int(por_dia.min())} y {pico_n} asteroides, "
                f"con un promedio de {por_dia.mean():.1f}")
    mostrar(fig)


# ─── 7. Limpieza y datos ───────────────────────────────────────────────
with st.expander("¿Cómo se limpiaron los datos?"):
    ok = bitacora["utilizables"] >= MIN_REGISTROS
    st.markdown(
        f"- Registros recibidos de la NASA en el rango: **{bitacora['crudos']:,}**\n"
        f"- Valores de texto que no se pudieron convertir a número: **{bitacora['sin_convertir']}**\n"
        f"- Registros eliminados por datos faltantes: **{bitacora['faltantes']}**\n"
        f"- Renglones repetidos (mismo id y fecha) eliminados: **{bitacora['repetidos']}**\n"
        f"- Valores no positivos eliminados (no se pueden graficar en escala log): **{bitacora['no_positivos']}**\n"
        f"- **Registros utilizables: {bitacora['utilizables']:,}**"
    )
    if ok:
        st.success(f"Cumple el mínimo de {MIN_REGISTROS} registros después de limpiar.")
    else:
        st.warning(f"Con este rango hay menos de {MIN_REGISTROS} registros utilizables. Amplía las fechas.")

with st.expander("Ver y descargar los datos"):
    st.write(f"Registros mostrados: {len(limpio):,} de {len(util):,} utilizables.")
    st.dataframe(limpio, width="stretch")
    st.download_button(
        "Descargar CSV",
        limpio.to_csv(index=False).encode("utf-8"),
        file_name=f"nasa_neows_{inicio}_{fin}.csv",
        mime="text/csv",
    )
