"""
Predictor de Goles de Futbolistas
=================================
Este script permite predecir la cantidad de goles que marcara un jugador
basandose en un modelo de regresion lineal entrenado con datos de la temporada 2024-2025.

Uso:
    python predictor_goles.py "Nombre del jugador"

Ejemplos:
    python predictor_goles.py "Haaland"
    python predictor_goles.py "Vinicius"
    python predictor_goles.py "Mohamed Salah"

Autor: Samuel Alcaraz Rodriguez
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Cambiar al directorio del script para encontrar el dataset
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def cargar_datos():
    """Carga y prepara el dataset de jugadores."""
    try:
        df_raw = pd.read_csv('Dataset/players_data-2024_2025.csv')
    except FileNotFoundError:
        print("Error: No se encontro el archivo 'Dataset/players_data-2024_2025.csv'")
        print("Asegurate de ejecutar este script desde la carpeta del proyecto.")
        return None

    # Seleccionar columnas de interes
    cols_interes = ['Player', 'Pos', 'Squad', 'Comp', 'Age', 'Min', 'Gls', 'Sh', 'SoT', 'xG']
    df = df_raw[cols_interes].copy()

    # Renombrar columnas a espanol
    renombrar_columnas = {
        'Player': 'Jugador',
        'Pos': 'Posicion',
        'Squad': 'Equipo',
        'Comp': 'Liga',
        'Age': 'Edad',
        'Min': 'Minutos',
        'Gls': 'Goles',
        'Sh': 'Tiros',
        'SoT': 'TirosAPuerta',
        'xG': 'GolEsperado'
    }
    df = df.rename(columns=renombrar_columnas)

    return df


def entrenar_modelo(df):
    """Entrena el modelo de regresion lineal."""
    # Preparar datos (eliminar filas con valores nulos en las variables necesarias)
    # Usamos solo estadisticas REALES, no el xG que ya es una prediccion
    variables_modelo = ['Goles', 'TirosAPuerta', 'Tiros', 'Minutos', 'Edad']
    df_modelo = df[variables_modelo].dropna()

    # Variables predictoras y objetivo
    X = df_modelo[['TirosAPuerta', 'Tiros', 'Minutos', 'Edad']]
    y = df_modelo['Goles']

    # Entrenar modelo
    modelo = LinearRegression()
    modelo.fit(X, y)

    return modelo


def buscar_jugador(df, nombre):
    """Busca un jugador por nombre (busqueda parcial, case-insensitive)."""
    # Busqueda case-insensitive y parcial
    mask = df['Jugador'].str.lower().str.contains(nombre.lower(), na=False)
    resultados = df[mask]
    return resultados


def predecir_goles(modelo, jugador_stats):
    """Realiza la prediccion de goles para un jugador."""
    X_jugador = jugador_stats[['TirosAPuerta', 'Tiros', 'Minutos', 'Edad']].values.reshape(1, -1)
    prediccion = modelo.predict(X_jugador)[0]
    return max(0, prediccion)  # Los goles no pueden ser negativos


def mostrar_info_jugador(jugador):
    """Muestra la informacion del jugador."""
    print("\n" + "=" * 50)
    print(f"JUGADOR: {jugador['Jugador']}")
    print("=" * 50)
    print(f"  Equipo: {jugador['Equipo']}")
    print(f"  Liga: {jugador['Liga']}")
    print(f"  Posicion: {jugador['Posicion']}")
    print(f"  Edad: {jugador['Edad']}")
    print("\n--- Estadisticas actuales ---")
    print(f"  Minutos jugados: {jugador['Minutos']}")
    print(f"  Goles reales: {jugador['Goles']}")
    print(f"  Tiros totales: {jugador['Tiros']}")
    print(f"  Tiros a puerta: {jugador['TirosAPuerta']}")


def procesar_jugador(df, modelo, nombre):
    """Procesa la busqueda y prediccion para un jugador."""
    # Buscar jugador
    resultados = buscar_jugador(df, nombre)

    if len(resultados) == 0:
        print(f"\nNo se encontro ningun jugador con el nombre '{nombre}'")
        print("Prueba con otro nombre o parte del nombre.")
        return

    # Si hay multiples resultados, mostrar todos
    if len(resultados) > 1:
        print(f"\nSe encontraron {len(resultados)} jugadores con '{nombre}':")
        print("-" * 50)

    for _, jugador in resultados.head(5).iterrows():
        # Verificar que el jugador tiene los datos necesarios
        variables_necesarias = ['TirosAPuerta', 'Tiros', 'Minutos', 'Edad']
        if jugador[variables_necesarias].isnull().any():
            print(f"\n{jugador['Jugador']} - Faltan datos para prediccion")
            continue

        # Mostrar info del jugador
        mostrar_info_jugador(jugador)

        # Hacer prediccion
        prediccion = predecir_goles(modelo, jugador)

        print("\n" + "=" * 50)
        print(f"PREDICCION DE GOLES: {prediccion:.1f}")
        print("=" * 50)

        # Comparar con goles reales
        goles_reales = jugador['Goles']
        diferencia = prediccion - goles_reales

        if abs(diferencia) < 1:
            print(f"\nEl jugador esta rindiendo ACORDE a lo esperado.")
        elif diferencia > 0:
            print(f"\nEl jugador podria marcar {diferencia:.1f} goles MAS segun sus estadisticas.")
            print("Puede estar teniendo mala suerte o falta de efectividad.")
        else:
            print(f"\nEl jugador ha marcado {abs(diferencia):.1f} goles MAS de lo esperado.")
            print("Esta siendo muy efectivo de cara a gol!")

    if len(resultados) > 5:
        print(f"\n... y {len(resultados) - 5} resultados mas. Refina tu busqueda.")


def main():
    print("\n" + "=" * 60)
    print("   PREDICTOR DE GOLES - FUTBOLISTAS 2024/2025")
    print("=" * 60)

    # Cargar datos
    print("\nCargando datos...")
    df = cargar_datos()
    if df is None:
        return

    print(f"Dataset cargado: {len(df)} jugadores")

    # Entrenar modelo
    print("Entrenando modelo de prediccion...")
    modelo = entrenar_modelo(df)
    print("Modelo listo!")

    # Bucle interactivo
    while True:
        print("\n" + "-" * 50)
        nombre = input("Introduce el nombre del jugador (o 'salir' para terminar): ").strip()

        if nombre.lower() == 'salir':
            print("\nHasta pronto!")
            break

        if len(nombre) < 2:
            print("Por favor, introduce al menos 2 caracteres.")
            continue

        procesar_jugador(df, modelo, nombre)


if __name__ == "__main__":
    main()
