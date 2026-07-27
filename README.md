# Proyecto-Verano-Cientifico
DESARROLLO DE UNA APLICACIÓN PARA LA DETECCIÓN DE ANOMALÍAS MÉDICAS USANDO VISIÓN ARTIFICIAL
# Detección y Análisis de Anomalías Médicas en Radiografías de Tórax mediante Visión Artificial

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Ecosistema-EE4C2C.svg)](https://pytorch.org/)
[![Framework](https://img.shields.io/badge/Torchvision-SwinT%20%7C%20DeepLabV3%2B%20%7C%20FasterRCNN-green.svg)](https://pytorch.org/vision/stable/index.html)
[![Verano Científico](https://img.shields.io/badge/Proyecto-Verano%20Cient%C3%ADfico%202026-brightgreen.svg)]()

Este repositorio contiene la arquitectura backend y la suite de algoritmos para el análisis automatizado de radiografías de tórax. El proyecto integra un enfoque modular que resuelve tres tareas fundamentales en la visión artificial médica: **Clasificación Multietiqueta**, **Segmentación Anatómica** y **Localización Geométrica de Lesiones**, todo optimizado para ejecutar pipelines estables en entornos locales con restricciones de hardware.

---

## Tabla de Contenidos

* [Descripción del Proyecto](#-descripción-del-proyecto)
* [Arquitectura del Repositorio](#-arquitectura-del-repositorio)
* [Módulos del Sistema](#-módulos-del-sistema)
  * [1. Clasificación Multietiqueta (Swin Transformer)](#1-clasificación-multietiqueta-swin-transformer)
  * [2. Segmentación Semántica (DeepLabV3+)](#2-segmentación-semántica-deeplabv3)
  * [3. Detección y Localización (Faster R-CNN Emulator)](#3-detección-y-localización-faster-r-cnn-emulator)
* [Bitácora de Control de Fallas y Optimización de Hardware](#-bitácora-de-control-de-fallas-y-optimización-de-hardware)
* [Resultados y Métricas de Control](#-resultados-y-métricas-de-control)
* [Instalación y Uso](#-instalación-y-uso)
* [Trabajo Futuro](#-trabajo-futuro)
* [Referencias y Literatura](#-referencias-y-literatura)

---

## Descripción del Proyecto

El diagnóstico oportuno en radiología torácica se ve enfrentado a una alta carga de trabajo clínico. Este sistema propone una solución asistida por IA que procesa imágenes médicas bajo un paradigma de 3 capas:
1. **¿Qué enfermedades están presentes?** (Clasificación).
2. **¿Dónde están ubicados los pulmones de forma exacta?** (Segmentación).
3. **¿En qué coordenadas se encuentran las opacidades/lesiones?** (Detección).

---

## Arquitectura del Repositorio

La estructura del código está desacoplada de forma modular para garantizar la independencia de ejecución y el manejo eficiente de datos:

```text
VISION_MEDICA1/
├── data/
│   ├── clasificacion/
│   │   └── Data_Entry_2017_v2020.csv     # Maestro de etiquetas clínicas NIH
│   ├── segmentacion/
│   │   ├── images/                        # Radiografías originales en alta resolución
│   │   └── masks/                         # Máscaras binarias de referencia anatómica
│   └── deteccion/                         # Metadatos para coordenadas de regiones
├── train.py                                # Pipeline de Clasificación (Swin-T)
├── train_segmentacion.py                   # Pipeline de Segmentación (DeepLabV3+)
├── train_deteccion.py                      # Pipeline de Detección (Emulador Faster R-CNN)
└── README.md                               # Documentación principal del sistema
