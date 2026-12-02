# Percepción Vial Robusta
 
**Detección y seguimiento de usuarios vulnerables de la vía ante oclusiones, con preservación de identidad y generación de alertas desde la perspectiva del vehículo.**
 
Proyecto final de *Visión Computacional con Deep Learning*.
 
**Autores:** Sebastián Moreno · Valeria Paz
**Docente:** Nicolás Llanos Neuta
 
---
 
## El problema
 
Un detector de objetos analiza cada fotograma de forma independiente y no tiene memoria. Cuando un vehículo estacionado tapa a un peatón, el sistema no interpreta que está oculto: interpreta que dejó de existir, y al reaparecer lo registra como un objeto nuevo (por ejemplo, ID 7 → ID 23). Ese intervalo es justo cuando el vehículo debería estar frenando, y ninguna métrica de detección lo captura.
 
## Qué hace el proyecto
 
1. **Detecta** peatones y ciclistas con un detector de instancias (Mask R-CNN) afinado sobre un conjunto propio en perspectiva del conductor.
2. **Preserva la identidad** durante la oclusión con un módulo de seguimiento (filtro de Kalman + firma de color).
3. **Decide**: convierte las pistas en una alerta de reducción de velocidad, registrada y auditable.
4. **Mide** el aporte de cada componente con un experimento controlado sobre las mismas detecciones.
## Arquitectura
 
Cinco módulos encadenados, cada uno con entrada y salida definidas:
 
| # | Módulo | Descripción |
|---|--------|-------------|
| 1 | Entrada de datos | Video POV / secuencia de fotogramas |
| 2 | Preprocesamiento | BGR → RGB, redimensionado (ancho máx. 640), tensor float32 en [0, 1] |
| 3 | Detección | Mask R-CNN (ResNet50-FPN), clases: peatón y ciclista |
| 4 | **Seguimiento temporal** | Filtro de Kalman por objeto, asociación húngara en cascada, reidentificación por color |
| 5 | **Decisión y acción** | Corredor del vehículo, proyección a 2 s, nivel de alerta (`NINGUNA` / `PRECAUCIÓN` / `FRENAR`) |
 
Los módulos 4 y 5 son el aporte del proyecto.
 
### Cómo se sobrevive a una oclusión
 
- **Filtro de Kalman:** si el detector no entrega caja para una pista, esta pasa a estado `OCLUIDA` en lugar de eliminarse, y su posición sigue aportándola la predicción.
- **Firma de color:** histograma HSV calculado sobre la *máscara de segmentación* (no sobre el rectángulo, para no incluir los píxeles del vehículo que tapa). Reconoce al objeto cuando reaparece.
- **Asociación en cascada (algoritmo húngaro):** primero pistas visibles, luego ocluidas por posición y por último ocluidas por color.
## Datos
 
- **Origen:** [KITTI](https://www.cvlibs.net/datasets/kitti/), capturado desde un vehículo en circulación. Se descargaron solo las imágenes con peatones o ciclistas.
- **Tamaño:** 136 imágenes anotadas a mano con siluetas, 290 objetos, 2 clases (174 peatones, 116 ciclistas).
- **Partición:** 96 / 20 / 20 con semilla fija, más 10 imágenes de validación en carpeta aparte (solapamiento verificado en cero).
- **Características:** el 38 % de los objetos mide menos de 32×32 px; el ciclista es la clase con menos ejemplos y la más pequeña.
## Resultados
 
### Detección (conjunto de prueba)
 
| Métrica | Faster R-CNN | Mask R-CNN |
|---------|:------------:|:----------:|
| Objetos detectados | 42 / 51 | 42 / 51 |
| mAP@0.5 | 0.856 | 0.853 |
| mAP@[.5:.95] | 0.452 | 0.497 |
| Falsos positivos | 16 | 20 |
| Máscaras de instancia | No | Sí |
 
Se eligió **Mask R-CNN por función, no por precisión**: es el único que produce las máscaras necesarias para la firma de apariencia.
 
### Seguimiento (ablación sobre las mismas 1314 detecciones)
 
| Configuración | Identidades | Vida media (fot.) | Recuperaciones | Alertas en oclusión |
|---------------|:-----------:|:-----------------:|:--------------:|:-------------------:|
| A · sin seguimiento | 1314 | 1 | 0 | 0 |
| B · memoria de 1 fotograma | 68 | 14.7 | 46 | 22 |
| C · memoria larga, solo física | 49 | 68.8 | 101 | 98 |
| D · memoria larga + color | **24** | 155.8 | 390 | 315 |
 
- De **1314 detecciones sueltas** el sistema entiende que son **24 personas**.
- El **44.8 %** de las alertas se emite sobre objetos que el detector no estaba viendo (sin seguimiento: 0).
- Equivale a **21 m** de recorrido a 50 km/h con información de alguien a quien el detector no ve.
## Limitaciones
 
- **Pistas fantasma:** el sistema no distingue «está tapado» de «se fue»; una pista puede sobrevivir hasta 1.5 s y disparar una alerta.
- **Sin MOTA / IDF1:** requieren anotar la identidad de cada objeto en los 601 fotogramas. Se demuestra que las identidades son más estables, no que sean siempre las correctas.
- **Distancia monocular:** la cercanía se estima por tamaño en píxeles, no es métrica.
- **Corredor fijo:** no se adapta al giro del volante ni a la curvatura de la vía.
- **No es tiempo real:** 6.8 FPS frente a los 30 que exige una aplicación embarcada.
## Trabajo futuro
 
- Anotar un fragmento de 100–200 fotogramas para calcular MOTA e IDF1.
- Memoria adaptativa para reducir los fantasmas sin perder robustez.
- Aprovechar detecciones de baja confianza (objetos parcialmente tapados).
- Descriptor de reidentificación entrenado en lugar del histograma de color.
- Calibración de cámara y vista de pájaro para distancias métricas.
- Detector de una etapa para tiempo real y ampliación del conjunto (noche, lluvia, más ciclistas).
## Cómo ejecutarlo
 
El proyecto está desarrollado en un notebook de **Google Colab** con GPU.
 
1. Abre `PROYECTO_SEBASYVALERIA.ipynb` en Google Colab y activa una GPU (*Entorno de ejecución → Cambiar tipo de entorno de ejecución*).
2. Instala las dependencias adicionales (la primera celda ya lo hace):
```bash
pip install -q torchmetrics pycocotools motmetrics
```
3. El notebook monta Google Drive para guardar datos y pesos. Ajusta las rutas de la Fase 2 a tu propia carpeta.
4. Ejecuta las celdas en orden: Fase 0 (entorno) → Fase 1 (datos KITTI) → Fase 2 (preparación) → Fase 3 en adelante (modelos, seguimiento, alerta y evaluación).
### Dependencias principales
 
`torch`, `torchvision`, `torchmetrics`, `opencv-python`, `numpy`, `pandas`, `scipy`, `matplotlib`, `Pillow`, `pycocotools`, `motmetrics`, `huggingface_hub`
 
## Salidas del sistema
 
- **Video anotado** con cajas, ID, clase, línea continua si la pista se ve y punteada si está ocluida, trayectoria proyectada, corredor y franja de alerta.
- **Registro de decisiones (CSV):** fotograma, ID, clase, estado, dentro del corredor, tiempo a la entrada y nivel de alerta.
- **Métricas de evaluación** de detección y seguimiento.
## Estructura del repositorio
 
<!-- Ajusta esta sección a los archivos reales de tu repo. -->
```
.
├── PROYECTO_SEBASYVALERIA.ipynb   # Notebook completo del proyecto
├── README.md
└── ...
```
 
## Licencia
 
<!-- Define la licencia (p. ej. MIT) o elimina esta sección. -->
 
## Agradecimientos
 
- [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) por los datos.
- Docente: Nicolás Llanos Neuta.
 
