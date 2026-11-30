# Entrenar en Camber

Guía para correr los entrenamientos de **The Color of Emotions** en
[Camber](https://cambercloud.com) con el plan de estudiante (GitHub Student
Developer Pack), sin depender de una sesión de Colab abierta.

> **Antes de empezar:** el plan de estudiante tiene horas de cómputo
> limitadas al mes (revisa tu cuota en el panel de Camber). La GPU solo
> consume horas mientras el servidor está encendido: **apágalo al terminar**.

---

## 1. Elegir el servidor

Al abrir Jupyter en Camber, elige el tamaño del servidor:

| Uso | Servidor |
|---|---|
| Extraer características, explorar notebooks 1.x – 3.x | **Micro** o **Xxsmall** (CPU) |
| Entrenar el BiGRU o hacer fine-tuning (4.x, 5.x) | **Xsmall con GPU** (8 CPU · 32 GB RAM · 1 GPU) |

Abre una terminal y confirma qué GPU te asignaron:

```bash
nvidia-smi
```

## 2. Preparar el entorno (una sola vez)

```bash
git clone https://github.com/AcSsalazar/the-color-of-emotions.git
cd the-color-of-emotions
pip install -r requirements.txt
pip install -e .            # deja disponible el paquete `tcoe`
wandb login                 # pega tu API key de https://wandb.ai/authorize
```

## 3. Subir los tensores

El script busca los datos en `~/datos/tcoe/` (ver `configs/plataformas.yaml`):

```
~/datos/tcoe/
├── split_pytorch_tensors/          # Mel | Delta | Cocleagrama  [3, 60, 51]  (notebook 3.2)
│   ├── train_tensors.pt
│   ├── val_tensors.pt
│   └── test_tensors.pt
└── split_pytorch_tensors_mfcc/     # MFCC | Delta | Delta-Delta [3, 13, 51]  (notebook 3.3)
    └── ...
```

**Opción A — desde Google Drive** (si la carpeta está compartida con enlace):

```bash
pip install gdown
mkdir -p ~/datos/tcoe && cd ~/datos/tcoe
gdown --folder "<enlace de la carpeta en Drive>"
```

**Opción B — subirlos a mano:** arrastra las carpetas al explorador de
archivos de Jupyter, dentro de `~/datos/tcoe/`.

Comprueba que todo quedó en su sitio:

```bash
cd ~/the-color-of-emotions
python -m tcoe.rutas
```

Debe decir `Plataforma : camber` y marcar ✓ en cada conjunto. Si la
plataforma no se detecta bien, fuérzala con `export TCOE_PLATAFORMA=camber`.

## 4. Entrenar

Prueba rápida (2 épocas, sin W&B) para confirmar que todo funciona:

```bash
python -m tcoe.entrenar --config configs/experimentos/bigru_mfcc.yaml --runs run1 --epocas 2 --sin-wandb
```

Entrenamiento completo, en segundo plano, para poder cerrar la pestaña:

```bash
mkdir -p ~/outputs/tcoe
nohup python -m tcoe.entrenar --config configs/experimentos/bigru_mfcc.yaml \
      > ~/outputs/tcoe/mfcc.log 2>&1 &
tail -f ~/outputs/tcoe/mfcc.log      # Ctrl+C deja de mirar, el entrenamiento sigue
```

Opciones útiles:

| Opción | Qué hace |
|---|---|
| `--runs run3` | corre solo los runs cuyo nombre empieza por `run3` |
| `--epocas 100` | más épocas (el early stopping sigue activo) |
| `--datos /otra/ruta` | usa otra carpeta de tensores |
| `--sin-wandb` | no registra en W&B |

## 5. Seguir el entrenamiento

- **W&B:** las curvas, la matriz de confusión y el checkpoint de cada run
  aparecen en tu proyecto (`tcoe-experiments-no-aug-mfccs` o
  `tcoe-experiments-aug-and-drop-aap2`). Se puede mirar desde el celular.
- **Archivos:** en `~/outputs/tcoe/<config>/` quedan `*_best.pth`,
  `*_confusion.png` y `resumen.json` con las métricas de todos los runs.

## 6. Al terminar

1. Revisa `resumen.json` o la tabla de W&B.
2. Si el resultado vale la pena, actualiza `docs/datos/resultados.json`
   para que aparezca en la landing.
3. **Apaga el servidor** desde el panel de Camber para no gastar horas.

---

### Probar más datos o entrenamientos más largos

- Cambia `epocas` o añade runs en `configs/experimentos/*.yaml`: cada run
  queda registrado en W&B con su configuración completa.
- Para datasets más grandes, genera los tensores con los notebooks 3.2/3.3
  en un servidor de CPU (más barato) y usa la GPU solo para entrenar.
