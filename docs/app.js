/* The Color of Emotions — landing.
   Todo el contenido de resultados se dibuja a partir de datos/resultados.json:
   para actualizar la página basta con actualizar ese archivo. */

(() => {
  "use strict";

  const REPO = "https://github.com/AcSsalazar/the-color-of-emotions/blob/main";
  const NOTEBOOKS = {
    "1.1": "1.1-rms-&-zero-crossing-rate.ipynb",
    "1.2": "1.2-fourier-transform.ipynb",
    "1.3": "1.3-mfcc-speech-recognition-bases.ipynb",
    "2.1": "2.1-feature-extraction.ipynb",
    "3.1": "3.1-feature-extraction-rav-&-crema.ipynb",
    "3.2": "3.2-feature-extraction-with-pytorch-1.ipynb",
    "3.3": "3.3-feature-extraction-with-pytorch-2.ipynb",
    "4.1": "4.1-training-foundations-ml.ipynb",
    "4.2": "4.2-fine-tuning-png-vs-tensor.ipynb",
    "4.3": "4.3-training-building-a-cnn-mdc.ipynb",
    "4.4": "4.4-training-building-a-cnn-mfccs.ipynb",
    "4.5": "4.5-transfer-learning-pytorch-tensors.ipynb",
    "5.1": "5.1-multimodal-training-with-early-fusion.ipynb",
    "6.1": "6.1-model-evaluation.ipynb",
    "7.1": "7.1-the-color-of-emotions.ipynb",
  };
  const PARAMS_RESNET18 = 11.7e6;            // torchvision resnet18
  const PARAMS_BIGRU = { mfcc: 206215, mdc: 501127 };   // EmotionCGRU, 7 clases

  // ─── Emociones (colormaps y descripciones del notebook 2.1) ──────────────
  const EMOCIONES = [
    { slug: "neutral",   cmap: "viridis", es: ["Neutral", "Percepción uniforme y balanceada."],                 en: ["Neutral", "Even, balanced perception."] },
    { slug: "calma",     cmap: "Blues",   es: ["Calma", "Tonos fríos, relajados y de baja intensidad."],       en: ["Calm", "Cool, relaxed, low-intensity tones."] },
    { slug: "felicidad", cmap: "YlGn",    es: ["Felicidad", "Brillo y vitalidad, de amarillo a verde."],        en: ["Happiness", "Brightness and vitality, from yellow to green."] },
    { slug: "tristeza",  cmap: "bone",    es: ["Tristeza", "Grises azulados, sombrío y apagado."],              en: ["Sadness", "Bluish greys, sombre and muted."] },
    { slug: "enojo",     cmap: "inferno", es: ["Enojo", "Calor máximo, energía y contraste agresivo."],         en: ["Anger", "Maximum heat, energy and aggressive contrast."] },
    { slug: "miedo",     cmap: "PuBu",    es: ["Miedo", "Púrpuras y azules: tensión y profundidad."],           en: ["Fear", "Purples and blues: tension and depth."] },
    { slug: "disgusto",  cmap: "pink",    es: ["Disgusto", "Tonos orgánicos, sutiles y desaturados."],          en: ["Disgust", "Organic tones, subtle and desaturated."] },
    { slug: "sorpresa",  cmap: "RdGy",    es: ["Sorpresa", "Contraste súbito entre rojo y gris: alerta."],      en: ["Surprise", "A sudden contrast of red and grey: alert."] },
  ];
  const CLASES = {
    es: { angry: "Enojo", disgust: "Disgusto", fearful: "Miedo", happy: "Felicidad", neutral: "Neutral", sad: "Tristeza", surprised: "Sorpresa", calm: "Calma" },
    en: { angry: "Anger", disgust: "Disgust", fearful: "Fear", happy: "Happiness", neutral: "Neutral", sad: "Sadness", surprised: "Surprise", calm: "Calm" },
  };

  // ─── Etapas del proceso ──────────────────────────────────────────────────
  const ETAPAS = [
    { nb: ["1.1"], img: "proceso/1-senal.webp",
      es: ["La señal", "Energía (RMS) y tasa de cruces por cero (ZCR): las primeras huellas de una emoción en la forma de onda."],
      en: ["The signal", "Energy (RMS) and zero-crossing rate (ZCR): the first traces of an emotion in the waveform."] },
    { nb: ["1.2"], img: "proceso/3-mel.webp",
      es: ["Del tiempo a la frecuencia", "Transformada de Fourier, STFT y espectrograma de Mel en escala logarítmica: aquí la voz se vuelve imagen."],
      en: ["From time to frequency", "Fourier transform, STFT and the log-scaled Mel spectrogram: this is where the voice becomes an image."] },
    { nb: ["1.3"], img: "proceso/4-mfcc.webp",
      es: ["El timbre", "Los MFCC, la transformada discreta de coseno y sus derivadas (Δ y ΔΔ) describen el timbre y cómo cambia en el tiempo."],
      en: ["Timbre", "MFCCs, the discrete cosine transform and their derivatives (Δ and ΔΔ) describe timbre and how it changes over time."] },
    { nb: ["2.1", "3.1"], img: "proceso/5-recorte.webp",
      es: ["Limpieza y unión de datos", "RAVDESS y CREMA-D en un solo conjunto, silencios recortados a 40 dB, duración normalizada y partición independiente del hablante."],
      en: ["Cleaning and merging", "RAVDESS and CREMA-D in one set, silences trimmed at 40 dB, normalised duration and a speaker-independent split."] },
    { nb: ["3.1", "3.2", "3.3"], img: "proceso/6-tensor.webp",
      es: ["Dos formatos para el mismo audio", "Espectrogramas PNG de 224×224 y tensores 3D con PyTorch y torchaudio (Mel | Δ | cocleagrama y MFCC | Δ | ΔΔ), normalizados por canal."],
      en: ["Two formats for the same audio", "224×224 PNG spectrograms and 3D tensors built with PyTorch and torchaudio (Mel | Δ | cochleagram and MFCC | Δ | ΔΔ), normalised per channel."] },
    { nb: ["4.1", "4.2", "4.3", "4.4", "4.5"], img: "resultados/bigru-mfcc-run3.webp",
      es: ["Entrenamiento", "Random Forest y XGBoost, fine-tuning de ResNet18 y EfficientNet-B0, y una CNN + BiGRU propia, con cada experimento registrado en Weights & Biases."],
      en: ["Training", "Random Forest and XGBoost, ResNet18 and EfficientNet-B0 fine-tuning, and a custom CNN + BiGRU, with every experiment tracked in Weights & Biases."] },
    { nb: ["5.1"], estado: "pendiente",
      es: ["Refuerzo multimodal", "Early fusion de la imagen de Mel y el tensor MFCC en un solo modelo."],
      en: ["Multimodal reinforcement", "Early fusion of the Mel image and the MFCC tensor in a single model."] },
    { nb: ["6.1"], estado: "pendiente",
      es: ["Evaluación y patrones", "Evaluar el mejor modelo a fondo y visualizar los patrones de cada emoción."],
      en: ["Evaluation and patterns", "A deep evaluation of the best model and a visualisation of each emotion's patterns."] },
    { nb: ["7.1"], estado: "curso", img: "emociones/enojo.webp",
      es: ["El color de cada emoción", "Los espectrogramas promedio de arriba son el primer paso; falta mapear frecuencias a color y extraer las paletas."],
      en: ["The colour of each emotion", "The average spectrograms above are the first step; next is mapping frequencies to colour and extracting the palettes."] },
  ];

  // ─── Textos ──────────────────────────────────────────────────────────────
  const T = {
    es: {
      "saltar": "Saltar al contenido",
      "nav.emociones": "Emociones", "nav.proceso": "Proceso", "nav.resultados": "Resultados", "nav.siguiente": "Siguiente fase",
      "hero.bajada": "Cada franja es el espectrograma promedio de todas las grabaciones de una emoción, pintado con el color que elegí para ella.",
      "hero.lead": "Un proyecto de reconocimiento de emociones en la voz (<i>Speech Emotion Recognition</i>) que compara dos formas de mirar el sonido: como imagen —espectrogramas de Mel— y como datos —tensores de MFCC y sus derivadas—. Aquí está el recorrido completo: de la onda al modelo, y del modelo al color.",
      "hero.repo": "Ver el repositorio", "hero.resultados": "Ir a los resultados",
      "emociones.titulo": "Ocho emociones, ocho paletas",
      "emociones.texto": "Promedié el espectrograma de cada emoción en RAVDESS y le asigné un mapa de color según cómo creo que se vería. La forma que queda es lo que esas voces tienen en común.",
      "preguntas.titulo": "Lo que quiero responder",
      "preguntas.1": "¿Existen patrones frecuenciales consistentes para emociones específicas en diferentes voces?",
      "preguntas.2": "¿Qué tan eficiente resulta entrenar con datos numéricos (tensores 3D) frente a imágenes (espectrogramas)?",
      "preguntas.3": "¿Hay margen de mejora en la clasificación al reforzar el modelo con datos multimodales mediante <i>early fusion</i>?",
      "preguntas.4": "¿Es posible generar paletas de color que representen las emociones a partir de sus características frecuenciales?",
      "preguntas.5": "¿Pueden esas paletas usarse en diseño UI/UX, visualización musical o arte generativo?",
      "proceso.titulo": "El proceso, etapa por etapa",
      "proceso.texto": "Cada etapa tiene su notebook, con la explicación completa y el código. Esta es la vista de conjunto.",
      "proceso.notebook": "Notebook", "proceso.pendiente": "pendiente", "proceso.curso": "en curso",
      "proceso.vacio": "Esta etapa todavía no tiene resultados.",
      "datos.titulo": "Los datos", "datos.fuentes": "Fuentes", "datos.clases": "Clases", "datos.clasesv": "7 emociones",
      "datos.clips": "Clips (train / val / test)", "datos.split": "Partición", "datos.splitv": "Independiente del hablante",
      "datos.nota": "Las voces de test nunca aparecen en entrenamiento, así que el modelo se evalúa con personas que no ha escuchado. <i>Calm</i> solo existe en RAVDESS, por eso al combinar ambos conjuntos se trabaja con siete clases. <i>Surprised</i> tiene pocas muestras de test (24–32) y su F1 varía mucho de un modelo a otro. Los conteos de clips corresponden al conjunto de imágenes; los de tensores varían ligeramente (896 – 918 en test).",
      "resultados.titulo": "Resultados",
      "resultados.texto": "Macro-F1 en test: el promedio del F1 de las siete clases, para que las emociones con menos muestras pesen lo mismo que las demás. Las cifras salen directamente de las salidas guardadas en los notebooks 4.2 – 4.5.",
      "filtro.todos": "Todos", "filtro.imagen_vs_tensor": "Imagen vs tensor", "filtro.transfer_tensor": "Fine-tuning sobre tensores",
      "filtro.bigru": "CNN + BiGRU", "filtro.ml_clasico": "ML clásico",
      "leyenda.mel": "Imagen de Mel", "leyenda.mdc": "Tensor Mel | Δ | cocleagrama", "leyenda.mfcc": "Tensor MFCC | Δ | ΔΔ", "leyenda.clasico": "Random Forest / XGBoost",
      "leyenda.escala": "Escala de 0 a 0,7; cifras redondeadas a dos decimales.",
      "run.cw": "con pesos de clase", "run.nocw": "sin pesos de clase",
      "comparaciones.titulo": "Tres comparaciones",
      "comp1.t": "Imagen o tensor, con el mismo modelo",
      "comp1.p": "Con ResNet18 preentrenada en ImageNet, la imagen de Mel le saca {d} puntos de F1 al tensor MFCC. Un modelo que aprendió a ver fotos entiende mejor una imagen que una matriz de coeficientes.",
      "comp2.t": "Mel o MFCC, con la CNN + BiGRU",
      "comp2.p": "Prácticamente un empate ({d} puntos). El tensor MFCC es casi cinco veces más pequeño (13 bandas frente a 60) y su modelo tiene {p} parámetros, frente a {q}.",
      "comp3.t": "Con o sin pesos de clase",
      "comp3.p": "Con MFCC, los pesos de clase suman {a} puntos. Con Mel | Δ | cóclea, que ya usa SpecAugment, no ayudan ({b}).",
      "clases.titulo": "¿Qué emociones cuestan más?",
      "clases.texto": "F1 por emoción en los cuatro mejores modelos. Cuanto más intenso el color, mejor reconocida está la emoción.",
      "clases.modelo": "Modelo",
      "matrices.titulo": "Matrices de confusión",
      "matrices.cap": "Filas: emoción real. Columnas: emoción predicha. Macro-F1 en test: {f1}.",
      "exploracion.titulo": "Exploración inicial: solo RAVDESS, ocho clases (notebook 4.1)",
      "exploracion.texto": "Antes de combinar los conjuntos, probé ResNet18 con cada representación como imagen. Con 144 clips de test las cifras no son comparables con las de arriba, pero marcaron el camino: el espectrograma de Mel fue la mejor imagen.",
      "hallazgos.titulo": "Lo que dicen los datos, por ahora",
      "h1.t": "La imagen gana cuando el modelo viene de la visión",
      "h1.p": "ResNet18 llega a {a} con la imagen de Mel y se queda en {b} con el tensor MFCC y en {c} con el tensor Mel | Δ | cóclea. EfficientNet-B0 muestra la misma tendencia ({d} frente a {e}).",
      "h2.t": "Un modelo pequeño alcanza al grande",
      "h2.p": "La CNN + BiGRU sobre MFCC llega a {a} con unos {p} parámetros. ResNet18 llega a {b} con cerca de 11,7 millones: unas {x} veces más.",
      "h3.t": "{c1} y {c2} son las más difíciles",
      "h3.p": "En los cuatro mejores modelos, {c1} promedia un F1 de {a} y {c2} de {b}. {c3} es la más clara ({c}); <i>sorpresa</i> puntúa alto, pero con muy pocas muestras de test.",
      "h4.t": "El ML clásico se queda atrás",
      "h4.p": "Random Forest ({a}) y XGBoost ({b}) sobre el tensor aplanado pierden la estructura de tiempo y frecuencia que sí aprovechan las redes.",
      "siguiente.titulo": "Siguiente fase",
      "siguiente.fusion.t": "Refuerzo con early fusion",
      "siguiente.fusion.p": "Unir en una sola entrada la imagen de Mel y el tensor MFCC para que el modelo aprenda de las dos miradas a la vez (notebook 5.1). Es la pregunta 3, y la que más quiero responder.",
      "siguiente.escala.t": "Más datos, entrenamientos más largos",
      "siguiente.escala.p": "Colab limitaba cuánto podía entrenar. El código ya corre como script en Camber, Kaggle o local, con cada experimento registrado en Weights &amp; Biases, para probar conjuntos más grandes y más épocas.",
      "siguiente.color.t": "De la emoción al color",
      "siguiente.color.p": "Mapear intensidades de frecuencia a espacios de color (RGB, HSV, LAB) y extraer paletas de 5 a 10 colores por emoción, con su HEX y su JSON (notebook 7.1).",
      "pie.autor": "Un proyecto de", "pie.licencia": "Licencia MIT.",
      "pie.datos": "Datos: RAVDESS (Livingstone &amp; Russo, 2018) y CREMA-D (Cao et al., 2014).",
      "error": "No se pudieron cargar los resultados (datos/resultados.json). Abre la página desde un servidor, por ejemplo con <code>python -m http.server</code> dentro de docs/.",
    },
    en: {
      "saltar": "Skip to content",
      "nav.emociones": "Emotions", "nav.proceso": "Process", "nav.resultados": "Results", "nav.siguiente": "Next phase",
      "hero.bajada": "Each strip is the average spectrogram of every recording of one emotion, painted in the colour I chose for it.",
      "hero.lead": "A Speech Emotion Recognition project that compares two ways of looking at sound: as an image —Mel spectrograms— and as data —MFCC tensors and their derivatives—. This is the whole journey: from waveform to model, and from model to colour.",
      "hero.repo": "View the repository", "hero.resultados": "Jump to the results",
      "emociones.titulo": "Eight emotions, eight palettes",
      "emociones.texto": "I averaged the spectrogram of each emotion in RAVDESS and gave it a colour map based on how I imagine it looks. The shape that remains is what those voices have in common.",
      "preguntas.titulo": "What I want to answer",
      "preguntas.1": "Are there consistent frequency patterns for specific emotions across different voices?",
      "preguntas.2": "How efficient is training on numerical data (3D tensors) compared with images (spectrograms)?",
      "preguntas.3": "Is there room to improve classification by reinforcing the model with multimodal data through <i>early fusion</i>?",
      "preguntas.4": "Can colour palettes that represent emotions be generated from their frequency features?",
      "preguntas.5": "Could those palettes be used in UI/UX design, music visualisation or generative art?",
      "proceso.titulo": "The process, step by step",
      "proceso.texto": "Each step has its own notebook with the full explanation and the code. This is the overview.",
      "proceso.notebook": "Notebook", "proceso.pendiente": "pending", "proceso.curso": "in progress",
      "proceso.vacio": "This step has no results yet.",
      "datos.titulo": "The data", "datos.fuentes": "Sources", "datos.clases": "Classes", "datos.clasesv": "7 emotions",
      "datos.clips": "Clips (train / val / test)", "datos.split": "Split", "datos.splitv": "Speaker-independent",
      "datos.nota": "Test voices never appear in training, so the model is evaluated on people it has never heard. <i>Calm</i> only exists in RAVDESS, so the merged set has seven classes. <i>Surprised</i> has few test samples (24–32) and its F1 varies a lot between models. Clip counts refer to the image set; the tensor sets differ slightly (896 – 918 in test).",
      "resultados.titulo": "Results",
      "resultados.texto": "Test macro-F1: the average F1 across the seven classes, so emotions with fewer samples count as much as the rest. The numbers come straight from the outputs saved in notebooks 4.2 – 4.5.",
      "filtro.todos": "All", "filtro.imagen_vs_tensor": "Image vs tensor", "filtro.transfer_tensor": "Fine-tuning on tensors",
      "filtro.bigru": "CNN + BiGRU", "filtro.ml_clasico": "Classic ML",
      "leyenda.mel": "Mel image", "leyenda.mdc": "Mel | Δ | cochleagram tensor", "leyenda.mfcc": "MFCC | Δ | ΔΔ tensor", "leyenda.clasico": "Random Forest / XGBoost",
      "leyenda.escala": "Scale from 0 to 0.7; figures rounded to two decimals.",
      "run.cw": "with class weights", "run.nocw": "without class weights",
      "comparaciones.titulo": "Three comparisons",
      "comp1.t": "Image or tensor, with the same model",
      "comp1.p": "With an ImageNet-pretrained ResNet18, the Mel image beats the MFCC tensor by {d} F1 points. A model that learned to see photos understands an image better than a matrix of coefficients.",
      "comp2.t": "Mel or MFCC, with the CNN + BiGRU",
      "comp2.p": "Practically a tie ({d} points). The MFCC tensor is almost five times smaller (13 bands versus 60) and its model has {p} parameters, versus {q}.",
      "comp3.t": "With or without class weights",
      "comp3.p": "With MFCC, class weights add {a} points. With Mel | Δ | cochlea, which already uses SpecAugment, they don't help ({b}).",
      "clases.titulo": "Which emotions are hardest?",
      "clases.texto": "F1 per emotion for the four best models. The stronger the colour, the better the emotion is recognised.",
      "clases.modelo": "Model",
      "matrices.titulo": "Confusion matrices",
      "matrices.cap": "Rows: true emotion. Columns: predicted emotion. Test macro-F1: {f1}.",
      "exploracion.titulo": "Early exploration: RAVDESS only, eight classes (notebook 4.1)",
      "exploracion.texto": "Before merging the datasets I tried ResNet18 with each representation as an image. With 144 test clips these numbers aren't comparable with the ones above, but they set the direction: the Mel spectrogram was the best image.",
      "hallazgos.titulo": "What the data says, so far",
      "h1.t": "Images win when the model comes from vision",
      "h1.p": "ResNet18 reaches {a} with the Mel image and stays at {b} with the MFCC tensor and {c} with the Mel | Δ | cochlea tensor. EfficientNet-B0 shows the same trend ({d} versus {e}).",
      "h2.t": "A small model catches up with a big one",
      "h2.p": "The CNN + BiGRU on MFCC reaches {a} with about {p} parameters. ResNet18 reaches {b} with about 11.7 million: some {x} times more.",
      "h3.t": "{c1} and {c2} are the hardest",
      "h3.p": "Across the four best models, {c1} averages an F1 of {a} and {c2} {b}. {c3} is the clearest ({c}); <i>surprise</i> scores high, but with very few test samples.",
      "h4.t": "Classic ML falls behind",
      "h4.p": "Random Forest ({a}) and XGBoost ({b}) on the flattened tensor lose the time–frequency structure that the networks exploit.",
      "siguiente.titulo": "Next phase",
      "siguiente.fusion.t": "Reinforcement with early fusion",
      "siguiente.fusion.p": "Combine the Mel image and the MFCC tensor into a single input so the model learns from both views at once (notebook 5.1). It's question 3, and the one I most want to answer.",
      "siguiente.escala.t": "More data, longer training",
      "siguiente.escala.p": "Colab limited how long I could train. The code now runs as a script on Camber, Kaggle or locally, with every experiment tracked in Weights &amp; Biases, to try larger datasets and more epochs.",
      "siguiente.color.t": "From emotion to colour",
      "siguiente.color.p": "Map frequency intensities to colour spaces (RGB, HSV, LAB) and extract 5–10 colour palettes per emotion, with their HEX and JSON (notebook 7.1).",
      "pie.autor": "A project by", "pie.licencia": "MIT licence.",
      "pie.datos": "Data: RAVDESS (Livingstone &amp; Russo, 2018) and CREMA-D (Cao et al., 2014).",
      "error": "The results could not be loaded (datos/resultados.json). Open the page from a server, for example with <code>python -m http.server</code> inside docs/.",
    },
  };

  // ─── Estado ──────────────────────────────────────────────────────────────
  let idioma = "es";
  try {
    const guardado = localStorage.getItem("tcoe-idioma");
    if (guardado === "es" || guardado === "en") idioma = guardado;
    else if (!(navigator.language || "es").toLowerCase().startsWith("es")) idioma = "en";
  } catch (_) { /* almacenamiento no disponible */ }

  let datos = null;
  let filtro = "todos";
  let matrizActiva = null;

  const $ = (s, r = document) => r.querySelector(s);
  const t = (k, vars = {}) => (T[idioma][k] ?? k).replace(/\{(\w+)\}/g, (_, v) => vars[v] ?? `{${v}}`);
  const num = (x, d = 2) => new Intl.NumberFormat(idioma, { minimumFractionDigits: d, maximumFractionDigits: d }).format(x);
  const puntos = (x) => num(x * 100, 1);
  const entero = (x) => new Intl.NumberFormat(idioma, { maximumFractionDigits: 0 }).format(x);
  const nbUrl = (n) => `${REPO}/${idioma === "en" ? "Notebooks-EN" : "Notebooks"}/${encodeURIComponent(NOTEBOOKS[n])}`;
  const el = (tag, attrs = {}, html = "") => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "style") e.style.cssText = v; else e.setAttribute(k, v);
    }
    if (html) e.innerHTML = html;
    return e;
  };

  // ─── Partes estáticas ────────────────────────────────────────────────────
  function pintarEspectro() {
    const banda = $("#espectro");
    banda.innerHTML = "";
    EMOCIONES.forEach((e, i) => {
      const f = el("div", { class: "franja" });
      f.appendChild(el("div", { class: "pintura", style: `--i:${i};background-image:url(assets/emociones/${e.slug}.webp)` }));
      banda.appendChild(f);
    });
    let nombres = $(".nombres");
    if (!nombres) {
      nombres = el("div", { class: "nombres", "aria-hidden": "true" });
      banda.after(nombres);
    }
    nombres.innerHTML = EMOCIONES.map((e) => `<span>${e[idioma][0]}</span>`).join("");
  }

  function pintarGaleria() {
    $("#galeria").innerHTML = EMOCIONES.map((e) => `
      <li><figure>
        <img src="assets/emociones/${e.slug}.webp" width="1200" height="718" loading="lazy"
             alt="${idioma === "es" ? "Espectrograma promedio de" : "Average spectrogram of"} ${e[idioma][0].toLowerCase()}, colormap ${e.cmap}">
        <figcaption>
          <span class="nombre">${e[idioma][0]}</span>
          <span class="cmap">${e.cmap}</span>
          <span class="desc">${e[idioma][1]}</span>
        </figcaption>
      </figure></li>`).join("");
  }

  function pintarEtapas() {
    $("#etapas").innerHTML = ETAPAS.map((s) => {
      const [titulo, texto] = s[idioma];
      const estado = s.estado ? `<span class="estado">${t("proceso." + s.estado)}</span>` : "";
      const enlaces = s.nb.map((n) => `<a href="${nbUrl(n)}">${n}</a>`).join("");
      const visual = s.img
        ? `<img src="assets/${s.img}" alt="" loading="lazy">`
        : `<div class="vacio">${t("proceso.vacio")}</div>`;
      return `<li class="etapa${s.estado ? " pendiente" : ""}">
        <div><h3>${titulo}${estado}</h3><p>${texto}</p>
          <p class="nb">${t("proceso.notebook")} ${enlaces}</p></div>
        <div class="visual">${visual}</div></li>`;
    }).join("");
  }

  function traducirEstatico() {
    document.documentElement.lang = idioma;
    document.querySelectorAll("[data-i18n]").forEach((n) => {
      const k = n.getAttribute("data-i18n");
      if (T[idioma][k]) n.innerHTML = T[idioma][k];
    });
    document.querySelectorAll(".idioma button").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.lang === idioma)));
  }

  // ─── Resultados ──────────────────────────────────────────────────────────
  const familiaColor = (e) => {
    if (e.familia === "ml_clasico") return "clasico";
    if (e.entrada === "mel_png" || e.entrada === "png_mel_spec") return "mel";
    if (e.entrada.startsWith("tensor_mdc")) return "mdc";
    if (e.entrada.includes("mfcc")) return "mfcc";
    return "clasico";
  };
  const exp = (id) => datos.experimentos.find((e) => e.id === id);

  function etiqueta(e) {
    const entrada = datos.entradas[e.entrada]?.[idioma] ?? e.entrada;
    let detalle = entrada;
    if (e.run) {
      const cw = e.pesos_clase ? t("run.cw") : t("run.nocw");
      const lr = Number(e.lr).toExponential(0).replace("e-", "e-").replace("+", "");
      detalle = `${entrada}<br>${e.run.split("_")[0]}, lr ${lr}, dropout ${e.dropout}, ${cw}`;
    }
    return `${e.modelo}<small>${detalle}</small>`;
  }

  function filaBarra(e, max, mejor) {
    const fila = el("div", { class: `barra-fila${mejor ? " mejor" : ""}`, role: "listitem" });
    const ancho = Math.min(100, (e.test_macro_f1 / max) * 100);
    fila.innerHTML = `
      <span class="etq">${etiqueta(e)}</span>
      <span class="pista" aria-hidden="true"><span class="relleno" style="--color:var(--${familiaColor(e)});width:${ancho}%"></span></span>
      <span class="valor">${num(e.test_macro_f1)}</span>`;
    fila.setAttribute("aria-label", `${e.modelo}, ${datos.entradas[e.entrada]?.[idioma] ?? ""}${e.run ? ", " + e.run : ""}: macro-F1 ${num(e.test_macro_f1)}`);
    return fila;
  }

  function pintarFiltros() {
    const grupos = ["todos", "imagen_vs_tensor", "transfer_tensor", "bigru", "ml_clasico"];
    $("#filtros").innerHTML = grupos.map((g) =>
      `<button type="button" data-filtro="${g}" aria-pressed="${g === filtro}">${t("filtro." + g)}</button>`).join("");
  }

  function pintarGrafica() {
    const lista = datos.experimentos
      .filter((e) => e.familia !== "exploracion_ravdess")
      .filter((e) => filtro === "todos" || e.familia === filtro)
      .sort((a, b) => b.test_macro_f1 - a.test_macro_f1);
    const max = 0.7;
    const graf = $("#grafica");
    graf.innerHTML = "";
    lista.forEach((e, i) => graf.appendChild(filaBarra(e, max, i === 0)));

    const presentes = new Set(lista.map(familiaColor));
    $("#leyenda").innerHTML = ["mel", "mdc", "mfcc", "clasico"].filter((c) => presentes.has(c))
      .map((c) => `<span><i style="--color:var(--${c})"></i>${t("leyenda." + c)}</span>`).join("") +
      `<span>${t("leyenda.escala")}</span>`;
  }

  function pintarRavdess() {
    const graf = $("#grafica-ravdess");
    graf.innerHTML = "";
    datos.experimentos.filter((e) => e.familia === "exploracion_ravdess")
      .sort((a, b) => b.test_macro_f1 - a.test_macro_f1)
      .forEach((e, i) => graf.appendChild(filaBarra(e, 0.7, i === 0)));
  }

  function bloquePar(filas) {
    return filas.map(([nombre, e]) => `
      <div class="par"><span>${nombre}</span><b>${num(e.test_macro_f1)}</b>
        <span class="mini"><span style="--color:var(--${familiaColor(e)});width:${(e.test_macro_f1 / 0.7) * 100}%"></span></span></div>`).join("");
  }

  function pintarComparaciones() {
    const imgR = exp("resnet18-mel-png"), tenR = exp("resnet18-tensor-mfcc");
    const mdc = exp("bigru-mdc-run2"), mfcc = exp("bigru-mfcc-run3");
    const mfccCw = exp("bigru-mfcc-run1"), mfccNo = exp("bigru-mfcc-run4");
    const mdcCw = exp("bigru-mdc-run1"), mdcNo = exp("bigru-mdc-run4");
    const L = datos.entradas;
    const firmado = (x) => (x >= 0 ? "+" : "−") + puntos(Math.abs(x));
    $("#comparaciones").innerHTML = `
      <article class="comparacion"><h4>${t("comp1.t")}</h4>
        ${bloquePar([[L.mel_png[idioma], imgR], [L.tensor_mfcc_librosa[idioma], tenR]])}
        <p>${t("comp1.p", { d: puntos(imgR.test_macro_f1 - tenR.test_macro_f1) })}</p></article>
      <article class="comparacion"><h4>${t("comp2.t")}</h4>
        ${bloquePar([[L.tensor_mfcc[idioma], mfcc], [L.tensor_mdc[idioma], mdc]])}
        <p>${t("comp2.p", { d: puntos(Math.abs(mfcc.test_macro_f1 - mdc.test_macro_f1)), p: entero(PARAMS_BIGRU.mfcc), q: entero(PARAMS_BIGRU.mdc) })}</p></article>
      <article class="comparacion"><h4>${t("comp3.t")}</h4>
        ${bloquePar([
          [`MFCC, ${t("run.cw")}`, mfccCw], [`MFCC, ${t("run.nocw")}`, mfccNo],
          [`Mel | Δ | ${idioma === "es" ? "cóclea" : "cochlea"}, ${t("run.cw")}`, mdcCw],
          [`Mel | Δ | ${idioma === "es" ? "cóclea" : "cochlea"}, ${t("run.nocw")}`, mdcNo]])}
        <p>${t("comp3.p", { a: firmado(mfccCw.test_macro_f1 - mfccNo.test_macro_f1), b: firmado(mdcCw.test_macro_f1 - mdcNo.test_macro_f1) })}</p></article>`;
  }

  function topModelos(n = 4) {
    return datos.experimentos.filter((e) => e.familia !== "exploracion_ravdess")
      .sort((a, b) => b.test_macro_f1 - a.test_macro_f1).slice(0, n);
  }

  function pintarMapa() {
    const clases = datos.dataset.clases;
    const top = topModelos();
    const celda = (v) => {
      const a = Math.max(0, Math.min(1, (v - 0.3) / 0.5));          // 0.30 → claro, 0.80 → intenso
      const fondo = `color-mix(in srgb, var(--mfcc) ${Math.round(8 + a * 82)}%, var(--papel))`;
      return `<td style="background:${fondo};color:${a > 0.5 ? "#fff" : "var(--tinta)"}">${num(v)}</td>`;
    };
    $("#mapa").innerHTML = `
      <thead><tr><th scope="col">${t("clases.modelo")}</th>${clases.map((c) => `<th scope="col">${CLASES[idioma][c]}</th>`).join("")}</tr></thead>
      <tbody>${top.map((e) => `<tr><th scope="row">${e.modelo}<br><small>${datos.entradas[e.entrada][idioma]}${e.run ? ", " + e.run.split("_")[0] : ""}</small></th>
        ${clases.map((c) => celda(e.f1_por_clase[c])).join("")}</tr>`).join("")}</tbody>`;
  }

  function pintarMatrices() {
    const conMatriz = datos.experimentos.filter((e) => e.matriz_confusion)
      .sort((a, b) => b.test_macro_f1 - a.test_macro_f1);
    if (!matrizActiva) matrizActiva = conMatriz[0].id;
    const sel = $("#selector-matriz");
    sel.innerHTML = conMatriz.map((e) => `
      <button type="button" role="tab" id="tab-${e.id}" aria-selected="${e.id === matrizActiva}" aria-controls="img-matriz"
        tabindex="${e.id === matrizActiva ? 0 : -1}" data-matriz="${e.id}">
        ${e.modelo}<br><small>${datos.entradas[e.entrada][idioma]}${e.run ? ", " + e.run.split("_")[0] : ""}</small></button>`).join("");
    const e = exp(matrizActiva);
    const img = $("#img-matriz");
    img.src = e.matriz_confusion;
    img.alt = `${idioma === "es" ? "Matriz de confusión de" : "Confusion matrix for"} ${e.modelo}, ${datos.entradas[e.entrada][idioma]}`;
    $("#cap-matriz").textContent = t("matrices.cap", { f1: num(e.test_macro_f1) });
  }

  function pintarHallazgos() {
    const g = (id) => exp(id).test_macro_f1;
    const clases = datos.dataset.clases;
    const top = topModelos();
    const prom = clases.map((c) => [c, top.reduce((s, e) => s + e.f1_por_clase[c], 0) / top.length])
      .sort((a, b) => a[1] - b[1]);
    const [c1, c2] = [prom[0], prom[1]];
    // La más clara, sin contar surprised (24–32 muestras de test: su F1 es poco estable)
    const c3 = prom.filter(([c]) => c !== "surprised").pop();
    const nombre = (c) => CLASES[idioma][c];
    const bigru = g("bigru-mfcc-run3"), resnet = g("resnet18-mel-png");
    const items = [
      ["h1", { a: num(resnet), b: num(g("resnet18-tensor-mfcc")), c: num(g("resnet18-tensor-mdc")),
               d: num(g("efficientnet-mel-png")), e: num(g("efficientnet-tensor-mfcc")) }],
      ["h2", { a: num(bigru), b: num(resnet), p: entero(PARAMS_BIGRU.mfcc), x: entero(PARAMS_RESNET18 / PARAMS_BIGRU.mfcc) }],
      ["h3", { c1: nombre(c1[0]), c2: nombre(c2[0]).toLowerCase(), a: num(c1[1]), b: num(c2[1]),
               c3: nombre(c3[0]), c: num(c3[1]) }],
      ["h4", { a: num(g("random-forest-mdc")), b: num(g("xgboost-mdc")) }],
    ];
    $("#hallazgos").innerHTML = items.map(([k, v]) => {
      return `<article class="hallazgo"><h3>${t(k + ".t", v)}</h3><p>${t(k + ".p", v)}</p></article>`;
    }).join("");
  }

  function pintarResultados() {
    if (!datos) return;
    pintarFiltros(); pintarGrafica(); pintarComparaciones(); pintarMapa(); pintarMatrices(); pintarRavdess(); pintarHallazgos();
  }

  function pintarTodo() {
    traducirEstatico(); pintarEspectro(); pintarGaleria(); pintarEtapas(); pintarResultados();
  }

  // ─── Eventos ─────────────────────────────────────────────────────────────
  document.addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    if (b.dataset.lang && b.dataset.lang !== idioma) {
      idioma = b.dataset.lang;
      try { localStorage.setItem("tcoe-idioma", idioma); } catch (_) { /* sin almacenamiento */ }
      pintarTodo();
    } else if (b.dataset.filtro) {
      filtro = b.dataset.filtro; pintarFiltros(); pintarGrafica();
    } else if (b.dataset.matriz) {
      matrizActiva = b.dataset.matriz; pintarMatrices();
      $(`#tab-${matrizActiva}`).focus();
    }
  });
  $("#selector-matriz").addEventListener("keydown", (ev) => {
    if (!["ArrowDown", "ArrowUp", "ArrowLeft", "ArrowRight"].includes(ev.key)) return;
    const tabs = [...ev.currentTarget.querySelectorAll("button")];
    const i = tabs.findIndex((b) => b.dataset.matriz === matrizActiva);
    const paso = ev.key === "ArrowDown" || ev.key === "ArrowRight" ? 1 : -1;
    matrizActiva = tabs[(i + paso + tabs.length) % tabs.length].dataset.matriz;
    ev.preventDefault(); pintarMatrices(); $(`#tab-${matrizActiva}`).focus();
  });

  // ─── Inicio ──────────────────────────────────────────────────────────────
  pintarTodo();
  fetch("datos/resultados.json")
    .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then((json) => { datos = json; pintarResultados(); })
    .catch(() => { $("#grafica").innerHTML = `<p class="nota">${t("error")}</p>`; });
})();
