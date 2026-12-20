Claude, actúa como responsable técnico del proyecto y constrúyelo directamente en el espacio de trabajo. Si estás en Claude Code, revisa el repositorio, sus instrucciones y el estado de Git antes de editar. Si comienzas desde cero, considera React y TypeScript para la interfaz, Python para procesamiento musical y un servicio local restringido a localhost. Elige otra arquitectura si la validas mejor para este equipo.

Organiza el trabajo por módulos. Define primero el contrato de eventos y proporciona a cada agente límites claros de archivos y pruebas. Puedes repartir investigación de modelos, procesamiento de audio, digitación, visión, interfaz, sincronización, exportación y control de calidad. Mantén un registro breve de decisiones y pruebas en el repositorio para poder retomar sesiones largas.

Reduce primero el mayor riesgo técnico. Ejecuta una inferencia sobre audio nuevo y conecta su salida a una tablatura y un mástil reproducibles. Una vez validado ese recorrido, completa el resto del alcance. Pide a un agente independiente, si está disponible, que intente romper el flujo con archivos desconocidos. Corrige los fallos y repite las pruebas antes de entregar. Si solo dispones del chat, genera los archivos completos organizados por ruta y especifica las pruebas que requieren ejecución externa.

OBJETIVO Y REFERENCIAS

Construye una aplicación original para aprender solos y riffs de guitarra a partir de una grabación. Quiero arrastrar un video de un guitarrista que nunca hayas visto, obtener su tablatura estimada y practicar frase por frase viendo simultáneamente la interpretación, la tablatura y el mástil. El producto es la herramienta de práctica, no el reel promocional ni una página de presentación.

Reel de referencia https://www.instagram.com/reel/Dg7CY9bs69X/
Manual funcional https://orbkord.net/manual/guitar

Consulta las referencias si tienes acceso. Este encargo es autosuficiente si Instagram falla. Usa una marca y recursos propios. Implementa el comportamiento con tecnología disponible legalmente, sin depender de servicios privados de OrbKord. Interfaz y documentación en español. Prioriza macOS y el uso local sin suscripción. Si el repositorio ya fija otra plataforma, conserva su arquitectura compatible y explica la decisión.

AUTONOMÍA

Puedes utilizar todas las herramientas disponibles y pertinentes, incluidos navegador, terminal, investigación, documentación oficial, conectores autorizados, modelos de audio y visión, análisis de archivos, generación de recursos, compilación y pruebas automatizadas. Usa tantos agentes y subagentes como consideres útiles, sin un máximo impuesto por mí, y paraleliza tareas independientes. Si el entorno carece de agentes, ejecuta tú las mismas tareas. Coordina e integra el trabajo y verifica cada resultado. No inventes accesos ni ejecuciones.

Toma decisiones técnicas reversibles sin pedirme confirmación. Puedes crear y modificar archivos del proyecto, instalar dependencias en un entorno aislado y ejecutar el producto. Preserva cambios existentes. Pide autorización antes de generar gastos, subir grabaciones privadas, publicar o efectuar cambios destructivos. Si algo falla, diagnostica, prueba alternativas y continúa con las partes independientes. El plan es el inicio del trabajo. Sigue hasta entregar una aplicación ejecutable o agotar las vías disponibles ante un bloqueo concreto.

EXPERIENCIA QUE QUIERO

1. Al abrir, ofrece arrastrar un archivo, elegirlo o pegar un enlace compatible. Acepta MP4, MOV, WAV y MP3. Integra enlaces de YouTube e Instagram cuando exista acceso permitido al medio. Si el enlace solo permite reproducción y no análisis, explícalo y ofrece importar el archivo. Permite elegir guitarra sola o con banda, recortar el fragmento, definir afinación y cejilla. Predetermina seis cuerdas E2 A2 D3 G3 B3 E4 y 24 trastes. Muestra progreso real, cancelación y reintento.

2. En escritorio, coloca el video a la izquierda y la frase actual a la derecha. Encima de la tablatura muestra «Frase 3 de 15», un título musical descriptivo, tonalidad y escala probables, técnicas y una indicación breve para tocarla. Los valores proceden del análisis. Debajo, dibuja seis líneas con la primera cuerda arriba, números de traste, divisiones de compás, silencios y técnicas. La tablatura se desplaza suavemente bajo un cursor vertical cian. Resalta las notas activas y permite pulsar cualquier nota para saltar a su instante.

3. Bajo el reproductor, muestra un diapasón horizontal de ancho completo con cuerdas, trastes numerados, marcadores, zona de la mano, patrón de escala, tónicas y notas activas. Distingue cada categoría con forma y color. El mismo evento debe activar la cuerda y el traste correctos en ambas vistas. Admite orientación para zurdos. Usa fondo azul casi negro, texto claro, cian para reproducción, verde menta para la escala y coral para tónicas. Mantén los números legibles. En pantallas pequeñas apila las vistas y conserva los controles al alcance.

4. Incluye reproducción, pausa, posición y duración, avance y retroceso por frase, bucle de frase y bucle A–B ajustable, velocidad de 0.25× a 1.5× sin alterar afinación, metrónomo con cuenta previa y volumen independiente. Alterna audio original, guitarra aislada si está disponible y síntesis de la tablatura para comprobar lo transcrito. Distingue claramente estas fuentes. Permite marcar el primer pulso, desplazar la cuadrícula un pulso, corregir BPM y compás y ajustar el desfase de la tablatura en milisegundos sin modificar el archivo original. Incluye atajos y navegación por teclado.

MOTOR MUSICAL REAL

5. Decodifica medios con FFmpeg o equivalente. Conserva la referencia temporal original incluso tras recortar o separar pistas. Para bandas, evalúa un separador con pista de guitarra y documenta sus límites. No etiquetes un residual con otros instrumentos como guitarra limpia. Procesa en segundo plano, guarda resultados en caché por contenido, parámetros y versión de modelo. Evita bloquear la interfaz y proporciona una ruta para CPU.

6. Implementa transcripción local basada en audio. Evalúa Basic Pitch u otro modelo mantenido y compatible con la licencia del proyecto. Verifica instalación y pesos con una inferencia real. Extrae inicio, fin, altura MIDI, intensidad, curva de afinación y confianza disponible. Conserva notas simultáneas. Estima tempo, pulsos, tonalidad y escala por segmentos. Separa frases mediante silencios, cadencias y patrones rítmicos. Conserva tiempos expresivos además de la cuadrícula cuantizada. Detecta bends, vibrato, slides, hammer-ons y pull-offs cuando haya evidencia. Distingue estimaciones de datos confirmados y permite corregirlas.

7. Para cada altura genera las posiciones posibles según afinación y cejilla. Optimiza la secuencia completa mediante programación dinámica o búsqueda en haz. Penaliza saltos, extensiones incómodas y cambios innecesarios de posición. Impide dos notas simultáneas incompatibles en la misma cuerda. Considera cuerdas al aire, notas sostenidas y continuidad de ligados. Si hay varias digitaciones plausibles, ofrece alternativas. Señala notas fuera de rango. Nunca presentes la cuerda inferida solo por audio como certeza.

8. Añade un modo avanzado audiovisual. Localiza el mástil, estima la perspectiva y las líneas de trastes y cuerdas, sigue la mano y combina la evidencia visual con los candidatos de audio. Admite calibración manual y video en espejo. Si la mano está oculta o no se distingue, vuelve al audio y muestra la limitación. Guarda ambas versiones y permite compararlas resaltando diferencias, elegir la activa y recalcular una frase sin perder ediciones. Si no puedes ejecutar visión real, deja el modo explícitamente pendiente y conserva operativo el análisis local.

9. Usa un reloj maestro del medio para video, sonido, cursor, frase y diapasón. Recalcula el estado al buscar, cambiar velocidad, pausar o repetir. Evita temporizadores independientes que acumulen deriva. Define un modelo de proyecto versionado con referencia al medio, afinación, tempo, frases, versiones y eventos con identificador estable, tiempo, altura, cuerda, traste, técnica, confianza, procedencia y correcciones.

10. Permite añadir, eliminar, mover y editar notas, cambiar digitación, corregir duración y técnicas, dividir o unir frases, deshacer y rehacer. Guarda automáticamente y permite reabrir y volver a vincular el medio. Exporta proyecto editable, tablatura en PDF, MIDI y MusicXML con cuerda y traste. Incluye exportación de video de práctica a 1080p y 30 fps con audio sincronizado, frase, tablatura y mástil. Verifica los archivos generados. No incluyas controles decorativos ni resultados precargados disfrazados de análisis.

PRUEBAS DE ACEPTACIÓN

• Crea material de prueba original con notas y tiempos conocidos. Incluye una melodía, un acorde, un silencio y una técnica expresiva. Prueba también una toma real autorizada si está disponible. Informa por separado de los resultados sintéticos y reales.
• Importa dos grabaciones distintas que no formen parte de los datos de la interfaz. Cambia una nota y desplaza el inicio 500 ms en una tercera variante. Verifica que la salida cambie en altura y tiempo de forma coherente. El silencio no debe producir una frase inventada.
• Mide precisión y cobertura de notas con tolerancia de inicio de 50 ms y altura de 50 cents cuando exista referencia. Evalúa la digitación por separado solo si conoces la cuerda real. Reporta errores concretos. No prometas exactitud universal.
• Comprueba visualmente reproducción, búsqueda, pausa, velocidades 0.5× y 1× y diez repeticiones de un bucle. Objetivo de desfase visual inferior a 80 ms respecto al reloj del medio. Distingue el desfase de interfaz del error de transcripción. Indica qué mediste y cómo.
• Edita una nota, guarda, cierra, vuelve a abrir y verifica la edición en pantalla y en las exportaciones aplicables. Prueba archivo corrupto, video sin audio, red ausente, modelo ausente y cancelación. Revisa errores de consola y ejecútalo desde una instalación limpia cuando sea posible.

ENTREGA

Deja el código completo, dependencias fijadas, instrucciones de instalación y arranque, configuración de ejemplo sin secretos, licencia y tamaño de modelos, pruebas reproducibles y una muestra original. Proporciona un comando sencillo de inicio y un paquete ejecutable si puedes compilarlo. Entrega enlaces o rutas reales y explica en español cómo probar mi primer solo. Resume cada función como verificada, implementada sin verificar o pendiente, junto con evidencias y limitaciones. Si falta alguna dependencia externa, indica exactamente qué falta y deja funcionando lo demás. No declares terminado el proyecto solo porque compila.
