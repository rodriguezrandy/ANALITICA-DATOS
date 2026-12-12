# Configuración del LLM del agente

El agente es independiente del proveedor. Hay dos modos en `config/config.yaml`, sección `assistant`.

## Modo anthropic (Claude)
    provider: anthropic
    model: claude-sonnet-5-5
Clave en `.env`: `ANTHROPIC_API_KEY=...`. Es de pago por uso.

## Modo openai_compatible (alternativas gratuitas o locales)
Sirve para cualquier servicio que acepte el formato `/chat/completions` con herramientas (tool calling).
Se configuran `base_url` y `model` en el YAML, y la clave (si el servicio la pide) en `.env` como `LLM_API_KEY=...`.

### Groq (capa gratuita, requiere cuenta)
    provider: openai_compatible
    base_url: https://api.groq.com/openai/v1
    model: llama-3.3-70b-versatile
### Google Gemini (capa gratuita en AI Studio)
    provider: openai_compatible
    base_url: https://generativelanguage.googleapis.com/v1beta/openai/
    model: gemini-2.0-flash
### Ollama (modelo local, sin cuenta ni costo)
Instalar Ollama, descargar un modelo con soporte de herramientas y dejarlo corriendo:
    ollama pull qwen2.5:7b
Configuración:
    provider: openai_compatible
    base_url: http://localhost:11434/v1
    model: qwen2.5:7b
No necesita `LLM_API_KEY`. Desde un contenedor de la VPS la dirección es `http://host.docker.internal:11434/v1`.

## Notas
- Los nombres de modelo y los límites de la capa gratuita cambian con el tiempo: verifica el modelo vigente en la
  consola del proveedor.
- Los modelos pequeños (7B) llaman a las herramientas con menos fiabilidad que los grandes. Si el agente no usa una
  herramienta, prueba un modelo más grande o reformula la pregunta con más detalle.
- Las claves van solo en `.env` (local o VPS), nunca en el repositorio.
