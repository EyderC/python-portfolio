from pathlib import Path
from llama_cpp import Llama

def cargar_texto(ruta_archivo: str) -> str:
    """Lee el contenido de un archivo de texto o markdown."""
    return Path(ruta_archivo).read_text(encoding="utf-8")

# 1. Cargar el modelo (puedes cambiar a Llama 3, Gemma o LFM sin tocar el resto del código)
llm = Llama(
    model_path=r"C:\Agentes\models\Qwen\qwen2.5-3b-instruct-q4_k_m.gguf",
    n_ctx=8192,
    n_threads=4,
    n_gpu_layers=0,
    verbose=False
)

# 2. Cargar prompts desde archivos externos
system_prompt = cargar_texto(r"C:\repositorios_github\python-portfolio\project_3_LLM_applications\prompts\system_prompt.md")
user_prompt = cargar_texto(r"C:\repositorios_github\python-portfolio\project_3_LLM_applications\prompts\user_prompt.md")

# 3. Estructurar la conversación de forma agnóstica al modelo
mensajes = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt}
]

# 4. Generar respuesta usando create_chat_completion (aplica la plantilla automáticamente)
output = llm.create_chat_completion(
    messages=mensajes,
    max_tokens=4000,
    temperature=0.5
)

# Extraer e imprimir el resultado limpio
respuesta = output["choices"][0]["message"]["content"]
print(respuesta)