from pathlib import Path
from llama_cpp import Llama


# 1. Rutas portables: Las rutas en C:\repositorios_github\... funcionan perfecto en tu máquina actual, 
# pero si luego quieres que alguien más clone tu portafolio y lo ejecute sin editar el código,
# recuerda cambiarlas a rutas relativas con Path(__file__).resolve().

# 2. Acoplamiento de rutas: Si más adelante quieres reutilizar la misma clase LLM con distintos
# system_prompt.md (por ejemplo, un agente tutor y otro programador), 
# bastará con recibir ruta_sistema como parámetro en el __init__.



ruta_archivo_prompt_sistema = r"C:\repositorios_github\python-portfolio\project_3_LLM_applications\prompts\system_prompt.md"
ruta_archivo_prompt_usuario = r"C:\repositorios_github\python-portfolio\project_3_LLM_applications\prompts\user_prompt.md"


#Clase LLM para encapsular la funcionalidad del modelo
class LLM:
    def __init__(self, model):
        self.model = model
        self.max_tokens = 4000
        self.temperature = 0.5
        self.ruta_archivo_prompt_sistema = ruta_archivo_prompt_sistema
        self.ruta_archivo_prompt_usuario = ruta_archivo_prompt_usuario
        self.messages = [
            {"role": "system", "content":''},
            {"role": "user", "content": ''}
            ]
        self._cargar_prompt_de_sistema(self.ruta_archivo_prompt_sistema)

    def _cargar_texto(self, ruta_archivo) :
        """Lee el contenido de un archivo de texto o markdown."""
        return Path(ruta_archivo).read_text(encoding="utf-8")

    def _cargar_prompt_de_sistema(self, ruta_archivo):
        """Carga un prompt de sistema desde un archivo externo."""
        system_prompt = self._cargar_texto(ruta_archivo)
        self.messages[0]["content"] = system_prompt

    def _cargar_prompt_de_usuario(self, ruta_archivo): # Para implementar cuando vayamos guardando el prompt de usuario en un archivo externo . 
         """Carga un prompt de usuario desde un archivo externo."""
         user_prompt = self._cargar_texto(ruta_archivo)
         self.messages[1]["content"] = user_prompt

    
            
    
    #Método que invocaremos usando una instancia para comunicarnos con el LLM 
    def chat(self, user_prompt, max_tokens=None, temperature=None):
        """Genera una respuesta del modelo a partir de los mensajes proporcionados."""

        self.messages[1]["content"] = user_prompt
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        # Generar la respuesta usando el modelo
        response = self.model.create_chat_completion(
            messages = self.messages,
            max_tokens=tokens,
            temperature=temp
            )
         
        return response["choices"][0]["message"]["content"]

    
if __name__ == "__main__":
    local_model = Llama(
        model_path=r"C:\Agentes\models\Qwen\qwen2.5-3b-instruct-q4_k_m.gguf",
        n_ctx=8192,
        n_threads=4,
        n_gpu_layers=0,
        verbose=False
    )

    llm = LLM(local_model)
    output = llm.chat(user_prompt="Saluda al usuario y dile quien eres")
    print(output)

