import os
from pathlib import Path
import chromadb
from openai import OpenAI

script_dir = Path(__file__).parent
env_file = script_dir / ".env"

#Problema leitura chave API \n
openai_key = None
if env_file.exists():
    with open(env_file, 'r') as f:
        for line in f:
            if line.startswith("OPENAI_API_KEY="):
                openai_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                break

if not openai_key:
    raise ValueError("OPENAI_API_KEY não encontrada no ficheiro .env")

client = OpenAI(api_key=openai_key)

# 2. Setup do Chroma
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="docs_rag_jardinagem")

docs = [
    {
        "id": "doc1",
        "text": "Guia de rega para Jiboias: Esta planta gosta de solo húmido, mas nunca encharcado. Borrifar água nas folhas ajuda a manter a humidade alta.",
        "metadata": {"planta": "jiboia"}
    },
    {
        "id": "doc2",
        "text": "Como propagar Zamioculcas: A propagação pode ser feita por estacas de folhas ou divisão de rizomas. Cresce lentamente mas é muito resistente.",
        "metadata": {"planta": "zamioculca"}
    },
    {
        "id": "doc3",
        "text": "A Espada-de-São-Jorge (Sansevieria) é ideal para interiores e purificação do ar. Tolera ambientes com pouca luz e necessita de pouca rega.",
        "metadata": {"planta": "espada_sao_jorge"}
    },
    {
        "id": "doc4",
        "text": "Monsteras (Costela-de-Adão) precisam de luz indireta brilhante. Folhas amareladas geralmente indicam excesso de água nas raízes.",
        "metadata": {"planta": "monstera"}
    }
]

collection.add(
    ids=[doc["id"] for doc in docs],
    documents=[doc["text"] for doc in docs],
    metadatas=[doc["metadata"] for doc in docs]
)

# ============ FLUXO RAG DE EXECUÇÃO ============

query = "Notei que as folhas da minha Costela-de-Adão estão a ficar amarelas. O que pode ser e como devo cuidar do ambiente dela?"

# Procurar no chroma os 2 documentos mais semelhantes
results = collection.query(
    query_texts=[query],
    n_results=2
)

# output como bloco de texto unico
documentos_contexto = "\n\n".join(results["documents"][0])

# estrturar funcionamento do modelo
messages = [
    {
        "role": "system",
        "content": (
            "És um especialista em botânica e cuidado de plantas de interior. "
            "Responde à pergunta do utilizador utilizando EXCLUSIVAMENTE as informações fornecidas no contexto dos documentos. "
            "Se o contexto não contiver a resposta ou não fornecer dados suficientes, diz explicitamente que não tens informação suficiente para responder."
        )
    },
    {
        "role": "user",
        "content": f"""Utiliza os documentos de contexto abaixo para responder à pergunta.

Contexto dos documentos:
{documentos_contexto}

Pergunta:
{query}

Resposta baseada estritamente no contexto:"""
    }
]

# LLM
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages,
    temperature=0.2, # Temperatura mais baixa diminui a criatividade e foca na precisão do contexto
    max_tokens=250
)

# Exibir os resultados e a validação do pipeline
resposta_modelo = response.choices[0].message.content

print(f"=== PIPELINE RAG ATIVO ===\n")
print(f"Pergunta do Utilizador: '{query}'\n")
print(f"Documentos recuperados pelo Chroma para o contexto:\n{documentos_contexto}\n")
print(f"--- Resposta Final da OpenAI ---\n{resposta_modelo}")
