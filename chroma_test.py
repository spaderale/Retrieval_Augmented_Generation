""" Embedding: Traduzir dados complexos em array de vetores.
    Nearest Neighbor Search - Encontrar os vetores com menor distancia.
    Pitagoras para calcular dist.
"""
"""
    DISTANCIA EUCLIDIANA:
    1. 'dst1' calcula a diferença horizontal ao quadrado: $\Delta x^2 = (x_1 - x_2)^2$
    2. 'dst2' calcula a diferença vertical ao quadrado: $\Delta y^2 = (y_1 - y_2)^2$
    3. O retorno faz a soma desses catetos ao quadrado e aplica a raiz quadrada (elevado a 0.5),
   descobrindo a hipotenusa, que é a distância em linha reta entre os pontos.

    Mesma métrica Distância L2 que o ChromaDB utiliza por padrão para calcular o 'score' de proximidade
    entre os vetores de texto.
"""
def distancia(p1, p2):
    dst1 = (p1[0] - p2[0]) ** 2
    dst2 = (p1[1] - p2[1]) ** 2
    return (dst1 + dst2) ** 0.5

rslt1 = distancia((2, 3), (2.1, 3.2))
rslt2 = distancia((2, 3), (9, 1))

print(f"rslt1: {rslt1} \nrslt2: {rslt2} \n")

import chromadb

chroma_client = chromadb.Client()

# 2. Criar ou obter a coleção
collection = chroma_client.create_collection(name="estudos_jardinagem")

# 3. database
docs = [
    {
        "id": "doc1",
        "text": "Guia de rega para Jiboias: Esta planta gosta de solo húmido, mas nunca encharcado. Borrifar água nas folhas ajuda a manter a humidade alta.",
        "metadata": {"planta": "jiboia", "topico": "rega"}
    },
    {
        "id": "doc2",
        "text": "Como propagar Zamioculcas: A propagação pode ser feita por estacas de folhas ou divisão de rizomas. Cresce lentamente mas é muito resistente.",
        "metadata": {"planta": "zamioculca", "topico": "propagacao"}
    },
    {
        "id": "doc3",
        "text": "A Espada-de-São-Jorge (Sansevieria) é ideal para interiores e purificação do ar. Tolera ambientes com pouca luz e necessita de pouca rega.",
        "metadata": {"planta": "espada_sao_jorge", "topico": "interiores"}
    },
    {
        "id": "doc4",
        "text": "Monsteras (Costela-de-Adão) precisam de luz indireta brilhante. Folhas amareladas geralmente indicam excesso de água nas raízes.",
        "metadata": {"planta": "monstera", "topico": "luz"}
    },
    {
        "id": "doc5",
        "text": "Dicas gerais de jardinagem em apartamentos: Priorize vasos com boa drenagem e use substrato leve para evitar a compactação do solo.",
        "metadata": {"planta": "geral", "topico": "apartamento"}
    }
]

# 4. Adicionar os documentos ao banco vetorial
collection.add(
    ids=[doc["id"] for doc in docs],
    documents=[doc["text"] for doc in docs],
    metadatas=[doc["metadata"] for doc in docs]
)

print("--- Banco Vetorial Chroma carregado com sucesso! ---\n")

query_1 = "Qual planta aguenta lugar escuro e quase não precisa de água?"
results_1 = collection.query(query_texts=[query_1], n_results=1)

print(f"Query 1: '{query_1}'")
print(f"Documento mais relevante encontrado: {results_1['documents'][0][0]}")
print(f"Metadata: {results_1['metadatas'][0][0]}\n")

query_2 = "Como fazer mudas de plantas?"
results_2 = collection.query(query_texts=[query_2], n_results=2)

print(f"Query 2: '{query_2}'")
print("Top 2 documentos encontrados:")
for i, doc_text in enumerate(results_2['documents'][0]):
    print(f" {i+1}: {doc_text}")

"""
    Retriever: transformar a pergunta/input em vetores e search neighbor para rersposta
    (o mesmo para documentos)
    Generation: Analise semantica do modelo
"""
