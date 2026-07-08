**Arquitetura:** RAG (Retrieval-Augmented Generation) básico utilizando armazenamento volátil (in-memory).
**Vector Database:** ChromaDB.Métrica de Distância: Euclidiana ($L_2$).Mecanismo: Conversão de strings para embeddings, indexação e cálculo de similaridade vetorial via query para recuperação dos top-N documentos mais próximos (menor distância).
**LLM:** API da OpenAI via endpoint chat.completions (modelo: gpt-4o-mini).Parâmetros de Geração: temperature=0.2 para mitigar alucinações e restringir o output à base de conhecimento injetada.
**Pipeline dados:** Cálculo analítico da distância euclidiana, ingestão, vetorização e armazenamento de documentos de texto com metadados estruturados.Busca vetorial (Retrieval) para extração de strings relevantes com base em proximidade espacial.
**Injeção de Contexto - Prompt Engineering** via blocos estruturados em papéis de execução (system para diretivas de restrição e user para passagem de dados/query).Inferência e geração de resposta condicionada.

```bash
python3 -m venv venv
source venv/bin/activate
pip install chromadb openai python-dotenv
```
