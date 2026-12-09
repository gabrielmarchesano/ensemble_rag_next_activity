# Predição de Próxima Atividade em Processos de Negócio com Comitês de Modelos de Linguagem

> Projeto de Iniciação Científica — Escola de Artes, Ciências e Humanidades (EACH), Universidade de São Paulo.
>
> **Aluno:** Gabriel Fernandes Marchesano · **Orientadora:** Profa. Karina Valdivia Delgado

Este repositório estende o arcabouço RAG-LLM de Casciani et al. (2025), *Enhancing Next Activity Prediction in Process Mining with Retrieval-Augmented Generation* ([artigo](https://www.sciencedirect.com/science/article/pii/S0306437925001280) · [código original](https://github.com/angelo-casciani/rag_next_activity)), com uma camada de **aprendizado por comitês baseado em *bagging*** para a predição de próxima atividade.

---

## Sobre

O Monitoramento Preditivo de Processos (*Predictive Process Monitoring*) busca prever o comportamento futuro de uma instância de processo ainda em andamento. Uma de suas tarefas é a **predição de próxima atividade**: dado o prefixo de uma *trace* (sequência de eventos com seus atributos), prever qual atividade vem a seguir.

Casciani et al. (2025) propõem um arcabouço baseado em *Retrieval-Augmented Generation* (RAG): os prefixos do histórico são vetorizados e armazenados num banco vetorial (Qdrant) e, no momento da inferência, os prefixos mais similares ao de entrada são recuperados e fornecidos como contexto a um LLM, que prevê a próxima atividade sem treinamento adicional. Os próprios autores apontam como limitação a **variabilidade das predições entre diferentes LLMs** e sugerem métodos *ensemble* como direção futura.

**Objetivo deste projeto:** usar aprendizado por comitês para mitigar essa variabilidade, caracterizando a eficácia da abordagem em *logs* de eventos reais e sintéticos com características operacionais distintas.

## Método: *bagging* sobre o contexto recuperado

No arcabouço original, um único LLM recebe os *k* prefixos mais similares. Aqui, o *bagging* não é aplicado no treinamento (não há treino), e sim na **composição do contexto** fornecido aos modelos durante a etapa *online*:

1. **Recuperação de contexto:** o prefixo de entrada é vetorizado e são recuperados os *k* prefixos mais similares da base histórica (o *pool*).
2. **Amostragem:** para cada LLM, sorteia-se um subconjunto (*bag*) de *n* < *k* prefixos desse *pool*.
3. **Predição em paralelo:** cada *bag* é encapsulada no prompt estruturado do arcabouço e enviada a um LLM diferente, que atua como classificador base.
4. **Votação majoritária:** a atividade prevista pelo maior número de modelos é a resposta final.

A ideia é que o consenso não fique refém de um único exemplo recuperado nem de uma particularidade de um modelo específico: a amostragem dilui o efeito de *traces* ruidosas ou ambíguas, e a votação reduz o impacto de respostas instáveis ou alucinações isoladas.

```
prefixo de entrada ──► Qdrant: pool com os k prefixos mais similares
                                   │
             ┌─────────────────────┼─────────────────────┐
          bag 1 (n)             bag 2 (n)             bag m (n)
             │                     │                     │
           LLM 1                 LLM 2                 LLM m
             └─────────────────────┼─────────────────────┘
                                   ▼
                          votação majoritária ──► próxima atividade
```

O sorteio é determinístico por prefixo (semente fixa combinada com o próprio prefixo), então execuções retomadas ou repetidas geram as mesmas *bags*.

![architecture](images/architecture_nap.png)

*Arcabouço RAG-LLM original (Casciani et al., 2025). A camada de comitê entra entre a recuperação de contexto e o LLM preditor.*

## Experimentos conduzidos

Todas as estratégias são avaliadas sobre a **mesma base de conhecimento e o mesmo conjunto de teste**, para que as diferenças de desempenho possam ser atribuídas à estratégia e não aos dados.

| Estratégia | Descrição | Papel |
|---|---|---|
| **Linha de base (RAG-LLM)** | Um único LLM com os top-*k* recuperados, como em Casciani et al. | Referência para medir o ganho do comitê |
| **kNN** | Votação direta nos rótulos dos prefixos recuperados, sem LLM | Mede o quanto o retrieval sozinho já acerta |
| **Comitê, contexto compartilhado** | Vários LLMs recebem o **mesmo** contexto; votação majoritária | Isola o efeito da votação entre modelos |
| **Comitê, contexto particionado** | O *pool* é dividido em fatias fixas, uma por LLM | Diversidade de contexto sem aleatoriedade |
| **Comitê com *bagging*** | Cada LLM recebe uma *bag* sorteada do *pool* | **Método proposto** |

Variações estudadas no *bagging*:

- **Tamanho do *pool* (*k*)** e **tamanho da *bag* (*n*)**, os dois parâmetros centrais do projeto;
- amostragem **com reposição** (*bootstrap*) e **sem reposição** (*pasting*);
- **sementes** diferentes, para medir a variância do próprio sorteio;
- comitê **heterogêneo** (LLMs diferentes) e **homogêneo** (o mesmo LLM em todas as *bags*), para separar a diversidade que vem do modelo da que vem do contexto.

### *Logs* de eventos

| Tipo | *Log* | Domínio |
|---|---|---|
| Real | BPIC 2012 | Pedidos de empréstimo pessoal (instituição financeira holandesa) |
| Real | BPIC 2013 (*incidents*, *closed problems*) | Gestão de incidentes e problemas de TI (Volvo IT Belgium) |
| Real | BPIC 2017 (*Hospital Billing*) | Faturamento hospitalar |
| Real | Sepsis Cases | Tratamento de ~1.000 pacientes com sepse |
| Real | BPIC 2020 (*International Declarations*) | Declarações de viagens internacionais |
| Sintético | SL2-2v-1r | 27 atividades; atributo numérico que determina um *gateway* |
| Sintético | SL3-multivariant | Alta ramificação e grande número de variantes |
| Sintético | Udon-ya | Restaurante simulado; laços, concorrência e desvios de conceito |

### Métricas

- **Acurácia, precisão, *recall* e F1 macro**, no geral e por faixa de tamanho de prefixo (*earlyness*);
- **Acurácia de cada membro** do comitê, no mesmo conjunto de teste;
- **Algum membro acertou**: teto do que a votação poderia alcançar;
- **Unanimidade**: fração dos prefixos em que todos os membros concordaram;
- **Resposta certa no contexto**: fração dos prefixos em que a próxima atividade verdadeira estava entre os documentos recuperados, no *pool* e na *bag* de cada membro.

## Estrutura do repositório

```
.
├── src/
│   ├── eval.py                  # avaliação em lote
│   ├── main.py                  # modo interativo
│   ├── ensemble.py              # estratégias: baseline, kNN e comitês (compartilhado, particionado, bagging)
│   ├── pipeline.py              # RAGPipeline: modelos locais (HF 4-bit) e via API (OpenAI, Groq, …)
│   ├── vector_store.py          # Qdrant (servidor ou em disco)
│   ├── log_preprocessing.py     # leitura do XES, prefixos, base de conhecimento e conjunto de teste
│   ├── oracle.py                # verificação das respostas e métricas
│   ├── prompts*.json            # prompts com e sem RAG
│   ├── cmd4ensemble.sh          # comandos dos experimentos deste projeto
│   └── cmd4tests.sh             # comandos do artigo original
├── tests/
│   ├── unit/                    # testes (pytest)
│   ├── test_sets/               # conjuntos de teste
│   ├── validation/              # relatórios de cada execução
│   └── checkpoints/             # progresso por prefixo (criado em tempo de execução)
├── logs.zip                     # logs de eventos (descompactar)
└── requirements.txt
```

## Instalação

```bash
git clone https://github.com/gabrielmarchesano/ensemble_rag_next_activity
cd ensemble_rag_next_activity
conda create -n ensemble_nap python=3.10 --yes && conda activate ensemble_nap
pip install -r requirements.txt
unzip logs.zip
```

Crie um `.env` na raiz (preencha só o que for usar):

```env
GROQ_API_KEY=<chave Groq>          # modelos via Groq
HF_TOKEN=<token, começa com hf_>   # modelos locais (Llama exige aceite da licença no Hugging Face)
OPENAI_API_KEY=<chave, sk-...>     # modelos OpenAI
QDRANT_URL=                        # vazio = Qdrant em disco em ./qdrant_data, sem servidor
QDRANT_GRPC_PORT=
```

## Uso

Os comandos rodam **da raiz do repositório**. A primeira execução de uma série usa `--rebuild_db_and_tests True` (monta a base de conhecimento e o conjunto de teste); as seguintes usam `False`, para comparar todas as estratégias nos mesmos prefixos.

```bash
COMMON="--log sepsis.xes --evaluation_modality evaluation-attributes --num_documents_in_context 3"
LLMS=openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b

# Linha de base: 1 LLM com os top-3
python3 src/eval.py $COMMON --rebuild_db_and_tests True --strategy single --llm_id openai/gpt-oss-20b

# kNN (sem LLM)
python3 src/eval.py $COMMON --rebuild_db_and_tests False --strategy knn --knn_k 10

# Comitês
python3 src/eval.py $COMMON --rebuild_db_and_tests False --strategy ensemble --ensemble_mode shared    --ensemble_llms $LLMS
python3 src/eval.py $COMMON --rebuild_db_and_tests False --strategy ensemble --ensemble_mode partition --ensemble_llms $LLMS
python3 src/eval.py $COMMON --rebuild_db_and_tests False --strategy ensemble --ensemble_mode bagging   --ensemble_llms $LLMS --bag_pool_size 9
```

A sequência completa, com as variações do *bagging*, está em [`src/cmd4ensemble.sh`](src/cmd4ensemble.sh).

### Parâmetros do comitê

| Flag | Default | Descrição |
|---|---|---|
| `--strategy` | `single` | `single` (linha de base), `knn` ou `ensemble` |
| `--ensemble_llms` | — | LLMs do comitê, separados por vírgula (repetir um id gera um comitê homogêneo) |
| `--ensemble_mode` | `partition` | `shared`, `partition` ou `bagging` |
| `--num_documents_in_context` | `3` | No *bagging*: tamanho da *bag* (*n*) entregue a cada LLM |
| `--bag_pool_size` | *n* × nº de LLMs | Tamanho do *pool* recuperado (*k*) |
| `--bag_replacement` | `True` | `True` = com reposição (*bootstrap*); `False` = sem reposição |
| `--bag_seed` | `10` | Semente do sorteio das *bags* |
| `--knn_k` | `10` | [kNN] vizinhos recuperados |
| `--knn_weighting` | `count` | [kNN] `count` (1 voto por vizinho) ou `score` (voto ponderado pela similaridade) |

Os parâmetros do arcabouço original (`--llm_id`, `--embed_model_id`, `--prefix_base`, `--prefix_gap`, `--rag`, `--earlyness_buckets` etc.) continuam disponíveis; ver `python3 src/eval.py --help`.

### Execução via API e retomada

Para rodar sem GPU local, o pipeline suporta a API da **Groq**. No plano gratuito os limites são por modelo, então um comitê de modelos diferentes aproveita uma cota para cada membro. Parâmetros úteis: `--requests_per_minute`, `--max_retries` e `--reasoning_effort`.

Cada prefixo avaliado é gravado em `tests/checkpoints/`. Se a cota da API acabar, a execução termina com código `3`; rodar o mesmo comando depois retoma de onde parou (`--resume True`, padrão). Modelos locais em 4 bits podem ser executados no Kaggle (GPU T4) sem esses parâmetros.

### Resultados

Cada execução grava em `tests/validation/` um relatório com a configuração completa, as métricas gerais e por faixa de *earlyness*, as métricas do comitê e todas as predições individuais.

## Testes

```bash
pip install pytest
pytest                # suíte rápida: sem GPU, sem API, sem servidor Qdrant
pytest -m slow        # com modelo de embedding real
```

## Créditos e licença

Trabalho derivado de [angelo-casciani/rag_next_activity](https://github.com/angelo-casciani/rag_next_activity) (Sapienza University of Rome), distribuído sob a mesma licença **GNU GPL** ([LICENSE](LICENSE)). O pipeline RAG base, os *logs* de eventos e a figura de arquitetura vêm do trabalho original.

```bibtex
@article{CASCIANI2026102642,
  title   = {Enhancing next activity prediction in process mining with Retrieval-Augmented Generation},
  author  = {Angelo Casciani and Mario Luca Bernardi and Marta Cimitile and Andrea Marrella},
  journal = {Information Systems},
  volume  = {137},
  pages   = {102642},
  year    = {2026},
  doi     = {10.1016/j.is.2025.102642},
  url     = {https://www.sciencedirect.com/science/article/pii/S0306437925001280}
}
```
