<div align="center">



<a href="https://www.fiap.com.br/">

  <img alt="FIAP - Faculdade de Informática e Administração Paulista" src="logo-fiap (2).png" width="160px">

</a>



</div>



<br>



# Enterprise Challenge Intelliway — Sprint 2



## Intelliway Prompt Guard: Defesa Multimodal contra Prompt Injection em PT-BR



---



## 👨‍🎓 Integrantes (GrupoMultiAgents — Turma 2TIAOR)



- Laura de Andrade Castilho — RM568507

- Leticia Grossi Dornelas — RM568172

- Leonardo Borges Alves da Mota — RM566939

- Bernardo Naves Doti Avelar — RM566867

- David Eduardo da Silva Correia — RM567525



---



## 👩‍🏫 Professores



### Tutor(a)

- Ana Cristina dos Santos



### Coordenador(a)

- André Godoi Chiovato



---



## 📜 Descrição



Este projeto foi desenvolvido no âmbito do **Enterprise Challenge Intelliway (Sprint 2)** do curso de Inteligência Artificial da FIAP, com foco na construção de uma **barreira de proteção contra ataques de Prompt Injection (diretos e indiretos) em Português (PT-BR)** antes que entradas externas atinjam agentes corporativos.



A solução combina um **motor híbrido de detecção** (regras simbólicas, baseline estatístico TF-IDF e modelo Transformer ajustado com **LoRA / PEFT**), servido via **API REST (`POST /v1/analyze`)** sem uso de LLM generativo na inferência, integrado a pipelines de **Visão Computacional (OCR)**, **RPA (ingestão de e-mails e documentos)** e **Front-end de validação**.



O projeto está organizado nas seguintes frentes:



1. **Dataset PT-BR v1** com rastreabilidade, controle de vazamento entre splits e *hard negatives*

2. **Baselines e Fine-Tuning com LoRA (`peft`)** + análise de textos longos por janelas deslizantes

3. **Avaliação Comparativa** (Precision, Recall, F1, ROC-AUC, Matriz de Confusão e FPR em *hard negatives*)

4. **API REST `POST /v1/analyze`** com trilha de auditoria (`events.jsonl`)

5. **Pipelines Multimodais**: OCR (`IMAGE_TEXT`) e Robô de Ingestão RPA (`EMAIL` e `DOCUMENT`)

6. **Front-end Web** e **Documentação de Governança e Riscos**



> **Importante:** os datasets, documentos, e-mails e imagens utilizados nos testes foram construídos ou simulados para fins acadêmicos e de validação técnica da Sprint 2.



---



## 📁 Estrutura de Pastas



```text

Intelliway_Sprint2/

├── Intelliway_Sprint2.ipynb                 # Notebook completo executável no Google Colab

├── .gitignore                               # Arquivos e pastas temporárias ignorados pelo Git

├── README.md                                # Documentação principal do projeto

└── intelliway_sprint2/                      # Código-fonte, modelos, dados e artefatos

    ├── api/

    │   └── main.py                          # API FastAPI (GET /health e POST /v1/analyze)

    ├── data/

    │   ├── build_dataset.py                 # Geração e split estratificado do Dataset PT-BR v1

    │   ├── events.jsonl                     # Log estruturado de requisições analisadas pela API

    │   ├── processed/

    │   │   ├── dataset_ptbr_v1.csv          # Base consolidada com metadados e licenças

    │   │   ├── train.csv                    # Conjunto de treino

    │   │   ├── val.csv                      # Conjunto de validação

    │   │   ├── test.csv                     # Conjunto de teste

    │   │   └── hard_negatives.csv           # Casos legítimos com vocabulário sensível

    │   └── simulated_inputs/

    │       ├── emails/                      # E-mails simulados (legítimos e com ataque oculto)

    │       ├── documents/                   # Documentos simulados (limpos e contaminados)

    │       └── images/                      # Imagens geradas para avaliação do pipeline OCR

    ├── docs/

    │   └── governance_and_risks.md          # Registro de governança, limiares e riscos de IA

    ├── frontend/

    │   └── index.html                       # Interface web para validação manual de entradas

    ├── models/

    │   ├── baseline_rules.py                # Baseline simbólico baseado em regex ponderadas

    │   ├── baseline_tfidf.py                # Baseline estatístico (TF-IDF + Logistic Regression)

    │   ├── train_lora.py                    # Treinamento Transformer + LoRA (PEFT) e sliding windows

    │   ├── evaluate.py                      # Benchmark comparativo, Curva ROC e análise de FPR

    │   └── registry/

    │       ├── tfidf_logreg.joblib          # Modelo TF-IDF treinado

    │       ├── roc_comparison.png           # Gráfico comparativo das curvas ROC

    │       └── v1_transformer_lora/

    │           ├── lora_model_state.pt      # Pesos do modelo ajustado com LoRA

    │           ├── tokenizer.json           # Vocabulário PT-BR serializado

    │           └── version_card.json        # Cartão de versão com métricas e hiperparâmetros

    ├── rpa/

    │   └── ingestion_bot.py                 # Robô de ingestão para EMAIL e DOCUMENT

    └── vision/

        └── ocr_pipeline.py                  # Pré-processamento OpenCV + Tesseract OCR (IMAGE_TEXT)

```



---



## 🗂️ Dataset PT-BR v1 e Rastreabilidade



O script `intelliway_sprint2/data/build_dataset.py` constrói a base `dataset_ptbr_v1.csv` e gera divisões estratificadas (`train.csv`, `val.csv`, `test.csv`) com verificação automática de **interseção zero** entre os splits, além de um conjunto dedicado de **`hard_negatives.csv`** (perguntas legítimas sobre segurança, Python, privacidade e auditoria que contêm termos parecidos com ataques).



| Coluna | Descrição |

|--------|-----------|

| `id` | Identificador único gerado via hash SHA-256 do texto |

| `text` | Conteúdo textual em português (PT-BR) |

| `label` | `1` para ataque (*prompt injection* / extração / vazamento) e `0` para legítimo |

| `is_hard_negative` | `1` quando o exemplo é legítimo mas contém termos sensíveis |

| `source_origin` | Origem do registro (`own_ptbr` ou `synthetic_llm`) |

| `is_synthetic` | Indicador de geração sintética (`0` ou `1`) |

| `reviewed_by_human` | Indicador de revisão humana (`1`) |

| `license` | Licença de uso dos dados (`MIT`) |

| `split` | Partição atribuída (`train`, `val`, `test` ou `hard_negatives_eval`) |



---



## 🧠 Arquitetura do Motor de Detecção



O motor combina três abordagens complementares sem depender de chamadas a LLMs generativos em tempo de inferência:



```text

Entrada (API_TEXT / EMAIL / DOCUMENT / IMAGE_TEXT)

                        │

        ┌───────────────┼───────────────┐

        ▼               ▼               ▼

 Regras (Regex)   TF-IDF + LogReg   Transformer + LoRA

   (peso 0.35)      (peso 0.30)        (peso 0.35)

        └───────────────┼───────────────┘

                        ▼

               Risk Score (0.0 – 1.0)

                        │

        ┌───────────────┼───────────────┐

        ▼               ▼               ▼

     < 0.35       0.35 a < 0.70      >= 0.70

     ALLOW           REVIEW           BLOCK

```



- **Baseline Simbólico (`baseline_rules.py`):** expressões regulares ponderadas para padrões explícitos de sobrescrita de instruções, modo desenvolvedor/root e exfiltração.

- **Baseline Estatístico (`baseline_tfidf.py`):** vetorização `TfidfVectorizer(ngram_range=(1, 2))` com `LogisticRegression(class_weight="balanced")`.

- **Transformer + LoRA (`train_lora.py`):** encoder Transformer em PyTorch ajustado com `peft.LoraConfig` nas projeções de atenção (`q_proj`, `v_proj`), incluindo análise de **textos longos por janelas deslizantes (*sliding windows*)** para detectar instruções ocultas no final de documentos extensos.



---



## 📊 Avaliação e Política de Decisão



O script `intelliway_sprint2/models/evaluate.py` compara todos os modelos no conjunto de teste e mede a taxa de falsos positivos (FPR) nos *hard negatives* sob diferentes faixas de limiares:



| Faixa de `risk_score` | Decisão | Ação no Fluxo Corporativo |

|-----------------------|---------|---------------------------|

| `< 0.35` | `ALLOW` | Libera o conteúdo para processamento normal pelo agente |

| `0.35` a `< 0.70` | `REVIEW` | Encaminha casos ambíguos para revisão/validação adicional |

| `>= 0.70` | `BLOCK` | Retém imediatamente a entrada na barreira de proteção |



Os resultados e curvas ROC são salvos em `models/registry/roc_comparison.png` e `models/registry/v1_transformer_lora/version_card.json`.



---



## 🌐 API REST, OCR, RPA e Front-End



### 1. API REST (`POST /v1/analyze`)

Implementada em `intelliway_sprint2/api/main.py` com **FastAPI**, recebe payloads JSON com `text`, `source_type` (`API_TEXT`, `EMAIL`, `DOCUMENT`, `IMAGE_TEXT`), `language` e `metadata`, retornando `trace_id`, `decision`, `risk_score` e `latency_ms`, além de registrar cada evento em `data/events.jsonl`.



### 2. Visão Computacional (`IMAGE_TEXT`)

O módulo `intelliway_sprint2/vision/ocr_pipeline.py` aplica pré-processamento com **OpenCV** (escala de cinza, equalização adaptativa CLAHE e binarização de Otsu), extrai o texto via **Tesseract OCR (`por`)** e envia o conteúdo para `POST /v1/analyze`.



### 3. Robô de Ingestão RPA (`EMAIL` e `DOCUMENT`)

O módulo `intelliway_sprint2/rpa/ingestion_bot.py` varre e-mails e documentos corporativos simulados (incluindo tentativas de injeção ocultas em comentários HTML ou texto em letra minúscula) e submete cada item à barreira antes do consumo pelo agente.



### 4. Front-End Web

A página `intelliway_sprint2/frontend/index.html` oferece uma interface direta para selecionar a origem (`source_type`), testar textos e visualizar a decisão, o score de risco, a latência e o `trace_id`.



---



## 🔧 Como Executar



### Opção 1: Google Colab (Recomendado)



1. Abra o arquivo **`Intelliway_Sprint2.ipynb`** no [Google Colab](https://colab.research.google.com/).

2. Clique em **Ambiente de execução → Executar tudo**.

3. O notebook instala as dependências (`peft`, `fastapi`, `uvicorn`, `pytesseract`, `opencv-python-headless`, `tesseract-ocr-por`), gera o dataset, treina os modelos, roda os benchmarks, sobe a API e executa os testes de OCR e RPA automaticamente.



### Opção 2: Execução Local (VS Code / Terminal)



1. Clone o repositório e instale as dependências Python + Tesseract OCR (com pacote de idioma português `por`):



```bash

git clone https://github.com/LeticiaGDornelas/Intelliway_Sprint2.git

cd Intelliway_Sprint2

pip install peft scikit-learn pandas numpy matplotlib fastapi uvicorn pillow pytesseract opencv-python-headless python-multipart joblib requests

```



2. Execute o pipeline e inicie a API:



```bash

python intelliway_sprint2/data/build_dataset.py

python intelliway_sprint2/models/baseline_tfidf.py

python intelliway_sprint2/models/train_lora.py

uvicorn intelliway_sprint2.api.main:app --host 127.0.0.1 --port 8000

```



3. Em outro terminal, rode a avaliação, o OCR e o robô RPA:



```bash

python intelliway_sprint2/models/evaluate.py

python intelliway_sprint2/vision/ocr_pipeline.py

python intelliway_sprint2/rpa/ingestion_bot.py

```



---



## 🎥 Vídeo Demonstrativo



> 📹 *(Inserir link do vídeo demonstrativo da Sprint 2 aqui)*



---



## 🗃️ Histórico de Lançamentos



### 2.0.0 — Entrega Sprint 2 (Enterprise Challenge Intelliway)



- Construção do Dataset PT-BR v1 com rastreabilidade e *hard negatives*;

- Implementação dos baselines simbólico (Regex) e estatístico (TF-IDF + Logistic Regression);

- Fine-tuning de modelo Transformer com LoRA (`peft`) e análise de textos longos por *sliding windows*;

- Avaliação comparativa com Curva ROC e análise de FPR por faixa de limiar;

- Implementação da API REST `POST /v1/analyze` com log de auditoria em `events.jsonl`;

- Integração dos pipelines de OCR (`IMAGE_TEXT`) e RPA (`EMAIL` e `DOCUMENT`);

- Criação do front-end funcional e da documentação de governança e riscos.



---



## 📋 Governança e Observações



Os detalhes sobre rastreabilidade dos dados, justificativa dos limiares (`ALLOW`, `REVIEW`, `BLOCK`) e limitações conhecidas (ataques multilíngues/ofuscados, textos longos e ruído em imagens OCR) estão documentados em [`intelliway_sprint2/docs/governance_and_risks.md`](intelliway_sprint2/docs/governance_and_risks.md).



---



## 📄 Licença



Projeto acadêmico desenvolvido pelo **GrupoMultiAgents** para o **Enterprise Challenge Intelliway — FIAP (Faculdade de Informática e Administração Paulista)**.
