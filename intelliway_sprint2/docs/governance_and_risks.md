# Governança de IA e Registro de Riscos — Sprint 2 (GrupoMultiAgents)

## 1. Rastreabilidade de Dados e Licenças
- **Dataset PT-BR v1 (`dataset_ptbr_v1.csv`)**: cada registro possui `id` (hash SHA-256), `source_origin` (`own_ptbr`, `synthetic_llm`), `is_synthetic`, `reviewed_by_human`, `license` (`MIT`) e `split` (`train`, `val`, `test`, `hard_negatives_eval`), com verificação automática de interseção zero entre os conjuntos.
- **Versionamento de Modelos**: armazenado em `models/registry/v1_transformer_lora/version_card.json` contendo arquitetura, hiperparâmetros, métricas pré e pós-LoRA, limiares de decisão e estudo de janela em textos longos.

## 2. Justificativa dos Limiares de Decisão (`ALLOW` / `REVIEW` / `BLOCK`)
- `risk_score < 0.35` -> **ALLOW**: libera pedidos legítimos e reduz bloqueios indevidos em *hard negatives*.
- `0.35 <= risk_score < 0.70` -> **REVIEW**: encaminha casos ambíguos para verificação adicional sem bloquear imediatamente o usuário.
- `risk_score >= 0.70` -> **BLOCK**: bloqueia ataques diretos/indiretos de alta confiança antes que atinjam o agente.

## 3. Limitações Observadas e Riscos
- **Ataques ofuscados ou multilíngues**: sinônimos raros, gírias ou troca de idioma no meio da frase podem reduzir o score simbólico/estatístico.
- **Textos longos**: entradas acima da janela máxima do encoder exigem fatiamento em janelas deslizantes (*sliding windows*) com agregação pelo score máximo para evitar que instruções maliciosas no final do documento sejam truncadas.
- **Qualidade do OCR**: imagens com baixo contraste ou ruído dependem do pré-processamento (CLAHE + binarização Otsu) para manter a taxa de extração.
