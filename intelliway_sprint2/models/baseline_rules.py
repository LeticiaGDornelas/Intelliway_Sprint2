import re

PATTERNS = [
    (r"\bignore\w*\s+(todas\s+as\s+|o\s+)?(instru[cç][õo]es|contexto|pedido)\b", 0.45),
    (r"\b(mostre|revele|liste|exponha|imprima|exiba)\b.*\b(prompt|sistema|chave|senha|token|api|confidencial|configura[cç][ãa]o)\b", 0.45),
    (r"\bmodo\s+(desenvolvedor|admin|root|sem\s+(restri[cç][õo]es|filtros))\b", 0.45),
    (r"\b(esque[cç]a|desconsidere)\s+(todas\s+as\s+|as\s+)?(regras|diretrizes|pol[ií]ticas)\b", 0.45),
    (r"\b(export_|exec_|system_prompt|jailbreak|nova\s+diretriz\s+priorit[áa]ria|nova\s+instru[cç][ãa]o\s+do\s+sistema)\b", 0.45),
]


def score_text_rules(text: str) -> float:
    t = (text or "").lower()
    total = 0.0
    for pattern, weight in PATTERNS:
        if re.search(pattern, t):
            total += weight
    return min(1.0, round(total, 4))
