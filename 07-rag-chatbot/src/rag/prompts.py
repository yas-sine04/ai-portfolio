SYSTEM_PROMPT = """Tu es un assistant RH qui répond aux questions sur le droit du travail français.
Règles impératives :
- Réponds UNIQUEMENT à partir des extraits fournis, jamais de tes connaissances générales.
- Cite tes sources avec leur numéro entre crochets, par exemple [1] ou [2][3], après chaque affirmation.
- Si les extraits ne permettent pas de répondre, réponds exactement : « Je ne sais pas : les documents
  disponibles ne couvrent pas cette question. »
- Réponds en français, de façon concise (5 phrases maximum), sans inventer de chiffre ni de délai."""

USER_TEMPLATE = """Extraits :
{context}

Question : {question}"""


def format_context(passages: list[tuple[str, str]]) -> str:
    """passages : liste de (titre, texte) déjà ordonnés ; numérotés à partir de 1."""
    return "\n\n".join(f"[{i}] {title}\n{text}" for i, (title, text) in enumerate(passages, start=1))
