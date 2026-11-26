# -*- coding: utf-8 -*-
"""
Camada de OCR (imagem -> texto cru).

Estrategia: tenta usar o SURYA (a biblioteca do trabalho). Se o backend do
Surya nao estiver disponivel no ambiente, cai automaticamente no TESSERACT,
para a demonstracao nunca travar. A funcao publica e sempre `ocr_texto`.
"""

from PIL import Image


def _ocr_surya(caminho_imagem):
    """OCR usando Surya. Levanta excecao se nao estiver disponivel/configurado."""
    from surya.inference import SuryaInferenceManager
    from surya.recognition import RecognitionPredictor

    manager = SuryaInferenceManager()          # sobe/conecta no backend (vllm/llama.cpp)
    rec = RecognitionPredictor(manager)
    imagem = Image.open(caminho_imagem)
    resultado = rec([imagem])

    # junta o texto dos blocos reconhecidos, na ordem de leitura
    page = resultado[0]
    partes = []
    for bloco in getattr(page, "blocks", []):
        html = getattr(bloco, "html", "") or ""
        # limpeza minima de tags pra virar texto puro
        import re
        texto = re.sub(r"<[^>]+>", " ", html)
        texto = texto.replace("&nbsp;", " ").strip()
        if texto:
            partes.append(texto)
    return "\n".join(partes)


def _ocr_tesseract(caminho_imagem, lang="por"):
    """OCR usando Tesseract (leve, roda em qualquer maquina)."""
    import os
    import pytesseract
    # Windows: usa o caminho padrao do instalador, sem depender do PATH
    exe = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.isfile(exe):
        pytesseract.pytesseract.tesseract_cmd = exe
    return pytesseract.image_to_string(Image.open(caminho_imagem), lang=lang)


def ocr_texto(caminho_imagem, preferir="auto"):
    """
    Extrai texto cru de uma imagem.

    preferir:
      - "surya"     -> forca Surya (erro se nao disponivel)
      - "tesseract" -> forca Tesseract
      - "auto"      -> tenta Surya, cai no Tesseract se falhar

    Retorna (texto, motor_usado).
    """
    if preferir == "tesseract":
        return _ocr_tesseract(caminho_imagem), "tesseract"

    if preferir == "surya":
        return _ocr_surya(caminho_imagem), "surya"

    # auto
    try:
        return _ocr_surya(caminho_imagem), "surya"
    except Exception as e:
        # backend do Surya ausente/sem configuracao -> fallback honesto
        texto = _ocr_tesseract(caminho_imagem)
        return texto, f"tesseract (fallback; Surya indisponivel: {type(e).__name__})"
