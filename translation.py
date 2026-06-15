import warnings
import os

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()

# GPU toggle for translation model in this file.
USE_GPU_TRANSLATION = True


class NLLBTranslator:
    """English <-> Urdu translator using NLLB-200."""

    def __init__(
        self,
        model_name="facebook/nllb-200-distilled-600M",
        src_lang_en="eng_Latn",
        tgt_lang_ur="urd_Arab",
        use_gpu=None,
    ):
        self.model_name = model_name
        self.src_lang_en = src_lang_en
        self.tgt_lang_ur = tgt_lang_ur

        if use_gpu is None:
            use_gpu = USE_GPU_TRANSLATION

        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        if self.device == "cuda":
            self.model.to("cuda")

    def _translate(self, text, src_lang, tgt_lang, max_new_tokens=256):
        clean_text = " ".join((text or "").split())
        if not clean_text:
            return ""

        self.tokenizer.src_lang = src_lang
        encoded = self.tokenizer(
            clean_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        if self.device == "cuda":
            encoded = {k: v.to("cuda") for k, v in encoded.items()}

        forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_lang)
        generated = self.model.generate(
            **encoded,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=max_new_tokens,
        )

        translated = self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        return translated.strip()

    def english_to_urdu(self, text):
        return self._translate(text, self.src_lang_en, self.tgt_lang_ur)

    def urdu_to_english(self, text):
        return self._translate(text, self.tgt_lang_ur, self.src_lang_en)

    def maybe_translate_to_english(self, text):
        clean_text = " ".join((text or "").split())
        if not clean_text:
            return ""

        has_non_ascii = any(ord(ch) > 127 for ch in clean_text)
        if not has_non_ascii:
            return clean_text

        translated = self.urdu_to_english(clean_text)
        return translated if translated else clean_text
