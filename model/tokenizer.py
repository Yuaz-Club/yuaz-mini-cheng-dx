import os
import json
from typing import List, Optional, Union
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from tokenizers.processors import TemplateProcessing


class YUAZTokenizer:
    def __init__(self, vocab_size=8192, tokenizer_dir=None):
        self.vocab_size = vocab_size
        self.tokenizer = None
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.pad_token = "<pad>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"

        if tokenizer_dir and os.path.exists(tokenizer_dir):
            self.load(tokenizer_dir)

    def train(self, texts: List[str], save_dir: str):
        tokenizer = Tokenizer(models.BPE(unk_token=self.unk_token))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=[self.pad_token, self.bos_token, self.eos_token, self.unk_token],
            show_progress=True,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )

        tokenizer.train_from_iterator(texts, trainer=trainer)
        tokenizer.decoder = decoders.ByteLevel()

        tokenizer.post_processor = TemplateProcessing(
            single=f"{self.bos_token} $A {self.eos_token}",
            pair=None,
            special_tokens=[
                (self.bos_token, self.bos_token_id),
                (self.eos_token, self.eos_token_id),
            ],
        )

        os.makedirs(save_dir, exist_ok=True)
        tokenizer.save(os.path.join(save_dir, "tokenizer.json"))
        tokenizer.model.save(save_dir)

        config = {
            "add_bos_token": True,
            "add_eos_token": True,
            "add_prefix_space": False,
            "added_tokens_decoder": {
                "0": {"content": self.pad_token, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "1": {"content": self.bos_token, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "2": {"content": self.eos_token, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "3": {"content": self.unk_token, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
            },
            "additional_special_tokens": [],
            "bos_token": self.bos_token,
            "clean_up_tokenization_spaces": False,
            "eos_token": self.eos_token,
            "model_max_length": 4096,
            "pad_token": self.pad_token,
            "sp_model_kwargs": {},
            "spaces_between_special_tokens": False,
            "tokenizer_class": "YUAZTokenizer",
            "unk_token": self.unk_token,
            "vocab_size": self.vocab_size,
        }

        with open(os.path.join(save_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=4)

        self.tokenizer = tokenizer
        print(f"Tokenizer saved to {save_dir}")

    def load(self, tokenizer_dir: str):
        tokenizer_path = os.path.join(tokenizer_dir, "tokenizer.json")
        config_path = os.path.join(tokenizer_dir, "tokenizer_config.json")

        if os.path.exists(tokenizer_path):
            self.tokenizer = Tokenizer.from_file(tokenizer_path)

        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
                self.vocab_size = config.get("vocab_size", self.vocab_size)
                self.pad_token = config.get("pad_token", self.pad_token)
                self.bos_token = config.get("bos_token", self.bos_token)
                self.eos_token = config.get("eos_token", self.eos_token)
                self.unk_token = config.get("unk_token", self.unk_token)

        if self.tokenizer is not None:
            self.pad_token_id = self.tokenizer.token_to_id(self.pad_token) or 0
            self.bos_token_id = self.tokenizer.token_to_id(self.bos_token) or 1
            self.eos_token_id = self.tokenizer.token_to_id(self.eos_token) or 2
            self.unk_token_id = self.tokenizer.token_to_id(self.unk_token) or 3

    def encode(self, text: str, add_special_tokens: bool = True, max_length: Optional[int] = None, truncation: bool = False) -> dict:
        if self.tokenizer is None:
            raise ValueError("Tokenizer not initialized. Please train or load a tokenizer first.")

        encoding = self.tokenizer.encode(text)
        input_ids = encoding.ids

        if add_special_tokens:
            if input_ids[0] != self.bos_token_id:
                input_ids = [self.bos_token_id] + input_ids
            if input_ids[-1] != self.eos_token_id:
                input_ids = input_ids + [self.eos_token_id]

        if max_length is not None and truncation:
            if len(input_ids) > max_length:
                input_ids = input_ids[:max_length]

        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        if self.tokenizer is None:
            raise ValueError("Tokenizer not initialized. Please train or load a tokenizer first.")

        if skip_special_tokens:
            token_ids = [tid for tid in token_ids if tid not in [self.pad_token_id, self.bos_token_id, self.eos_token_id]]

        return self.tokenizer.decode(token_ids)

    def __call__(self, text: Union[str, List[str]], **kwargs) -> dict:
        if isinstance(text, str):
            return self.encode(text, **kwargs)
        else:
            return [self.encode(t, **kwargs) for t in text]

    def __len__(self):
        return self.vocab_size

    def convert_ids_to_tokens(self, token_ids: Union[int, List[int]]) -> Union[str, List[str]]:
        if self.tokenizer is None:
            raise ValueError("Tokenizer not initialized. Please train or load a tokenizer first.")

        if isinstance(token_ids, int):
            return self.tokenizer.id_to_token(token_ids)
        else:
            return [self.tokenizer.id_to_token(tid) for tid in token_ids]

    def convert_tokens_to_ids(self, tokens: Union[str, List[str]]) -> Union[int, List[int]]:
        if self.tokenizer is None:
            raise ValueError("Tokenizer not initialized. Please train or load a tokenizer first.")

        if isinstance(tokens, str):
            return self.tokenizer.token_to_id(tokens)
        else:
            return [self.tokenizer.token_to_id(token) for token in tokens]
