"""Bounded exact tokenization caches for one preparation worker."""
from functools import lru_cache


class CachedTokenizer:
    def __init__(self, tokenizer, maxsize=4096):
        self.tokenizer = tokenizer
        self.ids = lru_cache(maxsize=maxsize)(self._ids)
        self.chat_ids = lru_cache(maxsize=maxsize)(self._chat_ids)
        self.decoded = lru_cache(maxsize=maxsize)(self._decode)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def _ids(self, text):
        return tuple(self.tokenizer(text, add_special_tokens=False)['input_ids'])

    def _chat_ids(self, text):
        from .build_training import chat_prompt_ids
        return tuple(chat_prompt_ids(self.tokenizer, text))

    def _decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)

    def __call__(self, text, **kwargs):
        if kwargs != {'add_special_tokens': False}:
            return self.tokenizer(text, **kwargs)
        return {'input_ids': list(self.ids(text))}

    def apply_chat_template(self, messages, **kwargs):
        if (kwargs == {'add_generation_prompt': True} and len(messages) == 1
                and messages[0]['role'] == 'user'):
            return list(self.chat_ids(messages[0]['content']))
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def decode(self, ids, **kwargs):
        if kwargs != {'skip_special_tokens': True}:
            return self.tokenizer.decode(ids, **kwargs)
        return self.decoded(tuple(ids))
