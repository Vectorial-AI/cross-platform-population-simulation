"""Trainable prompt variants that leave the base language model frozen."""

from .model import AdvancedPromptConfig, AdvancedPromptModel, PromptAdapter

__all__ = ["AdvancedPromptConfig", "AdvancedPromptModel", "PromptAdapter"]
