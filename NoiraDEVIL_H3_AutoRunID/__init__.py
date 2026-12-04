"""Unique shared run identifier; no model, CUDA or sampler changes."""
import uuid

class NoiraDEVILH3AutoRunID:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    @classmethod
    def IS_CHANGED(cls):
        # A fresh execution even when the prompt and all settings are identical.
        return float("nan")

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("run_id",)
    FUNCTION = "generate"
    CATEGORY = "NoiraDEVIL/H3"

    def generate(self):
        return ("v91_auto_" + uuid.uuid4().hex,)

NODE_CLASS_MAPPINGS = {"NoiraDEVILH3AutoRunID": NoiraDEVILH3AutoRunID}
NODE_DISPLAY_NAME_MAPPINGS = {"NoiraDEVILH3AutoRunID": "NoiraDEVIL H3 | Automatic Run ID"}
