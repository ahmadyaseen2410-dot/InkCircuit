"""Lazy, local-only Qwen adapter behind a model-independent inference port."""
import os
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[3]


class ModelUnavailable(RuntimeError):
    pass


class VisionLanguageModel:
    """Protocol-like base class used by the orchestrator and test doubles."""
    model_name = "model-independent"
    def infer(self, prompt, image_paths=(), max_new_tokens=384): raise NotImplementedError


class Qwen3VL4BAdapter(VisionLanguageModel):
    MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"

    def __init__(self, model_dir=None, cache_dir=None, cpu_min_available_gib=12.0, max_new_tokens=384):
        self.model_dir = Path(model_dir or PROJECT_DIR / "models" / "Qwen3-VL-4B-Instruct").resolve()
        self.cache_dir = Path(cache_dir or PROJECT_DIR / ".cache" / "huggingface").resolve()
        for local_path in (self.model_dir, self.cache_dir):
            try: local_path.relative_to(PROJECT_DIR)
            except ValueError as exc: raise ValueError("Model weights and caches must stay inside InkCircuit_Diagnosis.") from exc
        self.cpu_min_available_gib = cpu_min_available_gib
        self.max_new_tokens = min(max(32, int(max_new_tokens)), 512)
        self._model = None; self._processor = None; self._torch = None
        self.load_seconds = 0.0
        self.model_name = self.MODEL_ID

    def load(self):
        if self._model is not None: return 0.0
        start = time.perf_counter()
        if not self.model_dir.is_dir():
            self.load_seconds += time.perf_counter() - start
            raise ModelUnavailable(f"Local weights are absent at {self.model_dir}; downloads are disabled.")
        os.environ["HF_HOME"] = str(self.cache_dir)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(self.cache_dir / "hub")
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            self.load_seconds += time.perf_counter() - start
            raise ModelUnavailable("Local inference dependencies are missing: install compatible torch and transformers into this project only.") from exc
        if not torch.cuda.is_available() and _available_ram_gib() < self.cpu_min_available_gib:
            self.load_seconds += time.perf_counter() - start
            raise ModelUnavailable(f"CPU inference deferred: available RAM is below the {self.cpu_min_available_gib:g} GiB safety threshold.")
        try:
            self._processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True, cache_dir=str(self.cache_dir))
            self._model = Qwen3VLForConditionalGeneration.from_pretrained(
                str(self.model_dir), local_files_only=True, cache_dir=str(self.cache_dir),
                dtype="auto", device_map="auto", low_cpu_mem_usage=True, attn_implementation="sdpa")
            self._torch = torch
        except Exception as exc:
            self._model = None; self._processor = None
            self.load_seconds += time.perf_counter() - start
            raise ModelUnavailable(f"Qwen local model load failed: {type(exc).__name__}: {exc}") from exc
        elapsed = time.perf_counter() - start; self.load_seconds += elapsed
        return elapsed

    def infer(self, prompt, image_paths=(), max_new_tokens=None):
        loading = self.load()
        limit = min(self.max_new_tokens, max(1, int(max_new_tokens or self.max_new_tokens)))
        content = [{"type": "image", "image": str(path)} for path in image_paths]
        content.append({"type": "text", "text": str(prompt)})
        messages = [{"role": "user", "content": content}]
        start = time.perf_counter()
        try:
            inputs = self._processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                         return_dict=True, return_tensors="pt")
            inputs = inputs.to(self._model.device)
            output = self._model.generate(**inputs, max_new_tokens=limit, do_sample=False)
            generated = [out[len(inp):] for inp, out in zip(inputs.input_ids, output)]
            text = self._processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        except Exception as exc:
            raise ModelUnavailable(f"Qwen inference failed: {type(exc).__name__}: {exc}") from exc
        return {"text": text, "model": self.MODEL_ID, "actual_inference": True,
                "model_loading_seconds": loading, "inference_seconds": time.perf_counter() - start}


def _available_ram_gib():
    if os.name != "nt": return 0.0
    import ctypes
    import ctypes.wintypes as wt
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wt.DWORD), ("load", wt.DWORD), ("total_phys", ctypes.c_ulonglong),
                    ("avail_phys", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong),
                    ("avail_page", ctypes.c_ulonglong), ("total_virtual", ctypes.c_ulonglong),
                    ("avail_virtual", ctypes.c_ulonglong), ("avail_extended", ctypes.c_ulonglong)]
    status = MemoryStatus(); status.length = ctypes.sizeof(status)
    return status.avail_phys / (1024 ** 3) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else 0.0
