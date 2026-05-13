text = open('falcon_perception_segmentor.py').read()

old = """    def _get_or_create_engine(self):
        \"\"\"Create the engine once on first use, then reuse for all images.\"\"\"
        if self._engine is not None:
            return self._engine
        from falcon_perception.paged_inference import (
            PagedInferenceEngine,
            engine_config_for_gpu,
        )
        cfg = engine_config_for_gpu(
            max_image_size=self.max_image_size,
            device=self.device,
        )
        cfg.setdefault("max_seq_length", 8192)
        cfg.setdefault("enable_hr_cache", False)
        cfg.setdefault("capture_cudagraph", False)
        self._engine = PagedInferenceEngine(
            self.model, self.tokenizer, self.image_processor, **cfg,
        )
        print(f\"  Engine created: max_batch={cfg.get('max_batch_size')}, \"
              f\"n_pages={cfg.get('n_pages')}\")
        return self._engine"""

new = """    def _get_or_create_engine(self):
        if self._engine is not None:
            return self._engine
        from falcon_perception.paged_inference import PagedInferenceEngine
        self._engine = PagedInferenceEngine(
            self.model, self.tokenizer, self.image_processor,
            max_batch_size=4, max_seq_length=4096,
            n_pages=64, page_size=128, prefill_length_limit=4096,
            enable_hr_cache=False, capture_cudagraph=False,
            kernel_options=self.kernel_options or None,
        )
        return self._engine"""

assert old in text, "Old text not found!"
text = text.replace(old, new)
open('falcon_perception_segmentor.py', 'w').write(text)
print('Fixed!')
