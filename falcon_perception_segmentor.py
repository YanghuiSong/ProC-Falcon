"""
Falcon-Perception segmentor for remote sensing open-vocabulary semantic segmentation.

Wraps the Falcon-Perception VLM as an mmseg BaseSegmentor, following the same
evaluation pipeline used by SAM3 (sam3_segmentor.py / sam3_segmentor_cached.py).

Batch optimization: all classes are batched into a single engine.generate() call,
instead of running N sequential queries. This significantly reduces overhead.

Usage:
    from mmseg.registry import MODELS
    from falcon_perception_segmentor import FalconPerceptionSegmentor  # registers itself
"""

import os
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask
from mmseg.models.segmentors import BaseSegmentor
from mmseg.registry import MODELS
from mmengine.structures import PixelData


@MODELS.register_module()
class FalconPerceptionSegmentor(BaseSegmentor):
    """Falcon-Perception based open-vocabulary semantic segmentation segmentor.

    Args:
        classname_path: Path to text file with class names (one per line).
        model_path: HuggingFace model ID or local directory path.
        device: Device string (e.g. 'cuda:0').
        prob_thd: Probability threshold for mask binarization.
        bg_idx: Index of background class.
        confidence_threshold: Confidence threshold for Falcon-Perception masks.
        use_single_query: If True, send all classes in ONE query (faster but may
            confuse the model with many classes). If False, query per-class.
        max_image_size: Maximum image dimension for Falcon-Perception preprocessing.
        min_image_size: Minimum image dimension.
        dtype: Model dtype ('float32', 'bfloat16').
        compile_model: Whether to torch.compile the model.
        flex_attn_safe: Use safe flex attention settings for GPUs like RTX 3090/4090.
    """

    def __init__(
        self,
        classname_path: str,
        model_path: str = "tiiuae/Falcon-Perception",
        device: str = "cuda:0",
        prob_thd: float = 0.0,
        bg_idx: int = 0,
        confidence_threshold: float = 0.3,
        use_single_query: bool = False,
        max_image_size: int = 1024,
        min_image_size: int = 256,
        max_seq_length: int = 4096,
        max_new_tokens: int = 512,
        dtype: str = "float32",
        compile_model: bool = False,
        flex_attn_safe: bool = False,
        show_engine_progress: bool = False,
        print_engine_stats: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.device = torch.device(device) if isinstance(device, str) else device
        self.prob_thd = prob_thd
        self.bg_idx = bg_idx
        self.confidence_threshold = confidence_threshold
        self.use_single_query = use_single_query
        self.max_image_size = max_image_size
        self.min_image_size = min_image_size
        self.max_seq_length = max_seq_length
        self.max_new_tokens = max_new_tokens
        self.show_engine_progress = show_engine_progress
        self.print_engine_stats = print_engine_stats
        self._engine = None

        # --- Load class names ---
        self.query_words, self.query_idx = self._load_class_names(classname_path)
        self.num_cls = max(self.query_idx) + 1
        self.num_queries = len(self.query_words)

        print(f"FalconPerceptionSegmentor: {self.num_cls} classes, "
              f"{self.num_queries} query words")

        # --- Load Falcon-Perception model ---
        self._load_model(
            model_path=model_path,
            dtype=dtype,
            compile_model=compile_model,
            flex_attn_safe=flex_attn_safe,
        )

        # Create the paged inference engine once and reuse it for every image.
        self._get_or_create_engine()

    def _load_class_names(self, classname_path: str):
        """Load class names from a text file (one per line)."""
        if not os.path.exists(classname_path):
            raise FileNotFoundError(f"Class name file not found: {classname_path}")

        with open(classname_path, "r", encoding="utf-8") as f:
            class_names = [line.strip() for line in f if line.strip()]

        # Map: bg_idx is the background class index
        query_words = []
        query_idx = []
        for i, name in enumerate(class_names):
            query_words.append(name)
            query_idx.append(i)

        print(f"Loaded {len(class_names)} classes from {classname_path}:")
        for i, name in enumerate(class_names):
            print(f"  [{i}] {name}")

        return query_words, query_idx

    def _load_model(
        self,
        model_path: str,
        dtype: str = "float32",
        compile_model: bool = False,
        flex_attn_safe: bool = False,
    ):
        """Load Falcon-Perception model and inference engine."""
        from falcon_perception import (
            load_and_prepare_model,
            setup_torch_config,
        )
        from falcon_perception.data import ImageProcessor

        setup_torch_config()

        print(f"Loading Falcon-Perception model from: {model_path}")
        if os.path.isdir(model_path):
            self.model, self.tokenizer, self.model_args = load_and_prepare_model(
                hf_local_dir=model_path,
                device=str(self.device),
                dtype=dtype,
                compile=compile_model,
            )
        else:
            self.model, self.tokenizer, self.model_args = load_and_prepare_model(
                hf_model_id=model_path,
                device=str(self.device),
                dtype=dtype,
                compile=compile_model,
            )

        self.image_processor = ImageProcessor(patch_size=16, merge_size=1)
        self.stop_token_ids = [
            self.tokenizer.eos_token_id,
            self.tokenizer.end_of_query_token_id,
        ]

        # Kernel options for GPUs with limited shared memory
        self.kernel_options = (
            {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1}
            if flex_attn_safe
            else {}
        )

        print(f"  Model variant: perception_heads={self.model_args.perception_heads}, "
              f"do_segmentation={self.model_args.do_segmentation}")
        print(f"  Device: {self.device}")

        if not self.model_args.do_segmentation:
            print("WARNING: Model does not support segmentation! "
                  "Use 'tiiuae/Falcon-Perception' (full model) not 'Falcon-Perception-300M'.")

        print("Falcon-Perception model loaded successfully.")

    def _get_or_create_engine(self):
        """Create the PagedInferenceEngine once, then reuse it across images."""
        if self._engine is not None:
            return self._engine

        from falcon_perception.paged_inference import (
            PagedInferenceEngine,
            engine_config_for_gpu,
        )

        cfg = engine_config_for_gpu(
            max_image_size=self.max_image_size,
            device=self.device,
            dtype=self.model.dtype,
        )
        if self.use_single_query:
            # batch slot 0 is reserved by PagedKVCache.
            cfg["max_batch_size"] = max(2, self.num_queries + 1)
        else:
            # Per-class mode only runs one Sequence at a time. Keeping B tiny
            # avoids the huge B x L FlexAttention block mask allocation.
            cfg["max_batch_size"] = 2
        cfg["max_seq_length"] = min(
            self.max_seq_length,
            getattr(self.model_args, "max_seq_len", self.max_seq_length),
        )
        cfg["prefill_length_limit"] = min(
            cfg.get("prefill_length_limit", cfg["max_seq_length"]),
            cfg["max_seq_length"],
        )
        if not self.use_single_query:
            cfg["n_pages"] = min(cfg.get("n_pages", 64), 64)
        cfg.setdefault("enable_hr_cache", False)
        cfg.setdefault("capture_cudagraph", False)
        cfg["enable_hr_cache"] = False
        cfg["capture_cudagraph"] = False

        self._engine = PagedInferenceEngine(
            self.model,
            self.tokenizer,
            self.image_processor,
            kernel_options=self.kernel_options if self.kernel_options else None,
            **cfg,
        )
        print(f"  PagedInferenceEngine created once: "
              f"max_batch_size={cfg['max_batch_size']}, "
              f"n_pages={cfg['n_pages']}, "
              f"prefill_length_limit={cfg['prefill_length_limit']}")
        return self._engine

    def _run_segmentation_batched(
        self,
        pil_image: Image.Image,
    ) -> torch.Tensor:
        """Run Falcon-Perception for ALL classes in a single batched call.

        Creates one Sequence per class with the same image but different prompts.
        The PagedInferenceEngine handles continuous batching internally.

        Returns (num_cls, H, W) tensor of semantic logits.
        """
        from falcon_perception import build_prompt_for_task
        from falcon_perception.paged_inference import (
            SamplingParams,
            Sequence,
        )

        h, w = pil_image.size
        seg_logits = torch.zeros((self.num_cls, h, w), device=self.device)

        # Build prompts for all classes
        sequences = []
        for cls_name in self.query_words:
            prompt = build_prompt_for_task(cls_name, "segmentation")
            seq = Sequence(
                text=prompt,
                image=pil_image,
                min_image_size=self.min_image_size,
                max_image_size=self.max_image_size,
                task="segmentation",
            )
            sequences.append(seq)

        sampling_params = SamplingParams(
            max_new_tokens=self.max_new_tokens,
            stop_token_ids=self.stop_token_ids,
            segmentation_threshold=self.confidence_threshold,
        )

        engine = self._get_or_create_engine()

        # Run class queries. Per-class mode is slower but avoids the paged
        # scheduler getting stuck when several mask-heavy prompts exhaust pages.
        with torch.no_grad():
            if self.use_single_query:
                engine.generate(
                    sequences,
                    sampling_params=sampling_params,
                    use_tqdm=self.show_engine_progress,
                    print_stats=self.print_engine_stats,
                )
            else:
                for seq in sequences:
                    engine.generate(
                        [seq],
                        sampling_params=sampling_params,
                        use_tqdm=self.show_engine_progress,
                        print_stats=self.print_engine_stats,
                    )

        # Collect results per class
        for idx in range(min(len(sequences), self.num_queries)):
            seq = sequences[idx]
            aux = seq.output_aux
            masks_rle = aux.masks_rle if hasattr(aux, "masks_rle") else []

            for rle in masks_rle:
                if isinstance(rle["counts"], str):
                    mask = coco_mask.decode(rle)
                elif isinstance(rle["counts"], list):
                    mask = coco_mask.decode(rle)
                else:
                    continue
                mask_tensor = torch.from_numpy(mask.astype(np.float32)).to(self.device)
                if mask_tensor.shape != (h, w):
                    mask_tensor = F.interpolate(
                        mask_tensor.unsqueeze(0).unsqueeze(0),
                        size=(h, w),
                        mode="nearest",
                    ).squeeze()
                seg_logits[idx] = torch.max(seg_logits[idx], mask_tensor)

        return seg_logits

    def _inference_single_image(self, pil_image: Image.Image) -> torch.Tensor:
        """Run inference on a single image, returning (num_cls, H, W) logits."""
        return self._run_segmentation_batched(pil_image)

    def predict(self, inputs, data_samples):
        """MMSeg predict interface.

        Args:
            inputs: Input image tensor (B, C, H, W).
            data_samples: List of SegDataSample objects.

        Returns:
            data_samples with seg_logits and pred_sem_seg set.
        """
        if data_samples is not None:
            batch_img_metas = [
                data_sample.metainfo for data_sample in data_samples
            ]
        else:
            batch_img_metas = [
                dict(
                    ori_shape=inputs.shape[2:],
                    img_shape=inputs.shape[2:],
                    pad_shape=inputs.shape[2:],
                    padding_size=[0, 0, 0, 0],
                )
            ] * inputs.shape[0]

        for i, meta in enumerate(batch_img_metas):
            image_path = meta.get("img_path")
            if image_path is None:
                raise ValueError("img_path is required in data_sample metainfo")

            # Load original image
            pil_image = Image.open(image_path).convert("RGB")
            ori_shape = meta["ori_shape"]  # (H, W)

            print(f"\nProcessing image [{i}]: {image_path} "
                  f"({pil_image.size[0]}x{pil_image.size[1]})")

            # Run Falcon-Perception segmentation
            start_time = time.perf_counter()
            seg_logits = self._inference_single_image(pil_image)
            elapsed = time.perf_counter() - start_time
            print(f"Finished image [{i}] in {elapsed:.1f}s")

            # Resize to original shape if needed
            if seg_logits.shape[-2:] != ori_shape:
                seg_logits = F.interpolate(
                    seg_logits.unsqueeze(0),
                    size=ori_shape,
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)

            # Map query-level logits to class-level logits if needed
            if self.num_cls != self.num_queries:
                cls_index = F.one_hot(
                    torch.tensor(self.query_idx, device=self.device).long(),
                    num_classes=self.num_cls,
                ).float()
                # (num_queries, num_cls) -> (num_cls, num_queries, 1, 1)
                cls_index = cls_index.T.view(
                    self.num_cls, self.num_queries, 1, 1
                )
                seg_logits = seg_logits.unsqueeze(0)  # (1, num_queries, H, W)
                seg_logits = (seg_logits * cls_index).max(1)[0]  # (num_cls, H, W)

            # Argmax for final prediction
            seg_pred = torch.argmax(seg_logits, dim=0)

            # Apply probability threshold
            max_vals, _ = seg_logits.max(dim=0)
            seg_pred[max_vals < self.prob_thd] = self.bg_idx

            data_samples[i].set_data({
                "seg_logits": PixelData(**{"data": seg_logits}),
                "pred_sem_seg": PixelData(**{"data": seg_pred.unsqueeze(0)}),
            })

        return data_samples

    # --- Required abstract method stubs ---
    def _forward(self, data_samples):
        pass

    def inference(self, img, batch_img_metas):
        pass

    def encode_decode(self, inputs, batch_img_metas):
        pass

    def extract_feat(self, inputs):
        pass

    def loss(self, inputs, data_samples):
        pass
