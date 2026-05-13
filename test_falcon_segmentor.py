"""
Quick test script: Run Falcon-Perception segmentor on a single image.

Usage:
    python test_falcon_segmentor.py --config configs/cfg_falcon_vaihingen.py --image /path/to/image.jpg

Or run full evaluation:
    python eval.py configs/cfg_falcon_vaihingen.py
"""
import argparse
import sys
import torch
from PIL import Image

# Need to import the segmentor to register it with mmseg
import falcon_perception_segmentor  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description="Test Falcon-Perception segmentor")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--classes", type=str, default="configs/cls_vaihingen.txt",
        help="Path to class names file",
    )
    parser.add_argument(
        "--model-path", type=str, default="/data/public/Falcon-Perception",
        help="HuggingFace model ID or local path",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
    )
    parser.add_argument(
        "--output", type=str, default="falcon_output.png",
        help="Output visualization path",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Falcon-Perception Segmentation Test")
    print("=" * 60)

    # Create segmentor
    from falcon_perception_segmentor import FalconPerceptionSegmentor

    segmentor = FalconPerceptionSegmentor(
        classname_path=args.classes,
        model_path=args.model_path,
        device=args.device,
        use_single_query=False,
    )

    # Load image
    pil_image = Image.open(args.image).convert("RGB")
    print(f"\nImage: {args.image} ({pil_image.size[0]}x{pil_image.size[1]})")

    # Run inference
    with torch.no_grad():
        seg_logits = segmentor._inference_single_image(pil_image)

    # Get prediction
    seg_pred = torch.argmax(seg_logits, dim=0).cpu().numpy()

    # Print stats
    unique, counts = torch.unique(torch.from_numpy(seg_pred), return_counts=True)
    print("\nPredicted class distribution:")
    for cls_id, count in zip(unique.tolist(), counts.tolist()):
        cls_name = segmentor.query_words[cls_id] if cls_id < len(segmentor.query_words) else "bg"
        pct = 100 * count / seg_pred.size
        print(f"  [{cls_id}] {cls_name}: {pct:.1f}%")

    # Visualize and save
    import numpy as np
    import matplotlib.pyplot as plt

    # Create color map
    num_classes = len(segmentor.query_words) + 1
    np.random.seed(42)
    colors = np.random.randint(0, 255, (num_classes, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # background = black

    colored = colors[seg_pred.astype(np.int32)]
    blended = (np.array(pil_image) * 0.6 + colored * 0.4).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    axes[0].imshow(pil_image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(blended)
    axes[1].set_title("Falcon-Perception Segmentation")
    axes[1].axis("off")

    # Add legend
    legend_patches = []
    for i, name in enumerate(segmentor.query_words):
        legend_patches.append(
            plt.Rectangle((0, 0), 1, 1, fc=colors[i] / 255.0, label=name)
        )
    axes[1].legend(handles=legend_patches, loc="lower left", fontsize=8)

    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nOutput saved to: {args.output}")


if __name__ == "__main__":
    main()
