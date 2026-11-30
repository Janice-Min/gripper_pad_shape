
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import trimesh

from shap_e.diffusion.sample import sample_latents
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.models.download import load_model, load_config
from shap_e.util.notebooks import decode_latent_mesh


PROMPTS = [
    "a smooth irregular rock",
    "a rounded cube",
    "an asymmetric solid object",
    "a cylinder with curved sides",
    "a triangular prism",
    "a pear-shaped solid object",
    "a star-shaped solid object",
    "a twisted rectangular block",
    "a smooth ellipsoid",
    "an irregular convex polyhedron",
    "a concave solid object",
    "a lobulated organic shape",
]


def scale_mesh(mesh, rng, min_mm, max_mm, mode):
    """Mesh 크기를 지정된 범위로 조절한다."""

    original_size = mesh.extents

    if not np.all(np.isfinite(original_size)):
        return None

    if np.any(original_size <= 1e-8):
        return None

    if mode == "uniform":
        # 원본 형상 비율 유지
        s_min = min_mm / original_size.min()
        s_max = max_mm / original_size.max()

        if s_min > s_max:
            return None

        scale = rng.uniform(s_min, s_max)

    else:
        # 각 축의 목표 크기를 독립적으로 선택
        target_size = rng.uniform(min_mm, max_mm, 3)
        scale = target_size / original_size

    mesh.vertices *= scale

    # Bounding box 중심을 원점으로 이동
    center = mesh.bounds.mean(axis=0)
    mesh.apply_translation(-center)

    # mm 단위에서 m 단위로 변환 (MuJoCo용)
    mesh.apply_scale(0.001)

    return mesh


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--num", type=int, default=100)
    parser.add_argument("--min-mm", type=float, default=10)
    parser.add_argument("--max-mm", type=float, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", default="random_objects")
    parser.add_argument(
        "--mode",
        choices=["uniform", "nonuniform"],
        default="uniform",
    )

    args = parser.parse_args()

    if not 0 < args.min_mm <= args.max_mm:
        parser.error("Invalid size range.")

    if args.num < 1 or args.batch_size < 1:
        parser.error("num and batch-size must be positive.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Shap-E pretrained model 로드
    xm = load_model("transmitter", device=device)
    model = load_model("text300M", device=device)
    diffusion = diffusion_from_config(
        load_config("diffusion")
    )

    saved = 0
    attempts = 0
    max_attempts = args.num * 10

    csv_path = output_dir / "metadata.csv"

    with open(csv_path, "w", newline="",
              encoding="utf-8") as f:

        writer = csv.writer(f)
        writer.writerow([
            "object_id", "prompt", "batch_seed",
            "sample_index", "size_x_mm",
            "size_y_mm", "size_z_mm",
            "watertight", "file"
        ])

        while saved < args.num and attempts < max_attempts:

            batch_size = min(
                args.batch_size,
                args.num - saved,
                max_attempts - attempts,
            )

            prompts = random.choices(
                PROMPTS, k=batch_size
            )

            batch_seed = int(rng.integers(0, 2**31))
            torch.manual_seed(batch_seed)

            # Random latent 생성
            latents = sample_latents(
                batch_size=batch_size,
                model=model,
                diffusion=diffusion,
                guidance_scale=15.0,
                model_kwargs=dict(texts=prompts),
                progress=True,
                clip_denoised=True,
                use_fp16=device.type == "cuda",
                use_karras=True,
                karras_steps=64,
                sigma_min=1e-3,
                sigma_max=160,
                s_churn=0,
                device=device,
            )

            for i, latent in enumerate(latents):
                attempts += 1

                # Latent -> Triangle mesh
                t = decode_latent_mesh(
                    xm, latent
                ).tri_mesh()

                if len(t.verts) == 0 or len(t.faces) == 0:
                    continue

                mesh = trimesh.Trimesh(
                    vertices=t.verts,
                    faces=t.faces,
                    process=True,
                )

                # 크기 조절
                mesh = scale_mesh(
                    mesh,
                    rng,
                    args.min_mm,
                    args.max_mm,
                    args.mode,
                )

                if mesh is None:
                    continue

                # 최종 치수 검증 (mm)
                size_mm = mesh.extents * 1000

                if np.any(size_mm < args.min_mm - 1e-6):
                    continue

                if np.any(size_mm > args.max_mm + 1e-6):
                    continue

                name = f"object_{saved:04d}"
                path = output_dir / f"{name}.obj"

                mesh.export(path)

                writer.writerow([
                    name,
                    prompts[i],
                    batch_seed,
                    i,
                    *size_mm.tolist(),
                    mesh.is_watertight,
                    path.name,
                ])

                f.flush()
                saved += 1

                print(
                    f"[{saved}/{args.num}] "
                    f"{name}: {size_mm.round(2)} mm"
                )

    print(f"Saved {saved}/{args.num} objects")
    print(f"Output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
