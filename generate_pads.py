"""Generate exactly N valid, distinct Shap-E pads, resuming saved attempts.

재개: 같은 설정/출력 폴더를 유지한다. --max-attempts 64는 미완성 후보마다
이번 실행에서 새로 시도할 횟수이며, 이미 완료한 pad는 다시 생성하지 않는다.
기존 rejected.jsonl의 마지막 attempt 다음부터 시작한다. 설정 JSON의 seed,
max_attempts_per_candidate, 품질 기준, 이전 임베딩 파일은 변경하지 않는다.
"""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
from padopt.common import read_config, save_json, source_signature, file_sha, digest
from padopt.geometry import from_shap_e, save_pad, write_stl
from padopt.xml_model import build_xml
from padopt.shap_e_runtime import initialize, load_tensor, seed_everything


def seed_for_attempt(base_seed, round_index, index, attempt):
    # Keep legacy seeds for the first 100 attempts. Simply adding attempt >= 100
    # would reuse the next candidate's seeds (the legacy index stride is 100).
    if attempt < 100:
        return base_seed + round_index * 10000000 + index * 100 + attempt
    token = f"pad-retry-v1:{base_seed}:{round_index}:{index}:{attempt}".encode()
    return (int.from_bytes(hashlib.sha256(token).digest()[:8], "big") & ((1 << 62) - 1)) | (1 << 62)


def rejection_history(path):
    """Load old and new rejection records once; only a torn final line is ignored."""
    next_attempt = {}
    reasons = {}
    if not path.is_file():
        return next_attempt, reasons
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):
                backup = path.with_name("rejected.interrupted.txt")
                with backup.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
                temporary = path.with_suffix(".repair.tmp")
                temporary.write_text("\n".join(lines[:number - 1]) + "\n", encoding="utf-8")
                temporary.replace(path)
                print(f"[resume] Saved interrupted final log line to {backup}", flush=True)
                continue
            raise RuntimeError(f"Invalid rejection record: {path}:{number}")
        index, attempt = record.get("index"), record.get("attempt")
        if type(index) is not int or type(attempt) is not int or index < 0 or attempt < 0:
            raise RuntimeError(f"Invalid rejection index/attempt: {path}:{number}")
        next_attempt[index] = max(next_attempt.get(index, 0), attempt + 1)
        reasons.setdefault(index, Counter())[str(record.get("reason", "unspecified"))] += 1
    return next_attempt, reasons


def append_rejection(path, record):
    # Preserve a torn legacy final line as its own line before appending JSON.
    with path.open("ab+") as stream:
        end = stream.tell()
        if end:
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                stream.seek(0, 2)
                stream.write(b"\n")
        stream.seek(0, 2)
        stream.write((json.dumps(record) + "\n").encode("utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.json")
    p.add_argument("--count", type=int)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--embedding", help="An embedding bank made by optimize_embeddings.py")
    p.add_argument("--shap-e-dir")
    p.add_argument("--device", default="auto")
    p.add_argument("--allow-modified-mc", action="store_true")
    p.add_argument("--max-attempts", type=int, help="New attempts per unfinished candidate in this invocation; does not change the run signature")
    args = p.parse_args()
    cfg = read_config(args.config)
    count = args.count if args.count is not None else cfg["generation"]["count"]
    if count < 1 or args.round < 0:
        p.error("count must be positive and round must be non-negative")
    if args.round > 0 and not args.embedding:
        p.error("Later rounds require --embedding; this prevents accidentally starting a new random round.")
    max_attempts = args.max_attempts if args.max_attempts is not None else cfg["generation"]["max_attempts_per_candidate"]
    if type(max_attempts) is not int or max_attempts < 1:
        p.error("max-attempts must be a positive integer")
    rt = initialize(cfg, args.shap_e_dir, args.device, args.allow_modified_mc)
    torch = rt["torch"]
    from shap_e.diffusion.sample import sample_latents
    from shap_e.util.notebooks import decode_latent_mesh
    bank = None
    if args.embedding:
        obj = load_tensor(torch, args.embedding)
        if isinstance(obj, dict) and obj.get("source_signature") != source_signature(cfg):
            raise ValueError("Embedding bank was fitted for a different pad domain/base gripper")
        bank = obj["embeddings"] if isinstance(obj, dict) else obj
        if bank.ndim != 2 or bank.shape[1] != 768 or len(bank) == 0 or not torch.isfinite(bank).all():
            raise ValueError("Expected a finite K x 768 embedding bank")
    folder = Path(cfg["output_dir"]) / ("round_" + str(args.round).zfill(3))
    folder.mkdir(parents=True, exist_ok=True)
    signature = digest({"source": source_signature(cfg), "generation": cfg["generation"], "round": args.round,
                        "embedding_sha": file_sha(args.embedding) if args.embedding else None, "shap_e": rt["provenance"]})
    if (folder / "run.json").exists():
        previous = json.loads((folder / "run.json").read_text())
        if previous["signature"] != signature:
            raise RuntimeError("This round already has a different configuration/source. Use a new output_dir.")
    else:
        save_json(folder / "run.json", {"signature": signature, "config": cfg, "round": args.round,
                                      "embedding_path": str(Path(args.embedding).resolve()) if args.embedding else None,
                                      "shap_e": rt["provenance"]})
    rejected_path = folder / "rejected.jsonl"
    next_attempts, rejection_reasons = rejection_history(rejected_path)
    seen = set()
    successes = 0
    committed = set()
    # Preload every completed surface before filling holes, including candidates
    # after a missing index. Their files and metadata remain untouched.
    for index in range(count):
        candidate = folder / ("pad_" + str(index).zfill(4))
        metadata_file = candidate / "metadata.json"
        if metadata_file.exists():
            previous = json.loads(metadata_file.read_text())
            if previous.get("run_signature") != signature or not (candidate / "latent.pt").exists() or not (candidate / "gripper_with_pad.xml").exists():
                raise RuntimeError("Incomplete or incompatible committed candidate: " + str(candidate))
            seen.add(previous["surface_hash"])
            successes += 1
            committed.add(index)
    if successes:
        print(f"[resume] Keeping {successes}/{count} committed pads in {folder}", flush=True)
    for index in range(count):
        if index in committed:
            continue
        candidate = folder / ("pad_" + str(index).zfill(4))
        metadata_file = candidate / "metadata.json"
        candidate.mkdir(parents=True, exist_ok=True)
        state_path = candidate / "attempt_state.json"
        first_attempt = next_attempts.get(index, 0)
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("run_signature") != signature or type(state.get("next_attempt")) is not int or state["next_attempt"] < 0:
                raise RuntimeError("Incompatible attempt checkpoint: " + str(state_path))
            first_attempt = max(first_attempt, state["next_attempt"])
        if first_attempt:
            print(f"[resume] {candidate.name}: continuing with attempt {first_attempt} (0-based)", flush=True)
        reasons = rejection_reasons.setdefault(index, Counter())
        for attempt in range(first_attempt, first_attempt + max_attempts):
            seed = seed_for_attempt(cfg["generation"]["seed"], args.round, index, attempt)
            # Write before GPU work, so interruption cannot lose the attempt cursor.
            save_json(state_path, {"run_signature": signature, "next_attempt": attempt + 1, "seed": seed})
            seed_everything(torch, seed)
            if bank is None:
                prompt = cfg["generation"]["prompts"][index % len(cfg["generation"]["prompts"])]
                kwargs = {"texts": [prompt]}
                with torch.no_grad():
                    condition = rt["model"].wrapped.clip(batch_size=1, texts=[prompt]).detach().cpu()
                conditioning_index = index % len(cfg["generation"]["prompts"])
            else:
                prompt = None
                conditioning_index = index % len(bank)
                condition = bank[conditioning_index:conditioning_index + 1].detach().cpu()
                kwargs = {"embeddings": condition.to(rt["device"])}
            # Dependency/model failures abort instead of silently becoming fake pads.
            with torch.no_grad():
                latent = sample_latents(batch_size=1, model=rt["model"], diffusion=rt["diffusion"], model_kwargs=kwargs,
                    guidance_scale=cfg["generation"]["guidance_scale"], progress=True, clip_denoised=True,
                    use_fp16=rt["device"].type == "cuda", use_karras=True, karras_steps=cfg["generation"]["karras_steps"],
                    sigma_min=1e-3, sigma_max=160, s_churn=0)[0]
                decoded = decode_latent_mesh(rt["xm"], latent).tri_mesh()
            try:
                s, z, radius, thickness, coverage = from_shap_e(decoded.verts, decoded.faces, cfg)
                surface_hash = hashlib.sha256(np.rint(thickness * 1e6 / 20).astype(np.int32).tobytes()).hexdigest()
                if surface_hash in seen:
                    raise ValueError("Duplicate processed pad surface at 20 micrometre quantization")
                stats = save_pad(candidate, cfg, s, z, radius, thickness)
            except ValueError as e:
                reason = str(e)
                reasons[reason] += 1
                append_rejection(rejected_path, {"index": index, "attempt": attempt, "seed": seed, "reason": reason})
                print(f"[reject] {candidate.name} attempt={attempt} seed={seed}: {reason}", flush=True)
                del latent, decoded
                if rt["device"].type == "cuda":
                    torch.cuda.empty_cache()
                continue
            torch.save(latent.detach().cpu(), candidate / "latent.pt")
            torch.save(condition, candidate / "condition.pt")
            if cfg["generation"]["save_raw_mesh"]:
                write_stl(candidate / "raw_shap_e.stl", decoded.verts, decoded.faces)
            metadata = {"candidate_id": candidate.name, "round": args.round, "seed": seed, "attempt": attempt,
                        "source": "shap_e", "prompt": prompt, "conditioning_index": conditioning_index,
                        "projection_coverage": coverage, "surface_hash": surface_hash, "source_signature": source_signature(cfg),
                        "run_signature": signature, **stats}
            # Metadata is the completion marker; interruptions before this point
            # can be retried deterministically without committing partial results.
            build_xml(cfg, candidate, check_metadata=False)
            save_json(metadata_file, metadata)
            seen.add(surface_hash)
            successes += 1
            print("[" + str(successes) + "/" + str(count) + "] " + str(candidate), flush=True)
            del latent, decoded
            if rt["device"].type == "cuda":
                torch.cuda.empty_cache()
            break
        else:
            details = "; ".join(f"{reason} ({number})" for reason, number in reasons.most_common())
            raise RuntimeError(
                f"Could not obtain a valid distinct pad for index {index} after {max_attempts} new attempts "
                f"(attempts {first_attempt}..{first_attempt + max_attempts - 1}). "
                f"Committed pads are preserved. Rerun the same command to continue with new seeds. "
                f"Rejection history: {details}. See {rejected_path}; no substitute geometry was inserted."
            )
    save_json(folder / "generation_summary.json", {"requested": count, "completed": successes, "source": "shap_e"})
    print("Complete: " + str(successes) + " Shap-E pads (one mirrored pair per candidate).")


if __name__ == "__main__":
    main()
