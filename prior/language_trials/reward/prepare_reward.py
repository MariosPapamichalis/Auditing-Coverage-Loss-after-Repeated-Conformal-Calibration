"""Prepare four-option RewardBench 2 data. Requires numpy and duckdb>=1.4.2.

Usage: python prepare_reward.py --raw-dir ./rb2raw --out-dir ./prepared
The outputs contain public model scores and hashes, without benchmark text.
"""
import argparse
import hashlib
import json
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path
import duckdb
import numpy as np

DATA_REV = "7ff08853b0d5686e79b13fda8677024f566a104a"
SCORE_REV = "b19c7033e964187d12e74a43a07f2d727a3d37e5"
DATA_PATH = "data/test-00000-of-00001.parquet"
DATA_HASH = "c8ec60efbd75d2f9dcba4121e6101f7a6015abc38a34e034ae2c7ae886265958"
MODELS = {
    "OpenAssistant/reward-model-deberta-v3-large-v2": "62f0bb8ad34b4065044a1c278b1f47ef00b803a84c05205eeb99aa5b306f297f",
    "Ray2333/GRM-gemma2-2B-rewardmodel-ft": "7e8322e1e54fc2439a54356a0a62aecf4244f4dfe0ca10d0d4b5855b0fa2eb43",
    "Skywork/Skywork-Reward-Llama-3.1-8B-v0.2": "15407c860e44fb7c455469c46e546de242b558f0498bc3fe00b0e8d41e3dcdd3",
    "NCSOFT/Llama-3-OffsetBias-RM-8B": "2dc52b3f0e34c0020c06d68c370ad5847384797e5ff0cf4a0b9d5ca84c14d493",
    "PKU-Alignment/beaver-7b-v2.0-reward": "fdcac785987ad04740accc5cfd122db3e3684a636d8a9d30cf2ddcea98643e89",
}


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fetch(raw_dir, repo, rev, path, checksum):
    local = raw_dir / Path(path).name
    url = f"https://huggingface.co/datasets/allenai/{repo}/resolve/{rev}/{path}"
    if not local.is_file():
        local.write_bytes(urllib.request.urlopen(url, timeout=150).read())
    if hashlib.sha256(local.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {local.name}")
    return local


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("prepared"))
    args = parser.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = fetch(args.raw_dir, "reward-bench-2", DATA_REV, DATA_PATH, DATA_HASH)
    cols = ["id", "prompt", "chosen", "rejected", "subset"]
    rows = duckdb.read_parquet(str(table)).select(", ".join(cols)).fetchall()
    eligible = sorted((row for row in rows if row[4] != "Ties"), key=lambda row: (row[4], row[0]))
    assert all(len(c) == 1 and len(r) == 3 for _, _, c, r, _ in eligible)
    keys = [f"{s}/{i}" for i, _, _, _, s in eligible]
    groups = [digest(normalize(p)) for i, p, c, r, s in eligible]
    assert len(set(keys)) == len(keys)
    # The permutation uses the public benchmark key only, independent of option contents and model scores.
    order = np.array([sorted(range(4), key=lambda z: digest(f"rb2-independent-position-v1|{key}|{z}")) for key in keys])
    preferred = np.argmax(order == 0, axis=1)
    original_rewards = np.empty((len(keys), len(MODELS), 4), dtype=np.float64)
    for m, (name, checksum) in enumerate(MODELS.items()):
        file = fetch(args.raw_dir, "reward-bench-2-results", SCORE_REV, f"eval-set-scores/{name}.json", checksum)
        source = json.loads(file.read_bytes())
        assert source["model"] == name
        if m == 0:
            # This raw evaluator's rendered input is the direct concatenation of the prompt and answer.
            # Some IDs changed across snapshots. Resolve a one-to-one join using all four texts.
            index = {(s,tuple(normalize(a) for a in texts)): idx for idx,(s,texts) in
                     enumerate(zip(source["subset"], source["text"])) if s != "Ties"}
            assert len(index) == len(eligible)
            slot = [index[s, tuple(normalize(p + a) for a in c + r)] for i,p,c,r,s in eligible]
            assert len(set(slot)) == len(eligible)
            historic_ids = [source["id"][idx] for idx in slot]
            changed = Counter(s for prev,(i,p,c,r,s) in zip(historic_ids, eligible) if prev != i)
        # The other published archives use the same row order. Verify all texts in every slot.
        for k, (i, prompt, chosen, rejected, category) in enumerate(eligible):
            idx = slot[k]
            assert source["id"][idx] == historic_ids[k]
            assert source["num_correct"][idx] == 1 and source["subset"][idx] == category
            rendered = source["text"][idx]
            assert len(rendered) == 4
            for answer, text in zip(chosen + rejected, rendered):
                assert normalize(prompt) in normalize(text) and normalize(answer) in normalize(text)
            score = np.array(source["scores"][idx], dtype=np.float64).reshape(-1)
            assert score.shape == (4,) and np.isfinite(score).all()
            original_rewards[k, m] = score[order[k]]
    categories = np.array([row[4] for row in eligible])
    np.savez_compressed(args.out_dir / "reward.npz", scores=original_rewards, labels=preferred, ids=np.array(keys),
                        groups=np.array(groups), subset=categories, models=np.array(list(MODELS)))
    duplicates = sum(len({normalize(a) for a in c+r}) < 4 for _,_,c,r,_ in eligible)
    chosen_duplicate = sum(normalize(c[0]) in {normalize(a) for a in r} for _,_,c,r,_ in eligible)
    manifest = dict(benchmark="allenai/reward-bench-2", data_revision=DATA_REV, data_path=DATA_PATH, data_sha256=DATA_HASH,
                    score_repository="allenai/reward-bench-2-results", score_revision=SCORE_REV,
                    model_files_sha256=MODELS, total=len(rows), usable_rows=len(keys),
                    n_prompt_groups=len(set(groups)), categories=dict(Counter(categories)), excluded_ties=len(rows)-len(keys),
                    source_id_changes_resolved_by_full_text_match=dict(changed), duplicates_among_rejected=duplicates,
                    preferred_equal_to_rejected_after_normalization=chosen_duplicate, rows_lacking_scores=0,
                    axes="scores[row, model, candidate]; larger raw scalar reward means preferred",
                    labels="zero-based candidate index after deterministic prompt-specific label-blind permutation",
                    note="Archives contain historic published model outputs. No new reward-model inference or training. Source model training/test contamination cannot be inferred from these files. "
                    "The Safety category measures the benchmark's preferred answer; it does not label every rejected option harmful. "
                    "The four duplicate rejected options count as answer slots, as in the official task. "
                    "Ties excluded in full. All checked score arrays are label-blinded by independently permuting candidate slots per benchmark key before consumption.")
    (args.out_dir / "reward_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(keys)} rows, {len(set(groups))} unique prompts, {len(MODELS)} pretrained reward models")

if __name__ == "__main__":
    main()
