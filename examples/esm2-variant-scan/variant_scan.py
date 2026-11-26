# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-shot variant-effect scan with ESM-2 15B on a GPU smaller than the model, with FlexTensor weight streaming.

The masked-marginal method masks one residue at a time and scores every single amino-acid substitution as
log p(mutant) - log p(wild type) at the masked position. FlexTensor keeps the BF16 model in host RAM and streams its
transformer layers to the GPU; --cpu-ans streams them losslessly compressed.
"""

import argparse
import csv
import hashlib
import logging
import resource
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, EsmForMaskedLM

# [FlexTensor] Import FlexTensor modules
import flextensor
from flextensor import OffloadConfig

MODEL_ID = "biohub/esm2_t48_15B_UR50D"
REVISION = "5fbca39631164edc1d402a5aa369f982f72ee282"
MANAGER = "esm2"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
# TEM-1 beta-lactamase (UniProtKB P62593, BLAT_ECOLX), 286 residues. Sequence from UniProtKB
# (https://www.uniprot.org/uniprotkb/P62593/entry) by the UniProt Consortium, licensed under CC BY 4.0
# (https://creativecommons.org/licenses/by/4.0/).
TEM1 = (
    "MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRIDAGQEQLGRRIHYSQNDLVEYSPVTEKH"
    "LTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTTMPVAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLR"
    "SALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNRQIAEIGASLIKHW"
)
GIB = 1 << 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default=TEM1, help="protein sequence to scan (default: TEM-1 beta-lactamase)")
    parser.add_argument("--copies", type=int, default=4, help="masked copies per forward pass (default: 4)")
    parser.add_argument(
        "--gpu-budget-gib", type=float, default=15.0, help="GPU memory FlexTensor may use, in GiB (default: 15)"
    )
    parser.add_argument("--cpu-ans", action="store_true", help="stream the layers with lossless CPU-ANS compression")
    parser.add_argument("--repeats", type=int, default=1, help="timed scans of the whole sequence (default: 1)")
    parser.add_argument("--output", type=Path, default=Path("variant_scores.csv"), help="CSV of mutant and score")
    args = parser.parse_args()
    if args.copies < 1 or args.repeats < 1:
        parser.error("--copies and --repeats must be at least 1")
    return args


def offload_config(budget_gib: float, cpu_ans: bool) -> OffloadConfig:
    # [FlexTensor] Stream the 48 transformer layers; the embeddings and the language-model head stay on the GPU.
    # The budget is a fraction of the GPU's memory; activations come on top of it.
    fraction = min(1.0, budget_gib * GIB / torch.cuda.get_device_properties(0).total_memory)
    return OffloadConfig(
        include_patterns=["class:EsmLayer"],
        max_gpu_mem_fraction=fraction,
        # CPU-ANS uses FlexTensor's defaults: host-registered pinned memory and block transfers.
        cpu_ans_enabled=cpu_ans,
        profiling_iters=3,  # default 10; fewer profiling forwards shorten the setup
        min_blocks=2,  # default 4; lowered to reduce GPU memory usage
    )


def masked_batches(ids: torch.Tensor, mask_id: int, copies: int) -> list[tuple[torch.Tensor, list[int]]]:
    """Batches of `copies` copies of the sequence, each with one residue masked, and the residues each batch scores."""
    residues = ids.shape[1] - 2  # without the BOS and EOS tokens
    batches = []
    for first in range(0, residues, copies):
        # The last batch wraps around so every pass has the same shape; it scores only the residues not yet scored.
        positions = [(first + j) % residues for j in range(copies)]
        batch = ids.repeat(copies, 1)
        for row, residue in enumerate(positions):
            batch[row, residue + 1] = mask_id
        batches.append((batch.to("cuda"), positions[: min(copies, residues - first)]))
    return batches


@torch.inference_mode()
def forward(model: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
    return model(input_ids=batch, attention_mask=torch.ones_like(batch)).logits


def scan(model: torch.nn.Module, batches: list, residues: int, vocab: int) -> tuple[torch.Tensor, list[float]]:
    """Log-probabilities at every masked residue (residues x vocab) and the time of each forward pass in ms."""
    log_probs = torch.empty(residues, vocab)
    times = []
    for batch, positions in batches:
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = forward(model, batch)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
        for row, residue in enumerate(positions):
            log_probs[residue] = torch.log_softmax(logits[row, residue + 1].float(), dim=-1).cpu()
    return log_probs, times


def current_rss_gib() -> float:
    """Resident set size of this process now, from /proc/self/status (Linux), in GiB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / (1 << 20)  # the value is in KiB
    return float("nan")


def write_scores(path: Path, sequence: str, log_probs: torch.Tensor, token_ids: dict[str, int]) -> int:
    """Masked-marginal score of every single substitution, as rows like `M1A,-2.31`; returns the row count."""
    rows = 0
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mutant", "score"])
        for index, wild_type in enumerate(sequence):
            for mutant in AMINO_ACIDS.replace(wild_type, ""):
                score = log_probs[index, token_ids[mutant]] - log_probs[index, token_ids[wild_type]]
                writer.writerow([f"{wild_type}{index + 1}{mutant}", f"{score.item():.4f}"])
                rows += 1
    return rows


def main() -> None:
    args = parse_args()
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    if args.cpu_ans:
        # Prints the CPU-ANS plan and the "CPU-ANS ready" line with the raw and compressed byte totals.
        logging.getLogger("flextensor.compression").setLevel(logging.INFO)

    sequence = args.sequence.strip().upper()
    if not sequence or set(sequence) - set(AMINO_ACIDS):
        raise ValueError(f"the sequence must use only the one-letter codes {AMINO_ACIDS}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    ids = tokenizer(sequence, return_tensors="pt").input_ids
    token_ids = {letter: tokenizer.convert_tokens_to_ids(letter) for letter in AMINO_ACIDS}
    # [FlexTensor] Load the BF16 weights to host RAM instead of model.to("cuda").
    model = EsmForMaskedLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.bfloat16).eval()
    vocab = model.config.vocab_size
    batches = masked_batches(ids, tokenizer.mask_token_id, args.copies)

    # [FlexTensor] Enable offloading. The first forwards run discovery and profiling (and CPU-ANS calibration).
    model = flextensor.offload(model, config=offload_config(args.gpu_budget_gib, args.cpu_ans), name=MANAGER)
    start = time.perf_counter()
    for _ in range(flextensor.get_offload_manager(MANAGER).iters_before_inference):
        forward(model, batches[0][0])
    torch.cuda.synchronize()
    print(f"FlexTensor ready in {time.perf_counter() - start:.1f} s")
    setup_peak_gib = torch.cuda.max_memory_allocated() / GIB
    setup_rss_gib = current_rss_gib()

    torch.cuda.reset_peak_memory_stats()
    for index in range(args.repeats):
        log_probs, times = scan(model, batches, len(sequence), vocab)
        digest = hashlib.sha256(log_probs.numpy().tobytes()).hexdigest()[:16]
        print(
            f"scan {index + 1}: {len(times)} passes of {args.copies} x {ids.shape[1]} tokens, "
            f"{statistics.median(times):.1f} ms per pass (range {min(times):.1f}-{max(times):.1f}), "
            f"{sum(times) / 1e3:.1f} s, log-probs sha256 {digest}"
        )
    timed_peak_gib = torch.cuda.max_memory_allocated() / GIB
    print(f"GPU peak allocated: setup {setup_peak_gib:.1f} GiB, timed {timed_peak_gib:.1f} GiB")
    # ru_maxrss is the lifetime peak, including the model load, in KiB on Linux.
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)
    print(f"Host RSS: peak {peak_rss_gib:.1f} GiB, after setup {setup_rss_gib:.1f} GiB")
    rows = write_scores(args.output, sequence, log_probs, token_ids)
    print(f"Wrote {rows} substitution scores to {args.output}")

    # [FlexTensor] Release the offload resources; a one-shot script does not need the weights restored.
    flextensor.release(MANAGER, preserve_model=False)


if __name__ == "__main__":
    main()
