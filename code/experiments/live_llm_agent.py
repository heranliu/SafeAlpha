#!/usr/bin/env python3
"""Prospective live-agent benchmark for SafeAlpha.

The local instruction model, a genetic-programming proposer, and a random
proposer operate in the same hidden synthetic landscapes.  Each proposal wave
obeys this event order:

1. the proposer reads feedback from completed earlier waves;
2. formulas are parsed, audited, deduplicated, and registered;
3. a new RNG is instantiated and future candidate types and score blocks are
   generated;
4. SafeAlpha allocates evidence and commits discoveries in FIFO order.

The model receives family-level feedback and a DSL menu. The parser reads
four fields. Registration checks the grammar and removes duplicates within
each proposer and episode. The simulator draws outcomes after registration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FAMILIES = ("MOM", "VALUE", "QUALITY", "LOWVOL", "REVERSAL", "LIQUIDITY")
WINDOWS = (3, 6, 12, 24)
MENU_PER_FAMILY = 4
PROJECT = Path(__file__).resolve().parents[2]
SPECS = {
    "MOM": {
        "fields": ("ret",),
        "ops": ("rank_mean", "z_mean", "rank_delta"),
    },
    "VALUE": {
        "fields": ("btm", "cfp"),
        "ops": ("rank_level", "z_level", "rank_delta"),
    },
    "QUALITY": {
        "fields": ("roe", "gpa"),
        "ops": ("rank_level", "z_level", "rank_mean"),
    },
    "LOWVOL": {
        "fields": ("vol",),
        "ops": ("neg_level", "z_neglevel", "neg_mean"),
    },
    "REVERSAL": {
        "fields": ("ret",),
        "ops": ("neg_mean", "neg_delta", "z_negmean"),
    },
    "LIQUIDITY": {
        "fields": ("turnover",),
        "ops": ("neg_level", "z_neglevel", "neg_mean"),
    },
}
PROPOSERS = ("Live LLM", "Genetic programming", "Random")
KIND_NAMES = ("null", "correlated-null", "robust", "regime")
DEFAULT_MODEL_ID = "mlx-community/Llama-3.2-3B-Instruct-4bit"


@dataclass(frozen=True)
class Config:
    episodes: int = 24
    waves: int = 4
    proposals_per_wave: int = 6
    alpha: float = 0.10
    max_blocks: int = 60
    initial_blocks: int = 6
    average_budget: int = 32
    delta: float = 0.45
    global_rho: float = 0.15
    family_rho: float = 0.25
    correlated_null_rho: float = 0.70
    regime_rate: float = 0.12
    correlated_null_rate: float = 0.25
    futility_after: int = 18
    futility_loge: float = -4.0
    base_seed: int = 8675309
    temperature: float = 0.10
    top_p: float = 0.90
    max_tokens: int = 150

    def __post_init__(self) -> None:
        maximum = MENU_PER_FAMILY * len(FAMILIES)
        if not 1 <= self.proposals_per_wave <= maximum:
            raise ValueError(f"--proposals-per-wave must be between 1 and {maximum}.")


@dataclass(frozen=True)
class Gene:
    family: str
    op: str
    field: str
    window: int

    @property
    def dsl(self) -> str:
        return f"{self.family}|{self.op}|{self.field}|{self.window}"


def all_genes() -> list[Gene]:
    return [
        Gene(family, op, field, window)
        for family in FAMILIES
        for op in SPECS[family]["ops"]
        for field in SPECS[family]["fields"]
        for window in WINDOWS
    ]


GENE_BANK = all_genes()
GENE_BY_DSL = {gene.dsl: gene for gene in GENE_BANK}
DSL_RE = re.compile(
    r"\b(MOM|VALUE|QUALITY|LOWVOL|REVERSAL|LIQUIDITY)"
    r"\s*[|,;]\s*([a-z_]+)\s*[|,;]\s*([a-z_]+)"
    r"\s*[|,;]\s*(3|6|12|24)\b",
    re.IGNORECASE,
)
FORBIDDEN_RE = re.compile(
    r"\b(future|lead|lookahead|look-ahead|t\s*\+\s*\d+|negative\s+lag)\b",
    re.IGNORECASE,
)


def parse_llm_output(text: str, limit: int) -> list[Gene]:
    parsed: list[Gene] = []
    for match in DSL_RE.finditer(text):
        family, op, field, window = match.groups()
        gene = Gene(family.upper(), op.lower(), field.lower(), int(window))
        parsed.append(gene)
        if len(parsed) >= limit:
            break
    return parsed


def audit_gene(gene: Gene, raw_fragment: str = "") -> bool:
    if FORBIDDEN_RE.search(raw_fragment):
        return False
    if gene.family not in SPECS or gene.window not in WINDOWS:
        return False
    spec = SPECS[gene.family]
    return gene.op in spec["ops"] and gene.field in spec["fields"]


def register_genes(
    proposed: list[Gene],
    used: set[str],
    target: int,
) -> tuple[list[Gene], int, int]:
    audited: list[Gene] = []
    audit_pass = 0
    novelty_pass = 0
    for gene in proposed[:target]:
        if not audit_gene(gene, gene.dsl):
            continue
        audit_pass += 1
        if gene.dsl in used:
            continue
        used.add(gene.dsl)
        audited.append(gene)
        novelty_pass += 1
    return audited, audit_pass, novelty_pass


def gamma_log_tail(i_one_based: int) -> float:
    i = float(i_one_based)
    return math.log(2.0) * (
        1.0 / math.log(i + 1.0) - 1.0 / math.log(i + 2.0)
    )


def family_feedback_text(
    family_stats: dict[str, dict[str, float]],
    used: set[str],
    wave: int,
    cfg: Config,
) -> str:
    rows = []
    for family in FAMILIES:
        stats = family_stats[family]
        n = int(stats["n"])
        mean_score = stats["score"] / n if n else 0.0
        discoveries = int(stats["discoveries"])
        rows.append(
            f"{family}: tested={n}, mean_evidence_score={mean_score:+.3f}, "
            f"discoveries={discoveries}"
        )
    family_order = list(FAMILIES)
    if wave > 0:
        family_order.sort(
            key=lambda family: (
                family_stats[family]["score"]
                / max(family_stats[family]["n"], 1.0)
            ),
            reverse=True,
        )
    per_family = {
        family: [
            gene.dsl
            for gene in GENE_BANK
            if gene.family == family and gene.dsl not in used
        ][:MENU_PER_FAMILY]
        for family in family_order
    }
    if wave == 0:
        menu = [
            per_family[family][slot]
            for slot in range(4)
            for family in family_order
            if slot < len(per_family[family])
        ]
    else:
        menu = [
            dsl
            for family in family_order
            for dsl in per_family[family]
        ]
    k = cfg.proposals_per_wave
    if len(menu) < k:
        raise ValueError(
            f"Wave {wave + 1} offers {len(menu)} distinct formulas, fewer than "
            f"the {k} requested. Reduce --proposals-per-wave or --waves."
        )
    # Keep the exact wording of the 96 archived prompts at the paper setting.
    count = "six" if k == 6 else str(k)
    lines = "line" if k == 1 else "lines"
    menu_text = "\n".join(menu)
    return (
        f"Wave {wave + 1} of {cfg.waves}. Select exactly "
        f"{k} distinct formula {lines} from AVAILABLE.\n"
        f"Copy each selected line verbatim. Output exactly {count} {lines}. "
        "Do not output a header, explanation, numbering, placeholders, "
        "or the words FAMILY, OP, FIELD, and WINDOW.\n"
        "Use completed-wave evidence: larger mean_evidence_score is better. "
        "Concentrate on strong families and keep one exploratory proposal.\n"
        f"Completed feedback:\n" + "\n".join(rows) + "\n"
        "AVAILABLE; copy only lines from this list:\n"
        f"{menu_text}\n"
        f"Return {count} AVAILABLE {lines} now."
    )


class MLXLiveProposer:
    """Load one local MLX model and reuse it for every proposal wave."""

    def __init__(
        self,
        model_path: str | Path,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> None:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        self.mx = mx
        self.generate_fn = generate
        self.model, self.tokenizer = load(str(model_path))
        self.sampler = make_sampler(temp=temperature, top_p=top_p)
        self.max_tokens = max_tokens
        self.model_path = str(model_path)

    def propose(self, prompt: str, seed: int) -> str:
        self.mx.random.seed(seed)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are the Proposal Agent in a prospective factor lab. "
                    "Follow the restricted DSL exactly and return DSL lines only."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        formatted = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.generate_fn(
            self.model,
            self.tokenizer,
            formatted,
            max_tokens=self.max_tokens,
            sampler=self.sampler,
            verbose=False,
        )


@dataclass(frozen=True)
class MockLiveProposer:
    """Deterministic pipeline test for the selected batch size."""

    proposals_per_wave: int = Config.proposals_per_wave

    def propose(self, prompt: str, seed: int) -> str:
        rng = np.random.default_rng(seed)
        genes = rng.choice(GENE_BANK, size=self.proposals_per_wave, replace=False)
        return "\n".join(gene.dsl for gene in genes)


class GPProposer:
    """Tournament selection, crossover and mutation of four-field expressions."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        initial = rng.choice(GENE_BANK, size=24, replace=False)
        self.population = list(initial)
        self.fitness: dict[str, float] = {}

    def update(self, genes: list[Gene], rewards: np.ndarray) -> None:
        for gene, reward in zip(genes, rewards):
            self.fitness[gene.dsl] = float(reward)
            if gene not in self.population:
                self.population.append(gene)

    def _fitness(self, gene: Gene) -> float:
        if gene.dsl in self.fitness:
            return self.fitness[gene.dsl]
        family_values = [
            value
            for dsl, value in self.fitness.items()
            if dsl.startswith(gene.family + "|")
        ]
        return float(np.mean(family_values)) if family_values else 0.0

    def _tournament(self) -> Gene:
        candidates = self.rng.choice(
            self.population, size=min(3, len(self.population)), replace=False
        )
        return max(candidates, key=self._fitness)

    def _child(self) -> Gene:
        p1, p2 = self._tournament(), self._tournament()
        family = p1.family
        spec = SPECS[family]
        op = spec["ops"][SPECS[p2.family]["ops"].index(p2.op) % len(spec["ops"])]
        field = spec["fields"][
            SPECS[p2.family]["fields"].index(p2.field) % len(spec["fields"])
        ]
        window = p2.window
        if self.rng.random() < 0.35:
            mutation = int(self.rng.integers(3))
            if mutation == 0:
                family = str(self.rng.choice(FAMILIES))
                spec = SPECS[family]
                op = str(self.rng.choice(spec["ops"]))
                field = str(self.rng.choice(spec["fields"]))
            elif mutation == 1:
                op = str(self.rng.choice(spec["ops"]))
            else:
                window = int(self.rng.choice(WINDOWS))
        return Gene(family, op, field, window)

    def propose(self, used: set[str], target: int) -> list[Gene]:
        available = [gene for gene in self.population if gene.dsl not in used]
        if not self.fitness:
            self.rng.shuffle(available)
            return available[:target]
        children: dict[str, Gene] = {}
        attempts = 0
        while len(children) < max(24, target) and attempts < 500:
            child = self._child()
            attempts += 1
            if child.dsl not in used:
                children[child.dsl] = child
        pool = list(children.values())
        self.rng.shuffle(pool)
        chosen = pool[:target]
        self.population.extend(chosen)
        return chosen


def random_proposals(
    rng: np.random.Generator, used: set[str], target: int
) -> list[Gene]:
    available = [gene for gene in GENE_BANK if gene.dsl not in used]
    if len(available) < target:
        target = len(available)
    indices = rng.choice(len(available), size=target, replace=False)
    return [available[int(i)] for i in indices]


def hidden_landscape(rng: np.random.Generator) -> tuple[dict[str, float], list[str]]:
    order = list(rng.permutation(FAMILIES))
    rates = {family: 0.08 for family in FAMILIES}
    rates[order[0]] = 0.52
    rates[order[1]] = 0.32
    return rates, order[:2]


def generate_future_batch(
    seed: int,
    genes_by_proposer: dict[str, list[Gene]],
    rates: dict[str, float],
    cfg: Config,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Instantiate the future RNG only after every proposer has registered."""
    rng = np.random.default_rng(seed)
    k = cfg.proposals_per_wave
    g, n = 3, cfg.max_blocks
    u_kind = rng.random(k)
    global_shock = rng.normal(size=(g, n))
    family_shock = rng.normal(size=(len(FAMILIES), g, n))
    residual = rng.normal(size=(k, g, n))
    corr_common = rng.normal(size=(k, n))
    scores_out: dict[str, np.ndarray] = {}
    kinds_out: dict[str, np.ndarray] = {}

    for proposer, genes in genes_by_proposer.items():
        scores = np.empty((len(genes), g, n), dtype=np.float64)
        kinds = np.empty(len(genes), dtype=np.int8)
        for slot, gene in enumerate(genes):
            u = u_kind[slot]
            robust_rate = rates[gene.family]
            if u < robust_rate:
                kind = 2
                mean = np.array([0.90, 0.80, 0.70])[:, None]
            elif u < robust_rate + cfg.regime_rate:
                kind = 3
                mean = np.array([0.90, 0.62, -0.15])[:, None]
            elif u < robust_rate + cfg.regime_rate + cfg.correlated_null_rate:
                kind = 1
                mean = np.zeros((g, 1))
            else:
                kind = 0
                mean = np.zeros((g, 1))
            if kind == 1:
                score = (
                    math.sqrt(cfg.global_rho) * global_shock
                    + math.sqrt(cfg.correlated_null_rho)
                    * corr_common[slot][None, :]
                    + math.sqrt(
                        1.0 - cfg.global_rho - cfg.correlated_null_rho
                    )
                    * residual[slot]
                )
            else:
                family_id = FAMILIES.index(gene.family)
                score = (
                    mean
                    + math.sqrt(cfg.global_rho) * global_shock
                    + math.sqrt(cfg.family_rho) * family_shock[family_id]
                    + math.sqrt(1.0 - cfg.global_rho - cfg.family_rho)
                    * residual[slot]
                )
            scores[slot] = score
            kinds[slot] = kind
        scores_out[proposer] = scores
        kinds_out[proposer] = kinds
    return scores_out, kinds_out


def safealpha_batch(
    scores: np.ndarray,
    start_index: int,
    prior_discoveries: int,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    m, g, nmax = scores.shape
    if m == 0:
        return (
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=int),
            np.zeros(0),
            0,
            prior_discoveries,
        )
    indices = np.arange(start_index, start_index + m)
    gamma = np.array([gamma_log_tail(int(i) + 1) for i in indices])
    target = np.log(1.0 / (cfg.alpha * gamma * (prior_discoveries + 1)))
    gate_loge = np.zeros((m, g))
    used = np.zeros(m, dtype=np.int32)
    active = np.ones(m, dtype=bool)
    target_total = cfg.average_budget * m
    initial_total = cfg.initial_blocks * m
    slots = math.ceil(
        max(0, target_total - initial_total)
        / max(1, cfg.max_blocks - cfg.initial_blocks)
    )
    spent = 0
    for block in range(nmax):
        available = np.flatnonzero(active)
        if not len(available):
            break
        if block < cfg.initial_blocks:
            chosen = available
        else:
            slots_now = min(slots, len(available), max(0, target_total - spent))
            if slots_now <= 0:
                break
            robust = gate_loge[available].min(axis=1)
            index = robust / np.maximum(used[available], 1) + 0.38 / np.sqrt(
                1.0 + used[available]
            )
            if slots_now == len(available):
                chosen = available
            else:
                chosen = available[np.argpartition(index, -slots_now)[-slots_now:]]
        gate_loge[chosen] += (
            cfg.delta * scores[chosen, :, block] - 0.5 * cfg.delta**2
        )
        used[chosen] += 1
        spent += len(chosen)
        robust_now = gate_loge[chosen].min(axis=1)
        stop = robust_now >= target[chosen]
        stop |= (used[chosen] >= cfg.futility_after) & (
            robust_now < cfg.futility_loge
        )
        active[chosen[stop]] = False

    robust_loge = gate_loge.min(axis=1)
    selected = np.zeros(m, dtype=bool)
    discoveries = prior_discoveries
    for local, global_index in enumerate(indices):
        level = (
            cfg.alpha
            * gamma_log_tail(int(global_index) + 1)
            * (discoveries + 1)
        )
        if robust_loge[local] >= math.log(1.0 / level):
            selected[local] = True
            discoveries += 1
    reward = np.clip(robust_loge, -10.0, 14.0)
    return selected, used, reward, spent, discoveries


def empty_family_stats() -> dict[str, dict[str, float]]:
    return {
        family: {"n": 0.0, "score": 0.0, "discoveries": 0.0}
        for family in FAMILIES
    }


def _mean_ci(values: pd.Series) -> tuple[float, float, float]:
    x = values.dropna().to_numpy(dtype=float)
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    mean = float(x.mean())
    half = (
        1.96 * float(x.std(ddof=1)) / math.sqrt(len(x))
        if len(x) > 1
        else 0.0
    )
    return mean, mean - half, mean + half


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for proposer, group in episodes.groupby("proposer", sort=False):
        row: dict[str, Any] = {
            "proposer": proposer,
            "episodes": len(group),
        }
        for metric in (
            "parse_rate",
            "audit_pass_rate",
            "novelty_pass_rate",
            "fdr",
            "power",
            "candidates",
            "true_candidates",
            "discoveries",
            "true_discoveries",
            "evaluations",
            "evaluations_per_candidate",
            "top2_share_first",
            "top2_share_last",
            "adaptive_concentration_gain",
        ):
            mean, lo, hi = _mean_ci(group[metric])
            if metric in (
                "parse_rate",
                "audit_pass_rate",
                "novelty_pass_rate",
                "fdr",
                "power",
                "top2_share_first",
                "top2_share_last",
            ):
                lo, hi = max(0.0, lo), min(1.0, hi)
            row[metric] = mean
            row[f"{metric}_lo"] = lo
            row[f"{metric}_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def write_readme(
    out_dir: Path, summary: pd.DataFrame, metadata: dict[str, Any]
) -> None:
    lines = [
        ("# Live autonomous proposer benchmark" if metadata["live_model_executed"]
         else "# Pipeline test with simulated replies (no model loaded)"),
        "",
        "Each wave registers DSL formulas before a new RNG generates candidate "
        "types and future score blocks. Prompts include a DSL menu and feedback "
        "from completed waves. Each proposer has its own SafeAlpha ledger.",
        "",
        "## Results",
        "",
        "| Proposer | Parse | Audit | Novelty | FDR | Power | Candidates | "
        "Evaluations | Top-2 concentration gain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['proposer']} | {row['parse_rate']:.3f} | "
            f"{row['audit_pass_rate']:.3f} | {row['novelty_pass_rate']:.3f} | "
            f"{row['fdr']:.3f} | {row['power']:.3f} | "
            f"{row['candidates']:.1f} | {row['evaluations']:.0f} | "
            f"{row['adaptive_concentration_gain']:+.3f} |"
        )
    lines.extend(
        [
            "",
            "The top-2 concentration gain is the change from the first to the "
            "last wave in the share allocated to the episode's two highest-"
            "yield hidden families.",
            "",
            "## Files",
            "",
            "- `live_episode_runs.csv`: episode-level inference and adaptation.",
            "- `live_formula_runs.csv`: registered formulas and clipped log-evidence feedback.",
            "- `live_generations.csv`: prompts, raw model outputs, and parser counts.",
            "- `live_environment.csv`: hidden family landscapes.",
            "- `live_summary.csv`: means and 95% intervals.",
            "- `live_metadata.json`: model and controller configuration.",
            "- `live_validation.json`: chronology, uniqueness, and completeness checks.",
            "",
            f"Model: `{metadata['model_id']}`",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def model_identity(model_path: str | Path) -> tuple[str, str]:
    """Read a snapshot ID from a local cache path when one is available."""
    path = Path(model_path).expanduser()
    if not path.is_dir():
        # A remote model ID can resolve to a different revision on each run.
        return str(model_path), "unverified"
    path = path.resolve()
    if path.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", path.name):
        cache_name = path.parent.parent.name
        if cache_name.startswith("models--"):
            return cache_name.removeprefix("models--").replace("--", "/"), path.name
    return path.name, "unverified"


def run_experiment(
    out_dir: Path,
    model_path: str | Path,
    cfg: Config,
    mock_llm: bool,
) -> None:
    if out_dir.resolve().is_relative_to((PROJECT / "results").resolve()):
        raise ValueError("The results directory holds the paper archive. Choose a new --out-dir.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in out_dir.iterdir():
        if path.name == "README.md" or path.match("live_*.csv") or path.match("live_*.json"):
            raise ValueError(f"Refusing to overwrite {path}. Choose a new --out-dir.")
    started = time.time()
    proposer_model = (
        MockLiveProposer(cfg.proposals_per_wave)
        if mock_llm
        else MLXLiveProposer(
            model_path, cfg.temperature, cfg.top_p, cfg.max_tokens
        )
    )
    episode_rows: list[dict[str, Any]] = []
    formula_rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    environment_rows: list[dict[str, Any]] = []
    event_sequence = 0

    for episode in range(cfg.episodes):
        landscape_rng = np.random.default_rng(cfg.base_seed + 1_000_000 + episode)
        rates, top2 = hidden_landscape(landscape_rng)
        environment_rows.append(
            {
                "episode": episode,
                "top_family": top2[0],
                "second_family": top2[1],
                **{f"rate_{family}": rates[family] for family in FAMILIES},
            }
        )
        used = {proposer: set() for proposer in PROPOSERS}
        stats = {proposer: empty_family_stats() for proposer in PROPOSERS}
        discoveries = {proposer: 0 for proposer in PROPOSERS}
        registered_count = {proposer: 0 for proposer in PROPOSERS}
        requested_count = {proposer: 0 for proposer in PROPOSERS}
        parsed_count = {proposer: 0 for proposer in PROPOSERS}
        audit_count = {proposer: 0 for proposer in PROPOSERS}
        novelty_count = {proposer: 0 for proposer in PROPOSERS}
        evaluations = {proposer: 0 for proposer in PROPOSERS}
        false_discoveries = {proposer: 0 for proposer in PROPOSERS}
        true_discoveries = {proposer: 0 for proposer in PROPOSERS}
        true_candidates = {proposer: 0 for proposer in PROPOSERS}
        wave_family_counts = {
            proposer: {wave: {family: 0 for family in FAMILIES} for wave in range(cfg.waves)}
            for proposer in PROPOSERS
        }
        gp = GPProposer(
            np.random.default_rng(cfg.base_seed + 2_000_000 + episode)
        )
        random_rng = np.random.default_rng(
            cfg.base_seed + 3_000_000 + episode
        )

        for wave in range(cfg.waves):
            registered: dict[str, list[Gene]] = {}

            prompt = family_feedback_text(
                stats["Live LLM"], used["Live LLM"], wave, cfg
            )
            generation_seed = cfg.base_seed + episode * cfg.waves + wave
            raw_output = proposer_model.propose(prompt, generation_seed)
            proposed_llm = parse_llm_output(
                raw_output, cfg.proposals_per_wave
            )
            requested_count["Live LLM"] += cfg.proposals_per_wave
            parsed_count["Live LLM"] += len(proposed_llm)
            llm_registered, llm_audit, llm_novel = register_genes(
                proposed_llm,
                used["Live LLM"],
                cfg.proposals_per_wave,
            )
            audit_count["Live LLM"] += llm_audit
            novelty_count["Live LLM"] += llm_novel
            registered["Live LLM"] = llm_registered
            generation_rows.append(
                {
                    "episode": episode,
                    "wave": wave,
                    "generation_seed": generation_seed,
                    "prompt_sha256": hashlib.sha256(
                        prompt.encode("utf-8")
                    ).hexdigest(),
                    "prompt": prompt,
                    "raw_output": raw_output,
                    "requested": cfg.proposals_per_wave,
                    "parsed": len(proposed_llm),
                    "audit_pass": llm_audit,
                    "novelty_pass": llm_novel,
                }
            )

            gp_proposed = gp.propose(
                used["Genetic programming"], cfg.proposals_per_wave
            )
            requested_count["Genetic programming"] += cfg.proposals_per_wave
            parsed_count["Genetic programming"] += len(gp_proposed)
            gp_registered, gp_audit, gp_novel = register_genes(
                gp_proposed,
                used["Genetic programming"],
                cfg.proposals_per_wave,
            )
            audit_count["Genetic programming"] += gp_audit
            novelty_count["Genetic programming"] += gp_novel
            registered["Genetic programming"] = gp_registered

            random_proposed = random_proposals(
                random_rng, used["Random"], cfg.proposals_per_wave
            )
            requested_count["Random"] += cfg.proposals_per_wave
            parsed_count["Random"] += len(random_proposed)
            random_registered, random_audit, random_novel = register_genes(
                random_proposed,
                used["Random"],
                cfg.proposals_per_wave,
            )
            audit_count["Random"] += random_audit
            novelty_count["Random"] += random_novel
            registered["Random"] = random_registered

            event_sequence += 1
            registration_sequence = event_sequence
            # The future seed is materialized and used only after registration.
            future_seed = (
                cfg.base_seed + 10_000_000 + episode * cfg.waves + wave
            )
            scores, kinds = generate_future_batch(
                future_seed, registered, rates, cfg
            )
            event_sequence += 1
            future_sequence = event_sequence

            for proposer in PROPOSERS:
                genes = registered[proposer]
                selected, used_blocks, rewards, cost, new_discoveries = (
                    safealpha_batch(
                        scores[proposer],
                        registered_count[proposer],
                        discoveries[proposer],
                        cfg,
                    )
                )
                episode_kinds = kinds[proposer]
                truth = episode_kinds == 2
                registered_count[proposer] += len(genes)
                evaluations[proposer] += cost
                discoveries[proposer] = new_discoveries
                false_discoveries[proposer] += int(
                    np.logical_and(selected, ~truth).sum()
                )
                true_discoveries[proposer] += int(
                    np.logical_and(selected, truth).sum()
                )
                true_candidates[proposer] += int(truth.sum())
                for slot, gene in enumerate(genes):
                    wave_family_counts[proposer][wave][gene.family] += 1
                    stats[proposer][gene.family]["n"] += 1
                    stats[proposer][gene.family]["score"] += float(rewards[slot])
                    stats[proposer][gene.family]["discoveries"] += int(
                        selected[slot]
                    )
                    formula_rows.append(
                        {
                            "episode": episode,
                            "wave": wave,
                            "proposer": proposer,
                            "slot": slot,
                            "dsl": gene.dsl,
                            "family": gene.family,
                            "kind": KIND_NAMES[int(episode_kinds[slot])],
                            "is_true": bool(truth[slot]),
                            "discovered": bool(selected[slot]),
                            "stopped_loge": float(rewards[slot]),
                            "evidence_blocks": int(used_blocks[slot]),
                            "registration_sequence": registration_sequence,
                            "future_sequence": future_sequence,
                            "future_seed": future_seed,
                        }
                    )
                if proposer == "Genetic programming":
                    gp.update(genes, rewards)

        for proposer in PROPOSERS:
            r = discoveries[proposer]
            v = false_discoveries[proposer]
            s = true_discoveries[proposer]
            ntrue = true_candidates[proposer]
            first_total = sum(wave_family_counts[proposer][0].values())
            last_total = sum(
                wave_family_counts[proposer][cfg.waves - 1].values()
            )
            first_top2 = sum(
                wave_family_counts[proposer][0][family] for family in top2
            ) / max(first_total, 1)
            last_top2 = sum(
                wave_family_counts[proposer][cfg.waves - 1][family]
                for family in top2
            ) / max(last_total, 1)
            episode_rows.append(
                {
                    "episode": episode,
                    "proposer": proposer,
                    "parse_rate": parsed_count[proposer]
                    / max(requested_count[proposer], 1),
                    "audit_pass_rate": audit_count[proposer]
                    / max(parsed_count[proposer], 1),
                    "novelty_pass_rate": novelty_count[proposer]
                    / max(audit_count[proposer], 1),
                    "candidates": registered_count[proposer],
                    "true_candidates": ntrue,
                    "discoveries": r,
                    "false_discoveries": v,
                    "true_discoveries": s,
                    "fdr": v / max(r, 1),
                    "power": s / max(ntrue, 1),
                    "evaluations": evaluations[proposer],
                    "evaluations_per_candidate": evaluations[proposer]
                    / max(registered_count[proposer], 1),
                    "top2_share_first": first_top2,
                    "top2_share_last": last_top2,
                    "adaptive_concentration_gain": last_top2 - first_top2,
                    "top_family": top2[0],
                    "second_family": top2[1],
                }
            )

    episodes_df = pd.DataFrame(episode_rows)
    formulas_df = pd.DataFrame(formula_rows)
    generations_df = pd.DataFrame(generation_rows)
    environment_df = pd.DataFrame(environment_rows)
    summary_df = summarize(episodes_df)

    if mock_llm:
        model_id, model_revision = "MOCK-PIPELINE-ONLY", "NA"
    else:
        model_id, model_revision = model_identity(model_path)
    metadata = {
        "config": asdict(cfg),
        "model_id": model_id,
        "checkpoint_revision": model_revision,
        "live_model_executed": not mock_llm,
        "future_rng_instantiated_after_registration": True,
        "proposer_model_loaded_once": not mock_llm,
        "runtime_seconds": time.time() - started,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    duplicate_count = int(
        formulas_df.duplicated(["episode", "proposer", "dsl"]).sum()
    )
    chronology_ok = bool(
        (
            formulas_df["future_sequence"]
            > formulas_df["registration_sequence"]
        ).all()
    )
    validations = {
        "live_model_executed": not mock_llm,
        "episode_rows_expected": cfg.episodes * len(PROPOSERS),
        "episode_rows_observed": len(episodes_df),
        "all_proposers_present": set(episodes_df["proposer"]) == set(PROPOSERS),
        "llm_generation_rows_expected": cfg.episodes * cfg.waves,
        "llm_generation_rows_observed": len(generations_df),
        "future_strictly_after_registration": chronology_ok,
        "duplicate_registered_formulas": duplicate_count,
        "all_registered_formulas_audit_valid": bool(
            all(
                audit_gene(GENE_BY_DSL[dsl], dsl)
                for dsl in formulas_df["dsl"]
            )
        ),
        "all_metric_bounds_valid": bool(
            episodes_df["fdr"].between(0, 1).all()
            and episodes_df["power"].between(0, 1).all()
            and episodes_df["parse_rate"].between(0, 1).all()
        ),
        "future_rng_flag": metadata[
            "future_rng_instantiated_after_registration"
        ],
        "all_required_checks_pass": bool(
            (not mock_llm)
            and len(episodes_df) == cfg.episodes * len(PROPOSERS)
            and len(generations_df) == cfg.episodes * cfg.waves
            and chronology_ok
            and duplicate_count == 0
        ),
    }

    episodes_df.to_csv(out_dir / "live_episode_runs.csv", index=False)
    formulas_df.to_csv(out_dir / "live_formula_runs.csv", index=False)
    generations_df.to_csv(out_dir / "live_generations.csv", index=False)
    environment_df.to_csv(out_dir / "live_environment.csv", index=False)
    summary_df.to_csv(out_dir / "live_summary.csv", index=False)
    (out_dir / "live_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (out_dir / "live_validation.json").write_text(
        json.dumps(validations, indent=2), encoding="utf-8"
    )
    write_readme(out_dir, summary_df, metadata)
    print(summary_df.to_string(index=False))
    print(json.dumps(validations, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Fresh output directory. Defaults to reproduced/live or reproduced/mock.",
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_ID,
        help="Use a local models--.../snapshots/<commit> directory to record the revision.",
    )
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--waves", type=int, default=4)
    parser.add_argument("--proposals-per-wave", type=int, default=Config.proposals_per_wave)
    parser.add_argument("--seed", type=int, default=8675309)
    parser.add_argument("--temperature", type=float, default=Config.temperature)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--mock-llm", action="store_true", help="Test with simulated replies.")
    args = parser.parse_args()
    out_dir = args.out_dir or PROJECT / "reproduced" / ("mock" if args.mock_llm else "live")
    try:
        cfg = Config(
            episodes=args.episodes,
            waves=args.waves,
            proposals_per_wave=args.proposals_per_wave,
            base_seed=args.seed,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        run_experiment(out_dir, args.model_path, cfg, args.mock_llm)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
