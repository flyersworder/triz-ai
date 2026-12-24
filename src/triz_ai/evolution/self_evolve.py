"""Usage-driven self-evolution — learn from web search results during analysis."""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from pydantic import BaseModel

from triz_ai.knowledge.contradictions import is_classic, lookup_with_observations

if TYPE_CHECKING:
    from triz_ai.engine.analyzer import AnalysisResult
    from triz_ai.llm.client import LLMClient
    from triz_ai.patents.repository import PatentRepository

logger = logging.getLogger(__name__)

_MAX_SNIPPET_CHARS = 1000
# Small enough that one failed call loses little and the answer fits its budget
_VALIDATION_BATCH_SIZE = 10
# Automatic runs delay the analysis that triggers them. This stops new validation
# calls; the one in progress can still take its full timeout.
_AUTO_TIME_LIMIT_SECONDS = 120.0


class SearchObservation(BaseModel):
    """A web search result captured during analysis, with its analysis context."""

    id: str
    title: str
    snippet: str | None = None
    url: str | None = None
    source_tool: str | None = None
    problem_text: str | None = None
    analysis_method: str | None = None
    improving_param: int | None = None
    worsening_param: int | None = None
    principle_ids: list[int] = []
    analysis_confidence: float = 0.0
    consolidated: bool = False
    observed_at: str | None = None
    consolidated_at: str | None = None


class ConsolidationResult(BaseModel):
    """Summary of a consolidation run."""

    observations_processed: int = 0
    observations_kept: int = 0  # left for the next run
    matrix_observations_added: int = 0
    candidate_principles_proposed: int = 0
    observations_pruned: int = 0


def _make_observation_id(title: str, snippet: str | None) -> str:
    """Generate a deterministic ID for deduplication."""
    content = f"{title}|{snippet or ''}"
    hash_hex = hashlib.sha256(content.encode()).hexdigest()[:16]
    return f"ws:{hash_hex}"


def _page_id(obs: SearchObservation) -> str:
    """Identify the web page behind an observation.

    The same page comes back with a different snippet for each query, and so with a
    different observation ID, but it is still one piece of evidence.
    """
    page = obs.title
    if obs.url:
        try:
            parts = urlsplit(obs.url)
            host = parts.netloc.lower().removeprefix("www.")
            page = f"{host}{parts.path.rstrip('/')}?{parts.query}"
        except ValueError:  # malformed URL
            page = obs.url
    # Older versions recorded wrong evidence under "ws:", and under "web:" for the classic
    # matrix. PatentStore ignores those rows, so new ones need another prefix there.
    classic = is_classic(obs.improving_param or 0, obs.worsening_param or 0)
    return ("page:" if classic else "web:") + hashlib.sha256(
        " ".join(page.split()).encode()
    ).hexdigest()[:16]


def _validate_group(
    llm_client: LLMClient,
    improving: int,
    worsening: int,
    group: list[SearchObservation],
    principle_ids: set[int],
    review_threshold: float,
    deadline: float | None,
) -> tuple[dict[str, dict[int, float]], list[SearchObservation], str | None]:
    """Ask the LLM which principles each observation supports.

    Returns the confident answers as {observation ID: {principle ID: confidence}},
    the observations that were not validated, and why the whole run should stop
    ("outage" or "time limit"), if it should.
    """
    from triz_ai.knowledge.parameters import get_parameter
    from triz_ai.llm.client import ProviderUnavailableError

    improving_param = get_parameter(improving)
    worsening_param = get_parameter(worsening)
    supported: dict[str, dict[int, float]] = {}
    kept: list[SearchObservation] = []

    for start in range(0, len(group), _VALIDATION_BATCH_SIZE):
        if deadline is not None and time.monotonic() >= deadline:
            return supported, kept + group[start:], "time limit"
        batch = group[start : start + _VALIDATION_BATCH_SIZE]
        try:
            result = llm_client.validate_observations(
                observations=[{"id": o.id, "title": o.title, "snippet": o.snippet} for o in batch],
                improving_param=improving,
                improving_name=(
                    improving_param.name if improving_param else f"Parameter {improving}"
                ),
                worsening_param=worsening,
                worsening_name=(
                    worsening_param.name if worsening_param else f"Parameter {worsening}"
                ),
                principle_ids=sorted(principle_ids),
            )
        except Exception as e:
            logger.warning(
                "Validation of %d web results failed for (%d, %d), keeping them for the "
                "next run: %s",
                len(batch),
                improving,
                worsening,
                e,
            )
            if isinstance(e, ProviderUnavailableError):
                return supported, kept + group[start:], "outage"
            kept.extend(batch)
            continue

        # Accept only what was asked about: the LLM can invent IDs and principles,
        # and text in a snippet can prompt it to. Omitted observations do not count.
        batch_ids = {o.id for o in batch}
        for validation in result.validations:
            if validation.observation_id not in batch_ids:
                continue
            for vp in validation.validated_principles:
                if vp.principle_id in principle_ids and vp.confidence >= review_threshold:
                    scores = supported.setdefault(validation.observation_id, {})
                    confidence = min(vp.confidence, 1.0)
                    scores[vp.principle_id] = max(scores.get(vp.principle_id, 0.0), confidence)

    return supported, kept, None


def collect_search_observations(
    result: AnalysisResult,
    store: PatentRepository,
) -> int:
    """Store web search results from analysis as search observations.

    Filters patent_examples to those with a 'source' field (web results),
    builds a SearchObservation from each, and stores in the DB.

    Returns number of observations stored.
    """
    # Principles that only fill up an empty matrix cell are guesses. If pages were checked
    # against them, the cell could learn nothing else.
    guesses = result.details.get("common_principles") or []
    principle_ids = [p["id"] for p in result.recommended_principles if p["id"] not in guesses]

    count = 0
    for example in result.patent_examples:
        source = example.get("source")
        if not source:
            continue

        title = example.get("title", "")
        snippet = example.get("abstract") or ""
        if not title:
            continue

        obs = SearchObservation(
            id=_make_observation_id(title, snippet),
            title=title,
            # Tools may return whole pages, and consolidation sends many at once.
            snippet=snippet[:_MAX_SNIPPET_CHARS],
            url=example.get("url"),
            source_tool=source,
            problem_text=result.problem,
            analysis_method=result.method,
            improving_param=(result.improving_param["id"] if result.improving_param else None),
            worsening_param=(result.worsening_param["id"] if result.worsening_param else None),
            principle_ids=principle_ids,
            analysis_confidence=result.contradiction_confidence,
            observed_at=datetime.now(UTC).isoformat(),
        )
        store.insert_search_observation(obs)
        count += 1

    if count > 0:
        logger.debug("Collected %d search observations", count)

    return count


def maybe_auto_consolidate(
    llm_client: LLMClient,
    store: PatentRepository,
    consolidation_interval: int | None = None,
) -> ConsolidationResult | None:
    """Auto-consolidate if analysis count exceeds threshold.

    Args:
        consolidation_interval: Override threshold (default: from config).

    Returns ConsolidationResult if consolidation ran, None otherwise.
    """
    if consolidation_interval is None:
        from triz_ai.config import load_config

        consolidation_interval = load_config().evolution.consolidation_interval

    count = store.get_analyses_since_consolidation()
    if count < consolidation_interval:
        return None

    result = consolidate(llm_client, store, time_limit=_AUTO_TIME_LIMIT_SECONDS)
    store.reset_analysis_count()
    return result


def consolidate(
    llm_client: LLMClient,
    store: PatentRepository,
    retention_days: int | None = None,
    min_observations: int = 3,
    source_confidence_weight: float | None = None,
    time_limit: float | None = None,
) -> ConsolidationResult:
    """Consolidate search observations into matrix observations and candidates.

    Steps:
    1. Load unconsolidated observations
    2. Group by (improving_param, worsening_param)
    3. LLM validates principle assignments per group
    4. Record matrix observations (with source confidence discount)
    5. Cluster low-confidence observations for candidate discovery
    6. Mark consolidated and prune

    Observations that could not be validated stay unconsolidated for the next run.
    An outage stops the run, and so does `time_limit` (seconds) between validation calls.
    """
    from triz_ai.config import load_config
    from triz_ai.llm.client import ProviderUnavailableError

    deadline = None if time_limit is None else time.monotonic() + time_limit

    config = load_config()
    if retention_days is None:
        retention_days = config.evolution.retention_days
    if source_confidence_weight is None:
        source_confidence_weight = config.evolution.source_confidence_weight

    observations = store.get_unconsolidated_observations()
    if not observations:
        return ConsolidationResult()

    # Group by contradiction pair
    groups: dict[tuple[int | None, int | None], list[SearchObservation]] = {}
    for obs in observations:
        key = (obs.improving_param, obs.worsening_param)
        if key not in groups:
            groups[key] = []
        groups[key].append(obs)

    matrix_obs_added = 0
    all_low_confidence: list[SearchObservation] = []
    kept: list[SearchObservation] = []  # for the next run
    stopped: str | None = None

    for (improving, worsening), group_obs in groups.items():
        # Skip non-contradiction groups for matrix recording
        if improving is None or worsening is None:
            all_low_confidence.extend(group_obs)
            continue

        # Collect principle IDs from all observations in this group
        principle_set: set[int] = set()
        for obs in group_obs:
            principle_set.update(obs.principle_ids)
        if is_classic(improving, worsening):
            # Pages saved up to 0.22.2 carry the principles of a wrong matrix
            principle_set = set(lookup_with_observations(improving, worsening, store))

        if not principle_set:
            all_low_confidence.extend(group_obs)
            continue

        if stopped:
            kept.extend(group_obs)
            continue

        supported, not_validated, stopped = _validate_group(
            llm_client,
            improving,
            worsening,
            group_obs,
            principle_set,
            config.evolution.review_threshold,
            deadline,
        )
        kept.extend(not_validated)

        # Count pages, not observations: {principle ID: {page ID: confidence}}
        evidence: dict[int, dict[str, float]] = {}
        for obs in group_obs:
            for principle_id, confidence in supported.get(obs.id, {}).items():
                pages = evidence.setdefault(principle_id, {})
                page = _page_id(obs)
                pages[page] = max(pages.get(page, 0.0), confidence)

        # Record principles with enough evidence, for the pages that support them
        for principle_id, pages in evidence.items():
            if len(pages) < min_observations:
                continue
            for page, confidence in pages.items():
                store.insert_matrix_observation(
                    improving=improving,
                    worsening=worsening,
                    principle_id=principle_id,
                    patent_id=page,
                    confidence=confidence * source_confidence_weight,
                )
                matrix_obs_added += 1

        # Collect non-validated observations for candidate discovery
        not_validated_ids = {o.id for o in not_validated}
        for obs in group_obs:
            if obs.id not in supported and obs.id not in not_validated_ids:
                all_low_confidence.append(obs)

        # The rest of the group may supply the missing pages for these principles
        if not_validated:
            short = {p for p, pages in evidence.items() if len(pages) < min_observations}
            kept.extend(o for o in group_obs if short & supported.get(o.id, {}).keys())

    # Candidate principle discovery from low-confidence observations
    candidates_proposed = 0
    if stopped == "outage":
        kept.extend(all_low_confidence)
    elif len(all_low_confidence) >= min_observations:
        try:
            snippets = [f"{o.title}\n{o.snippet or ''}" for o in all_low_confidence]
            clusters = llm_client.cluster_patents(snippets)
            for cluster_indices in clusters:
                # One observation per page, so that a page cannot form a cluster alone
                by_page = {
                    _page_id(all_low_confidence[i]): i
                    for i in reversed(cluster_indices)
                    if 0 <= i < len(all_low_confidence)
                }
                members = sorted(by_page.values())
                if len(members) < min_observations:
                    continue
                cluster_texts = [snippets[i] for i in members]
                try:
                    proposal = llm_client.propose_candidate_principle(cluster_texts)
                    from triz_ai.patents.store import CandidatePrinciple

                    next_id = store.get_next_candidate_id()
                    candidate = CandidatePrinciple(
                        id=f"C{next_id}",
                        name=proposal.name,
                        description=proposal.description,
                        evidence_patent_ids=[all_low_confidence[i].id for i in members],
                        confidence=proposal.confidence,
                    )
                    store.insert_candidate_principle(candidate)
                    candidates_proposed += 1
                    logger.info(
                        "Proposed candidate principle from web observations: %s — %s",
                        candidate.id,
                        candidate.name,
                    )
                except Exception:
                    logger.warning("Failed to propose candidate for cluster, skipping")
        except ProviderUnavailableError as e:
            logger.warning("Clustering failed, keeping the web results for the next run: %s", e)
            kept.extend(all_low_confidence)
        except Exception:
            logger.warning("Clustering low-confidence observations failed, skipping")

    # Mark as consolidated and prune
    kept_ids = {o.id for o in kept}
    processed = [o.id for o in observations if o.id not in kept_ids]
    store.mark_observations_consolidated(processed)
    pruned = store.prune_observations(retention_days=retention_days)

    result = ConsolidationResult(
        observations_processed=len(processed),
        observations_kept=len(kept_ids),
        matrix_observations_added=matrix_obs_added,
        candidate_principles_proposed=candidates_proposed,
        observations_pruned=pruned,
    )
    logger.info(
        "Consolidation complete: %d processed, %d matrix obs added, "
        "%d candidates proposed, %d pruned",
        result.observations_processed,
        result.matrix_observations_added,
        result.candidate_principles_proposed,
        result.observations_pruned,
    )
    return result
