"""Suite 3.1: 10,000-Page Enterprise Wiki Scale & Lifecycle Qualification Benchmark."""

from __future__ import annotations

from context_scout.evals.wiki_scale_pkg.corpus_builder import (
    HarvestedSection as HarvestedSection,
)
from context_scout.evals.wiki_scale_pkg.corpus_builder import (
    HarvestedTable as HarvestedTable,
)
from context_scout.evals.wiki_scale_pkg.corpus_builder import (
    WikiCategory as WikiCategory,
)
from context_scout.evals.wiki_scale_pkg.corpus_builder import (
    WikiPageSpec as WikiPageSpec,
)
from context_scout.evals.wiki_scale_pkg.corpus_builder import (
    WikiQueryCase as WikiQueryCase,
)
from context_scout.evals.wiki_scale_pkg.corpus_builder import (
    build_10k_wiki_corpus as build_10k_wiki_corpus,
)
from context_scout.evals.wiki_scale_pkg.corpus_builder import (
    percentile_ms as percentile_ms,
)
from context_scout.evals.wiki_scale_pkg.corpus_builder import (
    wilson_ci_95 as wilson_ci_95,
)
from context_scout.evals.wiki_scale_pkg.pg_and_baseline import (
    _cleanup_eval_domains as _cleanup_eval_domains,
)
from context_scout.evals.wiki_scale_pkg.pg_and_baseline import (
    _evaluate_head_checkpoint as _evaluate_head_checkpoint,
)
from context_scout.evals.wiki_scale_pkg.pg_and_baseline import (
    _insert_tier_into_pg as _insert_tier_into_pg,
)
from context_scout.evals.wiki_scale_pkg.pg_and_baseline import (
    _PG17ScaleDocRepository as _PG17ScaleDocRepository,
)
from context_scout.evals.wiki_scale_pkg.pg_and_baseline import (
    _run_5d85e3e_wiki_baseline as _run_5d85e3e_wiki_baseline,
)
from context_scout.evals.wiki_scale_pkg.pg_and_baseline import (
    _snapshot_non_eval_counts as _snapshot_non_eval_counts,
)
from context_scout.evals.wiki_scale_pkg.runner import (
    main as main,
)
from context_scout.evals.wiki_scale_pkg.runner import (
    run_benchmark as run_benchmark,
)

if __name__ == "__main__":
    main()
