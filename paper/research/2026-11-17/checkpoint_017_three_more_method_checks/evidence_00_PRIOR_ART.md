# Prior-art check: speculative vocabulary work

Checked public sources on 2026-11-16 and 2026-11-17. This is a scoped review, not a claim of
priority. The candidate's novelty remains **unverified**. The experiments must
establish usefulness independently of whether the technique is publishable.

## What the candidate tests

ASI already computes several speculative positions with register kernels that
share quantized-weight unpacking. This experiment pre-scores the draft token at
each predicting position, then streams the target vocabulary. A score that
outranks a draft is a contradiction. The remaining work on positions strictly
after that contradiction is unnecessary and can be cancelled. The anchor and
every position needed to select the accepted prefix retain full-vocabulary
scores. This does not reduce the target vocabulary or alter draft acceptance.

## Sources and overlap

| Source examined | Existing contribution | Relationship to this experiment |
| --- | --- | --- |
| [FR-Spec, arXiv:2502.14856v1](https://arxiv.org/html/2502.14856v1), abstract and §§1–3, limitations | Restricts the **draft** LM head to frequent tokens; the target verification keeps the full vocabulary. Requires no retraining of its vocabulary selection. | Vocabulary/head bottlenecks and training-free head optimization are established. Our earlier suggestion that FR-Spec must corrupt final output by pruning tokens was incorrect: draft pruning and target pruning have different correctness requirements. |
| [SpecExec, arXiv:2406.02532v2](https://arxiv.org/html/2406.02532v2), abstract, §§1–3 and implementation description | Builds and verifies continuation trees, treating verified distributions as a cache; targets consumer GPU inference with offloaded weights. | Batched verification, cache interpretation and amortizing weight movement are prior art. Its large offloaded GPU batches do not establish the same cost ratios on a two-core CPU. |
| [EVICT, arXiv:2605.00342v2](https://arxiv.org/html/2605.00342v2), abstract and §3 | Prunes a draft tree **before target verification** using estimated benefit and profiled verification cost. Preserves the target distribution. | Verification pruning and cost-aware draft length are established. This candidate instead cancels later LM-head positions after an exact target-score contradiction, after the model body has already run. The difference alone does not establish novelty. |
| [Weights That Stay, arXiv:2611.00506v1](https://arxiv.org/html/2611.00506v1), abstract and §§1–4 | Keeps vocabulary projection shards resident across a serial **draft-head** walk on H100/B200. Its target verification remains unchanged. | Reusing head weights across speculative vectors/steps is established. This experiment changes CPU target-head work; it does not implement GPU residency. |
| [SpecVocab, arXiv:2602.13836v2](https://arxiv.org/abs/2602.13836v2), metadata/abstract only | Selects a draft vocabulary per decoding step. | Dynamic vocabulary selection is established. Full methods/code review is still needed. |
| [NanoSpec, arXiv:2605.26444v2](https://arxiv.org/abs/2605.26444v2), metadata/abstract only | Builds small context-aware draft vocabularies without auxiliary trained parameters; optimizes GPU gathering/state management. | Training-free context-aware vocabularies are established. Full methods/code review is still needed. |
| [Pinned llama.cpp](https://github.com/ggml-org/llama.cpp/tree/d998c676ff463b1b8ad94ad7c0b905e281422fad), recurrent memory and speculative code | Supports Qwen3.5 recurrent rollback and several n-gram draft modes. | Hybrid speculation and training-free lookup are not unique to ASI. A tuned lookup-enabled upstream comparison is still required. |
| [D-Cut, arXiv:2607.14647v1](https://arxiv.org/html/2607.14647v1), abstract and §3 | Uses draft confidence and runtime cost to pack retained draft prefixes before target verification. | Runtime-aware verification depth is established. The inspected method selects the target input batch in advance; E01 cancels later head arithmetic after an actual target-score contradiction. |
| [Hybrid Verified Decoding, arXiv:2606.01019v1](https://arxiv.org/html/2606.01019v1), abstract and §3 | Trains an accepted-length predictor to choose a cache draft or a model-based drafter before standard target verification. | Payoff-aware cache drafting is established. Its predictor is learned; E01 uses no payoff model and acts inside the target vocabulary calculation. |
| [Hybrid Spark, arXiv:2611.05611v1](https://arxiv.org/html/2611.05611v1), abstract and §4 | Calibrates n-gram acceptance estimates offline, selects one model-based/model-free chain and allocates a profiled verification budget. | Combining n-grams with another drafter and adaptive verification is established. Generic adaptive drafting cannot be claimed as new ASI work. |
| [Phrase-Level Speculative Decoding, arXiv:2611.12464v1](https://arxiv.org/html/2611.12464v1), abstract and §4 | Trains an additional MLP head to propose phrase-vocabulary entries, expands them into target tokens and verifies against a frozen target. | A frozen target does not make its drafter training-free. Phrase prediction and multilingual draft vocabularies are related directions, not novelty evidence for E01. |
| [Block Verification, arXiv:2403.10444v3](https://arxiv.org/html/2403.10444v3), Algorithm 2, §4 and “The effect of temperature” | Coordinates stochastic acceptance across a block while preserving the target distribution. | Joint verification is established. The paper explicitly says that at temperature zero it degenerates to token verification and provides no additional speedup. It does not justify expecting a greedy CPU speed gain from changing the acceptance rule. |
| [Sparse Computation in Verification, arXiv:2512.21911v1](https://arxiv.org/html/2512.21911v1), §§3–4 | Sparsifies attention, FFN and expert execution, and reuses retrieved blocks across draft positions/layers. | Training-free sparse verification is established. The inspected paper explicitly discusses approximation errors and efficiency–accuracy tradeoffs. E01 retains the target body and cancels only unused head outputs after an exact contradiction. |
| [Learning to Screen, arXiv:1810.12406v1](https://arxiv.org/html/1810.12406v1), §§2–3 | Trains a screening model for a smaller candidate vocabulary; reviews hashing, PCA trees and graph-based maximum inner-product search. | Fast head screening and database indexing are older work, including mobile inference. “Exact softmax” within a selected subset is not an exact full-vocabulary guarantee; its reported top-1 precision is below 100%. A future index-based ASI variant would need independent bounds or full scoring before deciding the actual answer. |

EVICT explicitly says it truncates “before target verification” and depicts
verification of the retained ancestor-closed prefix. FR-Spec explicitly says it
restricts drafting “while retaining the full vocabulary for verification.”
Weights That Stay says “backbone execution and target verification remain
unchanged.” These are scope distinctions, not endorsements of their reported
speedups. Published speedup numbers have not been reproduced here.

The four added primary sources and retrieval hashes are preserved in
[the source record](../../../paper/research/source_reviews/2026-11-17/verification_sources.json).
Their inspected method sections describe decisions before target verification;
they do not establish priority for exact cancellation inside a streamed CPU
head. E02's prepared rival-row probes use the same exact rejection rule as E01.
Neither variant has an established novelty or speed-win claim.

The later three primary method pages, extracted text and retrieval hashes are
preserved in [the additional method record](../../../paper/research/source_reviews/2026-11-17/exact_rejection_methods.json).
In particular, Block Verification states: “for temperature of 0, which
corresponds to greedy decoding, our algorithm degenerates to token verification
and doesn’t provide additional speedups.” The sparse-verification paper states
that its techniques introduce “distinct approximation errors.” These quotations
help distinguish applicable mechanisms; they are not independent reproductions
of the papers' numerical results.

Three additional arXiv metadata queries returned 7, 7 and 4 entries. Their exact
queries, abstracts and retrieval hashes are saved in
[the metadata search record](../../../paper/research/source_reviews/2026-11-17/early_rejection_metadata.json).
Some entries overlap, and the finite query results do not prove absence of
earlier exact output-cancellation work. Learning to Screen also points to older
maximum inner-product search literature which remains relevant to any future
certified cheaper-head experiment.

The arXiv metadata search used:

`all:"speculative decoding" AND (all:"early rejection" OR all:"vocabulary" OR all:"verification")`

It returned 35 entries sorted by relevance, including D-Cut, DScale, sparse
verification, block verification, and learned/relaxed verifiers. This finite
search cannot establish absence of earlier work. Relaxing verification or using
an unverified confidence margin is outside this experiment's exact-output goal.

## Retrieval fingerprints

| Retrieved source | SHA-256 |
| --- | --- |
| FR-Spec HTML | `51ed268ffc872bc19196711ce75b00ae05581326f0f70998e021e109786d51d9` |
| SpecExec HTML | `82549b87c32d12a07b8720bcb9ebfb88010eaf051799e9b7bae0c4d9739db151` |
| EVICT HTML | `c9bc23c6983ba534193ba3c9f619a84666cdf3fff7d4fb420040b48135751915` |
| Weights That Stay HTML | `e3d405b7119dec3a5ebafb41a28ddd227cc27256dbd136e5bb0a66a5d4ccb620` |
| arXiv search XML | `e5f91e93eda79cf438393db900311ffdc4519582706044d56b275b2249a69027` |

The local downloads are under `/tmp/lila_*`; the links and fingerprints allow
the reviewed versions to be identified without adding entire papers to the repo.

## Remaining novelty checks

- Search other indexes and inspect relevant implementation code, especially
  exact early rejection during vocabulary projection.
- Check arbitrary chain/tree cancellation and general exact matrix-output
  pruning techniques; a CPU implementation may reuse an established principle.
- Compare measured costs with upstream recurrent rollback and lookup decoding.
- Reproduce on another architecture/model and another chip before claiming a
  general systems contribution.
