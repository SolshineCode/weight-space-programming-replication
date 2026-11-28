# NOTES
Server limits: 128 gens per model per pass; no activations in generation; no attn probs. 10 passes total.
Problem shuffles: rng=random.Random(0); gs=rng.sample(gsm,7469); ms=rng.sample(mth,7275)
Pass 1 (planned): generate original, setA = gs[:64]+ms[:64], n=1, max_tokens 32768 (diagnostic).
