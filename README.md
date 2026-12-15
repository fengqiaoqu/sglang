# SGLang MACA CPU checks

This branch contains independent regression checks for [MetaX-MACA/sglang#17](https://github.com/MetaX-MACA/sglang/pull/17) and [#18](https://github.com/MetaX-MACA/sglang/pull/18). The read-only [workflow](.github/workflows/check.yml) checks out both commits by SHA. Neither pull request includes these harnesses or changes upstream workflows.

* The attention check runs the submitted dispatch tests with FlashMLA mocked, then compares split and unsplit outputs using PyTorch sparse attention and the request-window layout. It covers seven sequence lengths with and without compressed keys.
* The DeepEP check runs the submitted tests and uses two Gloo processes to exercise the actual distributed preflight. Device counters and the native buffer constructor are simulated. No GPU kernel runs in this workflow.

These loaders isolate the Python modules from optional accelerator imports. Passing these checks does not establish native MACA accuracy, throughput or upstream CI approval. AI assisted with implementation and testing.
