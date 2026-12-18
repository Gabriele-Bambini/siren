# Before submission

Author tasks that the code and the draft cannot do.

1. **Declarations** (Section 7 of the manuscript): complete competing interests and funding; confirm
   the AI-assistance wording and check the target server's policy on AI disclosure.
2. **References 7 and 9** (Bates et al. 2023, *Annals of Statistics* 51(1); Jin and Candès 2023,
   *JMLR* 24(244)): volume and page numbers were not verified against a primary source. References
   1-6 and 10 were checked against PubMed; 8 is the classic Benjamini-Hochberg citation.
3. **Prior work**: the literature search was PubMed only, which does not index statistics and
   machine-learning venues. Search arXiv, bioRxiv and Google Scholar for conformal selection or
   FDR-controlled hit calling on CRISPR screens, and for prior audits of the benchmark, before
   claiming any novelty.
4. **Release metadata**: `CITATION.cff` and `.zenodo.json` keep `version: v1.0` and the v1 date.
   Set version and date when you tag a release.
5. **Affiliation and author block** in `paper/manuscript.template.md` front matter.
6. **Regenerate** after any change: `python paper/build.py`, then the PDF (pandoc to HTML, print
   with Chromium). The PDF in the repository was produced that way.
7. **Not done**: the Enformer in-silico-deletion evaluation was not repeated (needs genome and
   weights); the claim is withdrawn, not refuted.
