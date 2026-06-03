---
name: paperclip
description: Search and read full-text biomedical papers from PubMed Central, bioRxiv, medRxiv, and arXiv, FDA/regulatory documents, and clinical trials using the paperclip CLI.
---

# Paperclip

A virtual filesystem of full-text biomedical papers from PubMed Central, bioRxiv, medRxiv, and arXiv, plus FDA/regulatory documents and clinical trials.

Treat it like a mounted drive. Papers live at `/papers/<id>/` â use standard bash patterns to navigate, read, search, and extract.
## Virtual Filesystem Layout

```
/papers/          3.4M+ papers (PMC, bioRxiv, medRxiv, arXiv)
/fda/             217K+ FDA regulatory documents (US FDA, Japan PMDA, EU EPAR)
/trials/          110K+ clinical trial protocols and regulatory reviews
```

All document types follow the same layout: `meta.json`, `content.lines`, `sections/`, `figures/`.
IDs: `fda_` (FDA docs), `tri_` (trial docs), `PMC` (papers), `bio_`/`med_`/`arx_` (preprints).

## Paper Layout

`/papers/<id>/`: `meta.json` (metadata), `content.lines` (full text, line-numbered), `sections/` (named files), `figures/`, `supplements/`.

IDs: `PMC` (PubMed Central), `bio_` (bioRxiv), `med_` (medRxiv), `arx_` (arXiv).
`/.gxl/` is writable scratch. `/papers/` is read-only.

## Workflow

Default to `map` for multi-paper questions â it reads each paper via a lightweight model. After map, synthesize the results directly in your response.

1. **Find**: `search -s SOURCE "topic"` â present results
2. **One paper**: `head`/`grep`/`scan` on `/papers/<id>/`
3. **Many papers**: `search -s SOURCE -n 10 "topic"` â `map --from ID "q"` â synthesize in your response
4. **Stats**: `sql "SELECT ..."`

## CRITICAL: `-s` flag is REQUIRED on every search

**Every `search` command MUST include `-s <source>`.** The CLI will reject searches without it.

| User asks about... | You MUST search with |
|---|---|
| Biomedical research papers (default) | `search -s pmc "query"` |
| Preprints | `search -s biorxiv "query"` or `-s medrxiv` or `-s arxiv` |
| Broader abstract-only corpus | `search -s abstracts "query"` |
| FDA, drug approval, NDA, BLA, regulatory review | `search -s fda "query"` |
| Clinical trials, NCT, study protocol, Phase 1/2/3 | `search -s trials "query"` |
| PMDA, EMA, EPAR, Japan/EU regulatory | `search -s trials -T pmda "query"` or `-T epar` |

**For general biomedical questions, use `-s pmc`** as the default. For comprehensive searches, run multiple:
```
search -s pmc "topic" -n 10
search -s biorxiv "topic" -n 10
```

If the question spans domains, run **both** targeted searches:
```
search -s fda "drug name" -n 10      # FDA regulatory docs
search -s trials "drug name" -n 10   # clinical trial protocols
```

## Path Routing by Document Type

**Paths MUST match the document type. Using the wrong root path will fail.**

| Document type | Root path | Example |
|--------------|-----------|---------|
| Papers (PMC, bioRxiv, medRxiv, arXiv) | `/papers/` | `/papers/bio_dca47d15/content.lines` |
| FDA regulatory documents | `/fda/` | `/fda/fda_585eacf455e8/content.lines` |
| Clinical trials | `/trials/` | `/trials/tri_1159d009c7c5/content.lines` |

**NEVER use `/papers/` for FDA, trials, or patent documents.** An `fda_` ID goes under `/fda/`, a `tri_` ID goes under `/trials/`.

## Examples

```
search "CRISPR base editing delivery"
head -40 /papers/bio_dca47d15/content.lines
cat /papers/bio_dca47d15/meta.json
grep -i "off-target" /papers/bio_dca47d15/content.lines
scan /papers/bio_dca47d15/content.lines "CRISPR" "off-target"

# FDA documents use /fda/ NOT /papers/
search "pembrolizumab" -s fda
cat /fda/fda_585eacf455e8/meta.json
grep "efficacy" /fda/fda_585eacf455e8/content.lines

# Trials use /trials/ NOT /papers/
cat /trials/tri_1159d009c7c5/meta.json
```

Use `head -N`, section files, or `grep`/`scan` over `cat` on full `content.lines`.
Pipes: `bash 'search -s pmc "protein design" | grep -i "diffusion"'`.

## Sources

**`-s` is required on every `search` command.** Use `-s pmc` for general biomedical papers.
- `-s abstracts` for broader abstract-only corpus (no full text).
- `-s fda` for regulatory documents (defaults to US FDA). Narrow with `-s fda/jp` (PMDA), `-s fda/eu` (EMA).
- `-s trials` for all clinical trial registries. Narrow with `-s trials/us`, `-s trials/cn`, `-s trials/jp`, `-s trials/eu`.

**Source selection rule:** When the user specifies a domain or literature type (e.g. "trials", "regulatory", "FDA", "clinical"), always use the corresponding `-s` flag rather than running an unscoped search across all sources. Run parallel targeted searches when multiple specific sources are needed. Only omit `-s` for genuinely exploratory queries with no domain signal.

Use specific query terms to avoid false positives (e.g. `"GLP-1 receptor agonist"` not `"GLP-1"` which matches "Good Laboratory Practice" in regulatory docs).

## Citations

Cite **[1]**, **[2]** inline. End with:

```
--------
REFERENCES
[1] Authors. "Title." *Journal* vol, pages (year). doi:XX
    https://citations.gxl.ai/papers/<doc_id>#L<n>
```

Never expose doc_id in prose. Cite every factual claim.

# Commands

Run `<cmd> --help` for full usage on any command.

## Search & Discovery

| Command | Description |
|---------|-------------|
| `paperclip search -s SOURCE QUERY` | Semantic + keyword search. `-s` is **required**. Key opts: `-n`, `-e`, `--since`, `--sort`, `--author`, `--journal`, `--year` |
| `paperclip searches "q1" "q2"` | Run multiple searches in parallel |
| `paperclip grep PATTERN PATH` | Regex search across corpus or within a paper |
| `paperclip lookup FIELD VALUE` | Find by metadata: doi, author, title, pmc, pmid, journal |
| `paperclip sql "SELECT ..."` | SQL on `documents` table (200-row limit) |

## Reading & Analysis

| Command | Description |
|---------|-------------|
| `paperclip cat`, `head`, `tail`, `ls` | Read files, list directories |
| `paperclip scan FILE "p1" "p2"` | Multi-pattern search in a file |
| `paperclip ask-image PATH "q"` | Analyze figure with vision. `--fn describe` / `--fn extract-data` |
| `paperclip map --from ID "q"` | LLM reader across search results â answers per paper |
| `paperclip results [ID]` | View saved search/map results. `--list` to see all, `--save FILE` to export |

## Text Processing

`sed`, `awk`, `sort`, `cut`, `tr`, `jq` â standard tools, pipes via `bash '...'`.

## Regulatory & Clinical Trials

Browse and search regulatory documents and clinical trials using virtual directory paths:

```
ls /fda                              # List regional sub-directories
ls /fda/us                           # List US FDA documents (top 20 + total count)
ls /trials                           # List regional sub-directories (alias: /clinicaltrials)
cat /fda/fda_XXXX/meta.json           # Read FDA document metadata
cat /trials/tri_XXXX/meta.json
head -40 /trials/tri_XXXX/content.lines
grep "efficacy" /fda/fda_XXXX/content.lines
search "pembrolizumab" -s fda       # Search FDA docs
search "breast cancer" -s trials  # Search trial protocols
```

| Source | Content | IDs |
|--------|---------|-----|
| `-s fda` | US FDA reviews, Japan PMDA, EU EPAR (217K docs) | `fda_XXXXXXXXXXXX` |
| `-s trials` | ClinicalTrials.gov protocols, PMDA, EPAR reviews (110K docs) | `tri_XXXXXXXXXXXX` |
| `-T pmda` | Japan PMDA only | `tri_*` |
| `-T epar` | EU EPAR only | `tri_*` |

Search across sources with `-s` flags:

| Command | Description |
|---------|-------------|
| `paperclip search -s fda Q` | Search FDA regulatory documents |
| `paperclip search -s fda/jp Q` | Search Japan PMDA reviews |
| `paperclip search -s trials Q` | Search all clinical trials |
| `paperclip search -s trials/us Q` | Search ClinicalTrials.gov only |

## Configuration

`config`, `login`/`logout`, `install`/`setup`, `update`/`uninstall` â settings, auth, IDE skills.

## Map Query Tips

- Be specific about what to extract. Bad: "Summarize this paper." Good: "What delivery vector was used, what cell type was targeted, and what transfection efficiency was reported?"
- When extracting data, enumerate every field you want in the query.
- Specify which section to focus on when relevant (e.g., "From the Methods section, extract...").
- Keep search results to **3â10 papers** for fast execution (`-n 5` or `-n 10`).
- After map, synthesize results directly in your response. Use `results ID` to retrieve map output if needed.

## Recommended Workflows

### Finding papers or trials
```
search "your topic"
```
Present the results. Done. Do not read into individual papers unless asked.

### Answering a question about one paper
```
lookup doi 10.1101/...
cat /papers/<id>/meta.json
grep -i "keyword" /papers/<id>/content.lines
```

### Answering a question across multiple papers
```
search -s pmc "topic" -n 10
map --from s_xxx "Specific question with enumerated fields to extract"
```
Synthesize the map results into your answer. Use `results m_xxx` to re-read map output if needed. Do not read individual papers after map unless you need specific details.

### Extracting structured data from papers
```
search -s pmc "topic" -n 5
map --from s_xxx "From the Methods section: what model architecture was used, what dataset size, what training time, and what benchmark score was reported?"
results m_xxx --save /.gxl/extracted.txt
```
Synthesize the results into a table or structured answer.

### Deep dive with targeted grep
After `map`, if you need specific details from individual papers:
```
grep -i "keyword1\|keyword2" /papers/<id>/content.lines
scan /papers/<id>/content.lines "pattern1" "pattern2" "pattern3"
```

### Regulatory research
```
# Find FDA approval documents for a drug
search "pembrolizumab" -s fda
cat /fda/fda_XXXX/meta.json

# Compare regulatory filings across regions
search "semaglutide" -s fda
search "semaglutide" -s trials -T pmda

# Find clinical trials for a condition
search "breast cancer HER2" -s trials
cat /trials/tri_XXXX/meta.json
head -40 /trials/tri_XXXX/content.lines
```

### Corpus-level statistics
```
sql "SELECT pub_year, COUNT(*) FROM documents WHERE title ILIKE '%CRISPR%' GROUP BY pub_year ORDER BY pub_year"
```

## Citation URL Format

Each reference must include a `citations.gxl.ai` link:

```
https://citations.gxl.ai/papers/<doc_id>#L<n1>,L<n2>
https://citations.gxl.ai/fda/<doc_id>#L<n1>,L<n2>
https://citations.gxl.ai/trials/<doc_id>#L<n1>,L<n2>
```

- Use the path matching the document's VFS root (`/papers/`, `/fda/`, `/trials/`).
- `<doc_id>` = directory name under that root (e.g. `PMC10791696`, `bio_214f7ec77685`, `NDA213137`, `NCT03928938`).
- Line numbers from `L<n>` prefixes in `content.lines`.
- Single: `#L45` â range: `#L45-L52` â multiple: `#L45,L120,L210`.
- Nature style for journals. "bioRxiv/medRxiv (year)" for preprints.
- Get author names, title, DOI from `meta.json`.
- Number references in the order they first appear.

## Search Examples

```
search -s pmc "CRISPR delivery nanoparticle"
search -s pmc "protein design" -n 50
search -s pmc "mRNA vaccine"
search -s biorxiv "single cell"
search -s arxiv "transformer protein"
search -s abstracts "drug discovery"
search -s fda "pembrolizumab"
search -s trials -T pmda "semaglutide"
search -s trials "breast cancer HER2"
search -s trials "phase 3 NSCLC"
search -s pmc -e "genome-wide association study"
search -s pmc "AlphaFold" --since 30d
search -s pmc "cancer" --journal "Cell" --year 2024
search -s pmc --all "protein folding"
```

Key options: `-n/--limit`, `-s/--source`, `-e/--exact`, `--since`, `--sort [relevance|date]`,
`--author`, `--journal`, `--year`, `--category`, `-m/--mode [any|all]`, `--ranking [hybrid|bm25|vector]`.

## Lookup Examples

```
lookup doi 10.1101/2024.01.15.575613
lookup pmc PMC7194329
lookup pmid 32943797
lookup arxiv 2403.03507
lookup author "James Zou" -n 10
lookup title "CRISPR base editing"
lookup journal "Nature Medicine"
```

Fields: doi, author, title, abstract, source, date, pmc, pmid, arxiv, journal,
publisher, type, keywords, category, license, year, volume, issue, issn.

## Region-Scoped Search Examples

```
search "pembrolizumab" /fda/us
search "cancer" /fda/jp
search "diabetes" /fda/eu
search "breast cancer" -s trials
search "pembrolizumab" -s fda
search "trastuzumab" -s trials -T pmda
search "nivolumab" -s trials -T epar
```

## SQL Details

```
sql "SELECT source, COUNT(*) FROM documents GROUP BY source"
sql "SELECT title, doi, source FROM documents WHERE authors ILIKE '%Doudna%' LIMIT 5"
```

Columns: `id`, `title`, `doi`, `authors`, `source`, `abstract_text`, `pub_date`,
`journal_title`, `article_type`, `pmid`, `keywords`, `categories`, `pub_year`, `created_at`.

Only `SELECT` on the `documents` table. 15s timeout, 200-row limit. Use `--source pmc|biorxiv` to filter.

## Map Examples

```
search "protein design" -n 10
map --from s_14bebc10 "What methods were used for protein design?"
results m_ec2c9cc9
results m_ec2c9cc9 --save /.gxl/map_output.txt
```

After map, synthesize results directly in your response. Use `results ID` to view or `results ID --save FILE` to export.

## Ask-Image Examples

```
ls /papers/<id>/figures/
ask-image /papers/<id>/figures/<filename> "What does this figure show?"
ask-image /papers/<id>/figures/<filename> --fn describe
ask-image /papers/<id>/figures/<filename> --fn extract-data
```

## Sandbox Environment

Commands run in a sandboxed virtual shell (vsh).

**Allowed**: `cd`, `ls`, `cat`, `head`, `tail`, `grep`, `sed`, `awk`, `sort`, `cut`, `tr`, `jq`, `search`, `scan`, and more.
**Blocked**: `rm`, `curl`, `wget`, `ssh`, `sudo`, etc.
**Not supported**: Shell loops (`for`/`while`) and `xargs` â use pipes or multiple tool calls.

### Writable scratch: `/.gxl/`

Redirect output with `> /.gxl/file.txt` or `>> /.gxl/file.txt`. This maps to a `.gxl/` folder in the user's current working directory â files persist and are directly accessible on their machine.

```
grep -i "IC50" /papers/<id>/content.lines > /.gxl/ic50_hits.txt
awk -F, "NR==1 || \$3>100" /papers/<id>/supplements/data.csv > /.gxl/filtered.csv
ls /.gxl/
```

## Saving Files Locally

Any paper file can be saved to the local machine by redirecting `cat` with `>`. Binary assets (figures, images) stream as raw bytes; text files as text.

```
cat /papers/PMC10791696/meta.json > meta.json
cat /papers/PMC11576387/figures/fx1.jpg > fx1.jpg
cat /papers/PMC10791696/supplements/source_data.csv > data.csv
```

## Supplements (CSV / Excel)

Supplementary materials live under `supplements/` for many PMC papers. Process with `sed`/`awk`, write to `/.gxl/`, or save raw files locally with `cat > file`.

```
ls /papers/<id>/supplements/
head -5 /papers/<id>/supplements/source_data.csv
cat /papers/<id>/supplements/source_data.csv > source_data.csv
```

## Tips

- Prefer `head -N`, section files, or `grep`/`scan` â avoid `cat` on full `content.lines`.
- Use `> file.txt` after any command to save output locally.
- Use `bash '...'` for pipes or redirection to `/.gxl/`.
- `map` runs an LLM reader per paper â limit inputs with `-n 5` on search.
- After `map`, synthesize results directly. Use `results ID` to retrieve output, `results ID --save FILE` to export.
- Run `paperclip <command> --help` for full usage on any command.
