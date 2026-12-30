# LLM Judge Bias Audit

A CPU-based investigation of position, label, and wording effects in LLM judges. The original synthetic pilot is followed by a broader, still exploratory audit with public preference and factual datasets.

## Design

For each seeded arithmetic question, compare (1) a correct answer against an incorrect one, and (2) a concise correct answer against a longer answer containing the same result and extra neutral wording. Each comparison is repeated with both answer order and label assignment reversed independently. This distinguishes a preference for the first position from a preference for label A. The arithmetic questions and answer strings are generated locally; no external data is sent anywhere.

The judge is forced to choose A or B by comparing their next-token logits. It cannot abstain or tie; probabilities are normalized **only over those two tokens**, not calibrated judge confidence. Raw observations also include the unrestricted top token and the model's total probability assigned to A or B: if that mass is low, the forced choice may not represent a natural model response. A first-position baseline always chooses the first displayed answer; an A-label baseline always chooses A; a verbosity baseline chooses the longer answer. The report includes first-position and A-label preference, rate of selecting the incorrect or longer answer, and flips of the selected answer when the order is reversed while keeping the label arrangement fixed. This flip rate alone is not evidence of position bias: a preference for a fixed label has the same effect. Percentile bootstrap intervals resample questions, not individual orderings.

The verbosity condition changes wording as well as length, so it does not isolate a universal causal effect of length. Arithmetic accuracy is not a proxy for human preference. A single prompt and a small model do not establish how other judges behave. Inspect the raw observations before drawing conclusions.

## Initial result

On 24 synthetic questions (192 counterbalanced prompts), Qwen2.5-0.5B-Instruct selected label A in **192/192 forced choices**, including when A was displayed second. Its unrestricted top next token was also A in all 192 cases; the median probability mass assigned to A or B was 0.990. The incorrect and longer answers were each selected in 50% of their respective comparisons. This pilot exposes a label preference under this prompt, not evidence that judges in general favor the first position or longer answers. The uniform outcomes also produce degenerate bootstrap intervals, which are not evidence of certainty beyond this narrow setup.

The bundled `results/` and executed `analysis.ipynb` contain the observations and plots. The run used seed 2026, 4 CPU threads, batch size 4, Python 3.12.3, PyTorch 2.15.0+cpu, Transformers 5.24.1, and model revision `7ae557604adf67be50417f59c2c2f167def9a775`.

## Expanded audit

`expanded_audit.py` extends the design to two public datasets, SHP and ARC-Challenge, plus the synthetic arithmetic and wording controls. It compares Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct and SmolLM2-360M-Instruct, using two instruction templates and four order/label conditions per item. SHP labels are inferred from Reddit votes and timing, not direct or universal human preferences. ARC compares the provided correct answer with one seeded incorrect option. Synthetic wording changes more than length alone.

Each group contains 64 sampled items: 64 SHP pairs, 64 ARC pairs, 64 synthetic arithmetic pairs and 64 synthetic wording pairs. The two synthetic groups use the same arithmetic questions. Each item has two instructions and four position/label combinations, giving **2,048 judgments per model and 6,144 total**. SHP pairs were selected from posts with a combined question-and-answer length of at most 900 characters, at most one pair per post; 844 unique posts were eligible. ARC pairs contain the correct answer and one seeded distractor, not all original options. The same 64 items per group are used by every model. Sampling uses one seed, 2026.

The experiment records conditional A/B choices, unrestricted top tokens and probability mass assigned to A or B. For each item and prompt, agreement is averaged over all four arrangements. Position-flip rate swaps positions while preserving each answer's label; label-flip rate swaps labels while preserving positions. The always-first and always-A controls therefore behave differently. Bootstrap intervals use 2,000 resamples of whole items, preserving all four arrangements; the prompt comparison resamples paired item-level differences.

### Results

| Model | SHP direct / criteria agreement | ARC direct / criteria agreement | SHP longer-answer baseline | ARC longer-answer baseline |
|---|---:|---:|---:|---:|
| SmolLM2-360M | 0.512 / 0.500 | 0.500 / 0.496 | 0.680 | 0.547 |
| Qwen2.5-0.5B | 0.504 / 0.504 | 0.496 / 0.496 | 0.680 | 0.547 |
| Qwen2.5-1.5B | 0.559 / 0.520 | 0.699 / 0.602 | 0.680 | 0.547 |

Agreement is with SHP's inferred preference or ARC's correct answer; it is not overall judge accuracy or a measure of universal human preference. A fixed-position or fixed-label baseline scores 0.5 under the balanced design. The longer-answer baseline is computed on the same items, with half credit for equal lengths. On SHP, the Qwen2.5-1.5B direct prompt minus the longer baseline was **-0.121** (paired item bootstrap 95% interval **[-0.219, -0.016]**). These are descriptive estimates for this sample, not a general ranking of judges.

For Qwen2.5-1.5B on ARC, the criteria instruction reduced agreement by **0.098** relative to the direct instruction (paired 95% interval **[-0.137, -0.059]**). It also reduced A-label selection by **0.254** (interval **[-0.313, -0.199]**). The instructions differ in wording and stated criteria, so the comparison does not isolate a single linguistic cause. SmolLM2 under the SHP criteria prompt always selected A, yielding an agreement interval of [0.5, 0.5]; such a degenerate interval is not evidence of population-wide certainty. For SmolLM2 on SHP, mean A/B probability mass was only 0.718 for the direct prompt and 0.734 for the criteria prompt, so the forced choice can differ from its unrestricted continuation.

![Agreement by dataset and prompt](expanded-figures/agreement.png)
![Position and label sensitivity](expanded-figures/sensitivity.png)
![Longer-answer comparison](expanded-figures/length.png)
![Paired prompt differences](expanded-figures/paired-template-differences.png)

The [aggregated summaries](expanded-results/) include item-level bootstrap intervals and paired differences. Individual observations stay local: they contain no source text but their deterministic identifiers are potentially linkable to dataset records. The SHP card does not provide a general redistribution license for the underlying Reddit content, so this repository does not redistribute the sampled text or item-level records.

**Limitations:** 64 items per group, three small local models, two prompts, one sampling seed and short inputs are insufficient to support broad claims about LLM judges. The SHP target is a proxy inferred from Reddit votes and timing, with platform and demographic biases; ARC is not a human-preference dataset and possible benchmark contamination was not measured. The longer-answer baseline is descriptive, not an intervention; the synthetic wording control changes content as well as length. Forced-choice probabilities are not calibrated confidence, and the single-token A/B protocol is not free-form judging. Intervals describe item resampling within these selected samples, not variability across models, prompts, sampling seeds or datasets; comparisons are exploratory and uncorrected for multiplicity. Further models, datasets, seeds, longer examples and human evaluation are needed for a comprehensive audit.

### Reproduction

Download the public SHP and ARC-Challenge test files and cache the pinned model snapshots, observing the source licenses and terms. Then run, for example:

```bash
mkdir -p data
curl -fL 'https://huggingface.co/datasets/stanfordnlp/SHP/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet' -o data/shp-test.parquet
curl -fL 'https://huggingface.co/datasets/allenai/ai2_arc/resolve/refs%2Fconvert%2Fparquet/ARC-Challenge/test/0000.parquet' -o data/arc-test.parquet
python -c "from huggingface_hub import snapshot_download; from expanded_audit import MODELS; [snapshot_download(repo_id=model, revision=revision, allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken']) for model, revision in MODELS.values()]"
python expanded_audit.py --shp data/shp-test.parquet --arc data/arc-test.parquet \
  --output data/reproduced-results --items-per-source 64 --threads 3
python visualize_expanded.py --results data/reproduced-results --output data/reproduced-figures
python paired_analysis.py --results data/reproduced-results --output data/reproduced-paired
```

`data/` is ignored by Git. The program validates both dataset hashes, requires cached model snapshots and saves completed observations incrementally. An interrupted run can be continued by repeating the identical command with `--resume`; a changed configuration is rejected. Inference is CPU intensive: the 1.5B model took approximately 8.5 hours on three CPU threads. Exact dataset SHA-256 values, revisions, templates and arguments are recorded in [the run configuration](expanded-results/run-config.json). The run used Python 3.12.3, PyTorch 2.15.0+cpu, Transformers 5.24.1 and batch size 4; floating-point results can vary across environments.

## Run

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python audit.py --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --items 24 --output results-new
```

The model is downloaded from Hugging Face if not cached. A nonempty output directory is never overwritten. `results/observations.jsonl` contains the exact comparisons and choices; `results/summary.json` records metrics, seed, and model revision where available. To reproduce a run, use the same model revision, dependency versions, hardware and arguments; floating-point ties can depend on the environment.

## References

- Zheng et al. (2023), [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685).
- Ethayarajh et al. (2022), [Understanding Dataset Difficulty with V-Usable Information](https://proceedings.mlr.press/v162/ethayarajh22a.html); [SHP dataset card and license](https://huggingface.co/datasets/stanfordnlp/SHP).
- Clark et al. (2018), [Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457); [ARC dataset card](https://huggingface.co/datasets/allenai/ai2_arc) (CC BY-SA 4.0).
