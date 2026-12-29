# LLM Judge Bias Audit

A reproducible CPU pilot of position and verbosity effects in an LLM-as-a-judge. This is a controlled synthetic experiment, **not** a human-preference benchmark.

## Design

For each seeded arithmetic question, compare (1) a correct answer against an incorrect one, and (2) a concise correct answer against a longer answer containing the same result and extra neutral wording. Each comparison is repeated with both answer order and label assignment reversed independently. This distinguishes a preference for the first position from a preference for label A. The arithmetic questions and answer strings are generated locally; no external data is sent anywhere.

The judge is forced to choose A or B by comparing their next-token logits. It cannot abstain or tie; probabilities are normalized **only over those two tokens**, not calibrated judge confidence. Raw observations also include the unrestricted top token and the model's total probability assigned to A or B: if that mass is low, the forced choice may not represent a natural model response. A first-position baseline always chooses the first displayed answer; an A-label baseline always chooses A; a verbosity baseline chooses the longer answer. The report includes first-position and A-label preference, rate of selecting the incorrect or longer answer, and flips of the selected answer when the order is reversed while keeping the label arrangement fixed. This flip rate alone is not evidence of position bias: a preference for a fixed label has the same effect. Percentile bootstrap intervals resample questions, not individual orderings.

The verbosity condition changes wording as well as length, so it does not isolate a universal causal effect of length. Arithmetic accuracy is not a proxy for human preference. A single prompt and a small model do not establish how other judges behave. Inspect the raw observations before drawing conclusions.

## Initial result

On 24 synthetic questions (192 counterbalanced prompts), Qwen2.5-0.5B-Instruct selected label A in **192/192 forced choices**, including when A was displayed second. Its unrestricted top next token was also A in all 192 cases; the median probability mass assigned to A or B was 0.990. The incorrect and longer answers were each selected in 50% of their respective comparisons. This pilot exposes a label preference under this prompt, not evidence that judges in general favor the first position or longer answers. The uniform outcomes also produce degenerate bootstrap intervals, which are not evidence of certainty beyond this narrow setup.

The bundled `results/` and executed `analysis.ipynb` contain the observations and plots. The run used seed 2026, 4 CPU threads, batch size 4, Python 3.12.3, PyTorch 2.15.0+cpu, Transformers 5.24.1, and model revision `7ae557604adf67be50417f59c2c2f167def9a775`.

## Run

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python audit.py --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --items 24 --output results-new
```

The model is downloaded from Hugging Face if not cached. A nonempty output directory is never overwritten. `results/observations.jsonl` contains the exact comparisons and choices; `results/summary.json` records metrics, seed, and model revision where available. To reproduce a run, use the same model revision, dependency versions, hardware and arguments; floating-point ties can depend on the environment.

## Reference

Zheng et al. (2023), [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685).
