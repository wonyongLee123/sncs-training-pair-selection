# Training-Pair Selection Shapes Probe Recall in a Controlled Knowledge-Conflict Task

Won-Yong Lee, Geon Park, Yejin Kim, and Hye-Young Kim · Hongik University

This repository examines how the composition of training pairs affects a probe’s ability to detect retained answers when prompt order changes. The primary models are Pythia-1.4B and OLMo-2-0425-1B. The three follow-up analyses reuse the test split.

## Files

| Resource | Contents |
| --- | --- |
| [ESM_1](ESM_1/README.md) | English source, specifications, configurations, aggregate results, and [figure scripts](ESM_1/paper/figures/) |
| ESM_2_EN.zip | Separate GitHub Release asset with English follow-up analyses, saved predictions, and split and sampling records |
| [Diagnostics](ESM_1/paper/analysis/sn_diagnostics.py) | Additional analyses for Tables 3, 11, and 13 |
| [Original files](provenance/originals.zip) | Original public ESM_1 and the original versions of changed ESM_2 files |
| [Checksums](SHA256SUMS.txt) | SHA-256 hashes for this edition, its main manifest, and the separate asset |

## Quick check

Use Python 3.11 from the repository root. The following checks use only the standard library.

~~~sh
python -B verify_public.py
python -B ESM_1/verify_release.py ESM_1 --strict
~~~

The first command checks the English files, restores the original public ESM_1 in a temporary directory, and checks its preregistration. Expect 143 matches, one documented superseded registration, and nine items outside the distribution. See the [registration notes](ESM_1/README.md#1-check-the-preregistration-records-no-gpu-standard-library-only).

## Replay the English analyses

Download **ESM_2_EN.zip** from the matching release and place it beside this README. Use a fresh environment. Verify the archive before extracting it. Run the extraction command once in a clean checkout.

~~~sh
python -B verify_public.py --full
python -m zipfile -e ESM_2_EN.zip .
python -m pip install -r ESM_2/requirements-followup.txt
python -B replay_english.py
python -B ESM_1/paper/analysis/sn_diagnostics.py ESM_2_EN.zip --out diagnostics.json
~~~

The replay script regenerates the R1 name holdout, R4 sparse pool, and M name × color-presence matching analyses in a temporary workspace. It compares CSV files and tables byte for byte. Summary comparisons ignore timestamps, elapsed analysis time, and an optional null `withheld_reason` field. Compare the last command’s output with [the reference diagnostics](ESM_1/paper/analysis/sn_diagnostics.json). These checks use stored predictions. Refitting requires regenerated activations.

## Verify the original study records

The English edition translates comments, docstrings, messages, plans, and descriptive record fields. The numerical CSVs and Parquet files are unchanged. The historical hashes identify the original files, including Korean text. A translated file will fail a historical byte check. The distribution manifests cover the English files separately. The portability test fixture reads registered inputs from the original snapshot.

Use the command below to restore both original public resources to a **new** directory. It combines the snapshot with unchanged files from the release asset and verifies both original manifests. The original public packages omit submission material and author contact emails. The historical lock includes a Windows path.

~~~sh
python -B verify_public.py --full --restore work/registered
python -B work/registered/ESM_2/tools/verify_package.py --esm1 work/registered/ESM_1 --out work/check
python -B work/registered/ESM_2/tools/rerun_analysis.py --esm1 work/registered/ESM_1 --out work/replay
~~~

For ESM_1 alone, use `python -B verify_public.py --restore work/main`. Follow the [reproduction guide](ESM_1/REPRODUCIBILITY.md) from the restored ESM_1 directory for frozen evaluations. Use the portable requirements. Only load checkpoints you created and trust. Figure numbers in the scripts follow the original experiment reports.

## Citation and terms

See [CITATION.cff](CITATION.cff) for the authors and title. No software or data license is granted by this distribution. Third-party models, libraries, and materials retain their respective terms.
