"""Read saved reports and compare test findings column-wise; no model inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from Data.targets import TARGETS

PROJECT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT / "runs/test_comparison"


def build_comparison(output_dir=DEFAULT_OUTPUT):
    sources = [
        ("real_trained_synthetic_test", "Real-trained / synth-test", "final_test", "proposed", "Real CXR + ECG + labs", "Synthesized CXR + ECG + labs", 3, "Requested"),
        ("synthetic_cxr_only", "Synth CXR only", "synthetic_test_shared/cxr_only/version_1", "cxr_only", "Synthesized CXR only", "Synthesized CXR only", 1, "Requested"),
        ("synthetic_concat", "Synth concat", "synthetic_test_shared/concat/version_0", "concat", "Synthesized CXR + ECG + labs", "Synthesized CXR + ECG + labs", 1, "Requested"),
        ("synthetic_weighted_70_30", "Synth weighted 70/30", "synthetic_test_shared/weighted_70_30/version_0", "weighted_70_30", "Synthesized CXR + ECG + labs", "Synthesized CXR + ECG + labs", 1, "Requested"),
        ("ecg_labs_baseline", "ECG+labs baseline", "final_test", "baseline", "ECG + labs", "ECG + labs", 0, "Context"),
        ("real_cxr_reference", "Real CXR reference", "final_test", "reference", "Real CXR + ECG + labs", "Real CXR + ECG + labs", 0, "Context"),
    ]
    ap, roc = pd.DataFrame(index=TARGETS), pd.DataFrame(index=TARGETS)
    summaries, provenance, detail = [], [], []
    reference_ids = reference_labels = reference_mask = None
    counts = None
    for key, label, folder, condition, train, test, samples, role in sources:
        root = PROJECT / "runs" / folder
        frame = pd.read_csv(root / "test_per_finding.csv")
        frame = frame.loc[frame.condition.eq(condition)].set_index("finding").reindex(TARGETS)
        if frame.AP.isna().any() or frame.index.has_duplicates:
            raise ValueError(f"Missing/duplicate findings: {key}")
        summary = pd.read_csv(root / "test_summary.csv").set_index("condition").loc[condition]
        current_counts = pd.read_csv(root / "test_label_counts.csv").set_index("finding").reindex(TARGETS)
        if counts is None:
            counts = current_counts
        else:
            pd.testing.assert_frame_equal(counts, current_counts)
        if not np.array_equal(frame[["positive", "negative"]].to_numpy(), current_counts[["positive", "negative"]].to_numpy()):
            raise ValueError("Report label counts differ.")
        prediction = torch.load(root / "test_results.pt", map_location="cpu", weights_only=False)
        ids = prediction["hadm_ids"]
        labels, mask = prediction["labels"], prediction["label_mask"]
        if reference_ids is None:
            reference_ids, reference_labels, reference_mask = ids, labels, mask
        else:
            for a, b in ((ids, reference_ids), (labels, reference_labels), (mask, reference_mask)):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        ap[label], roc[label] = frame.AP, frame.AUROC
        for metric, values in (("AP", frame.AP), ("AUROC", frame.AUROC)):
            if not np.isclose(values.mean(), summary["macro_" + metric], atol=1e-7):
                raise ValueError("Per-finding mean and reported macro differ.")
            if values.notna().sum() != int(summary["findings_in_" + metric]):
                raise ValueError("Metric eligibility count differs.")
        summaries.append(dict(method=key, label=label, role=role, admissions=int(summary.admissions),
                              macro_AP=float(summary.macro_AP), macro_AUROC=float(summary.macro_AUROC),
                              findings_in_AP=int(summary.findings_in_AP), findings_in_AUROC=int(summary.findings_in_AUROC),
                              generated_samples=samples, training_inputs=train, test_inputs=test))
        provenance.append(dict(method=key, label=label, source_summary=str((root/'test_summary.csv').relative_to(PROJECT)),
                               source_findings=str((root/'test_per_finding.csv').relative_to(PROJECT)), condition=condition))
        detail.append(frame.reset_index().assign(method=key, method_label=label))
    counts["AP_eligible"] = counts.positive > 0
    counts["AUROC_eligible"] = (counts.positive > 0) & (counts.negative > 0)
    assert (counts[["positive", "negative", "uncertain", "unreported"]].sum(axis=1) == len(reference_ids)).all()
    assert roc.notna().all(axis=1).equals(counts.AUROC_eligible)
    overview = pd.DataFrame(summaries).set_index("method")
    for item in summaries:
        label, key = item["label"], item["method"]
        overview.loc[key, "macro_AP_on_AUROC_eligible_findings"] = ap.loc[counts.AUROC_eligible, label].mean()
    columnwise = overview.set_index("label")[["admissions", "generated_samples", "macro_AP", "macro_AUROC", "findings_in_AP", "findings_in_AUROC", "macro_AP_on_AUROC_eligible_findings"]].T
    ap.index.name = roc.index.name = counts.index.name = "finding"
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    exports = {"test_summary_by_method.csv": overview, "test_summary_columnwise.csv": columnwise,
               "test_AP_14_findings.csv": ap, "test_AUROC_14_findings.csv": roc,
               "test_AUROC_11_eligible_findings.csv": roc.loc[counts.AUROC_eligible],
               "test_label_counts.csv": counts}
    for name, frame in exports.items():
        frame.to_csv(output / name)
    pd.concat(detail, ignore_index=True).to_csv(output / "all_test_records.csv", index=False)
    pd.DataFrame(provenance).to_csv(output / "sources.csv", index=False)
    notes = [
        "All six columns use the same 464 test admissions, target order, labels and masks (verified from saved prediction tensors).",
        "The first four columns are the requested models. ECG+labs baseline and real-CXR reference are context columns.",
        "Real-trained / synth-test means training the fusion head on real CXR then substituting generated CXR at test, not testing on real CXR.",
        "Real CXR reference uses the same real-trained head with real CXR at test.",
        "Earlier real-trained synthetic-input test averaged three generated samples; the three synthetic-trained tests share one identical single-sample cache. This sampling difference prevents a strictly controlled training-only comparison.",
        "Macro AP averages 14 defined findings. Macro AUROC averages 11 findings with known positives and known negatives. Undefined AUROC stays blank/NaN, never zero.",
        "Fracture, No Finding and Pleural Other have no known negatives in test, so AUROC is undefined. Their all-positive AP is approximately 1 and does not show negative-versus-positive discrimination.",
        "AP over the 11 AUROC-eligible findings is an additional derived summary, separately labelled; it does not replace the reported macro AP over 14 findings.",
        "These are saved test results only; no training, regeneration or model selection was performed.",
    ]
    payload = dict(methods=summaries, ap=ap.reset_index().replace({np.nan:None}).to_dict("records"),
                   auroc=roc.reset_index().replace({np.nan:None}).to_dict("records"),
                   counts=counts.reset_index().to_dict("records"), sources=provenance, notes=notes,
                   ap11=overview["macro_AP_on_AUROC_eligible_findings"].to_dict())
    (output / "comparison_data.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    (output / "comparison_notes.txt").write_text("\n\n".join(notes)+"\n")
    print(overview[["label", "macro_AP", "macro_AUROC"]].to_string(index=False))
    print("Verified matching admissions and labels:", len(reference_ids))
    print("Saved:", output.resolve())
    return overview, columnwise, ap, roc, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    build_comparison(parser.parse_args().output_dir)
