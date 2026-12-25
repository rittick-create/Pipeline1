"""Reports shared only by the new synthetic-CXR-only entry points."""

from pathlib import Path
import pandas as pd
import torch
from Utils.metrics import clinical_metrics


@torch.inference_mode()
def save_report(model, saved, output, split):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    probabilities = torch.cat(
        [model(x).sigmoid() for x in saved["features"].split(256)]
    )
    findings, summary = clinical_metrics(
        probabilities, saved["labels"], saved["label_mask"]
    )
    findings.to_csv(output / f"{split}_per_finding.csv", index=False)
    pd.DataFrame(
        [dict(condition="synthetic_cxr_only", admissions=len(probabilities), **summary)]
    ).to_csv(output / f"{split}_summary.csv", index=False)
    torch.save(
        dict(
            probabilities=probabilities,
            labels=saved["labels"],
            label_mask=saved["label_mask"],
            hadm_ids=saved["hadm_ids"],
        ),
        output / f"{split}_results.pt",
    )
    print(f"{split} synthetic-CXR-only:", summary)
