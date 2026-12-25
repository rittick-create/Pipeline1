"""Pulse Lab validation/test report from saved results; no model execution."""
from pathlib import Path
import csv
import json
import math
from statistics import mean
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"
PDF = OUT / "pulse_lab_synthetic_cxr_results.pdf"
FONT_DIR = Path('/usr/share/fonts/truetype/dejavu')
pdfmetrics.registerFont(TTFont('DejaVu', str(FONT_DIR / 'DejaVuSans.ttf')))
pdfmetrics.registerFont(TTFont('DejaVu-Bold', str(FONT_DIR / 'DejaVuSans-Bold.ttf')))

PULSE_LAB = {
    'Fracture': 0.81, 'Lung Lesion': 0.70, 'Support Devices': 0.67,
    'No Finding': 0.65, 'Edema': 0.64, 'Atelectasis': 0.63,
    'Consolidation': 0.62, 'Pleural Effusion': 0.61, 'Pleural Other': 0.60,
    'Lung Opacity': 0.59, 'Pneumonia': 0.59, 'Cardiomegaly': 0.57,
    'Pneumothorax': 0.50, 'Enlarged Cardiomediastinum': 0.48,
}
PULSE_MACRO = 0.62  # Reported screenshot macro; not recomputed on our 11-label subset.
assert round(mean(PULSE_LAB.values()), 2) == PULSE_MACRO

MODELS = [
    ('Normal fusion', 'prediction_synthetic_single/version_0', 'synthetic_test_shared/concat/version_0'),
    ('70/30 fusion', 'prediction_synthetic_weighted_70_30/version_0', 'synthetic_test_shared/weighted_70_30/version_0'),
    ('CXR-only', 'prediction_synthetic_cxr_only/version_1', 'synthetic_test_shared/cxr_only/version_1'),
]

def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def number(value):
    return float(value) if value not in ('', None) else None

def valid_mean(values):
    return mean(x for x in values if x is not None)

def winners(values):
    defined = [v for v in values if v is not None]
    if not defined:
        return []
    best = max(defined)
    return [next(i for i, value in enumerate(values) if value is not None and abs(value-best) <= 1e-6)]

records = {'validation': [], 'test': []}
source_files = []
for model, validation, test in MODELS:
    for split, folder in [('validation', validation), ('test', test)]:
        path = ROOT / 'runs' / folder / f'{split}_per_finding.csv'
        source_files.append(str(path.relative_to(ROOT)))
        rows = read_csv(path)
        rows = {r['finding']: dict(AP=number(r['AP']), AUROC=number(r['AUROC']),
                                  positive=int(r['positive']), negative=int(r['negative'])) for r in rows}
        assert len(rows) == 14
        summary = read_csv(path.parent / f'{split}_summary.csv')[0]
        for metric in ['AP', 'AUROC']:
            values = [row[metric] for row in rows.values()]
            assert math.isclose(valid_mean(values), float(summary['macro_'+metric]), abs_tol=1e-7)
            assert sum(v is not None for v in values) == int(summary['findings_in_'+metric])
        assert int(summary['admissions']) == (750 if split == 'validation' else 464)
        records[split].append(rows)
TARGETS = list(records['validation'][0])
for split in records:
    assert all(set(model) == set(TARGETS) for model in records[split])
    for target in TARGETS:
        assert len({(m[target]['positive'], m[target]['negative']) for m in records[split]}) == 1
common = [t for t in TARGETS if all(records[s][0][t]['AUROC'] is not None for s in records)]
assert len(common) == 10

W, H = landscape(A4)
LEFT, RIGHT = 36, W-36
WIDTH = RIGHT-LEFT
NAVY = HexColor('#152C45')
NAVY2 = HexColor('#243F5B')
INK = HexColor('#14273B')
MUTED = HexColor('#41566C')
TEAL = HexColor('#075E4D')
STRIPE = HexColor('#EEF2F6')
LINE = HexColor('#C7D1DB')
AMBER = HexColor('#F9ECD0')
BROWN = HexColor('#6A4608')


def text(c, x, y, value, size=10.3, bold=False, color=INK, align='left'):
    c.setFont('DejaVu-Bold' if bold else 'DejaVu', size)
    c.setFillColor(color)
    getattr(c, {'left':'drawString','center':'drawCentredString','right':'drawRightString'}[align])(x,y,str(value))


def header(c, title, subtitle, page):
    c.setFillColor(white)
    c.rect(0,0,W,H,fill=1,stroke=0)
    c.setStrokeColor(TEAL)
    c.setLineWidth(1.8)
    p = c.beginPath()
    for i, (dx,dy) in enumerate([(0,0),(5,0),(8,5),(12,-6),(16,2),(20,0),(25,0)]):
        (p.moveTo if i == 0 else p.lineTo)(LEFT+dx,H-37+dy)
    c.drawPath(p)
    text(c, LEFT+34,H-40,'RESULTS COMPARISON',12,True,NAVY)
    text(c,RIGHT,H-39,'RESEARCH RESULTS  /  29 NOV 2026',8.1,color=MUTED,align='right')
    c.setStrokeColor(LINE);c.setLineWidth(.65)
    c.line(LEFT,H-54,RIGHT,H-54)
    text(c,LEFT,H-76,'SYNTHESIZED CXR FEATURE CLASSIFICATION',8.5,True,MUTED)
    text(c,LEFT,H-104,title,23,True,NAVY)
    text(c,LEFT,H-123,subtitle,9.0,color=MUTED)
    c.setStrokeColor(LINE);c.line(LEFT,29,RIGHT,29)
    text(c,LEFT,16,'SYNTHETIC-CXR STUDY  /  SYMILE-MIMIC  /  GENERATED FEATURES, NOT RECONSTRUCTED IMAGES',7.1,color=MUTED)
    text(c,RIGHT,16,f'{page:02d} / 03',8.2,True,MUTED,align='right')


def metric_table(c, metric):
    top = H-140
    label_width, reference_width = 190, 70
    cell_width = (WIDTH-label_width-reference_width)/6
    own_start = LEFT+label_width+reference_width
    ref_x = LEFT+label_width
    group_height, method_height = 24,25
    row_height = 17 if metric == 'AUROC' else 18.5
    macro_height = 23
    c.setFillColor(NAVY)
    c.rect(LEFT,top-group_height-method_height,WIDTH,group_height+method_height,fill=1,stroke=0)
    text(c,LEFT+11,top-28,'Finding',10.5,True,white)
    c.setFillColor(HexColor('#463553'))
    c.rect(ref_x,top-group_height-method_height,reference_width,group_height+method_height,fill=1,stroke=0)
    text(c,ref_x+reference_width/2,top-19,'Pulse Lab',9.4,True,white,'center')
    text(c,ref_x+reference_width/2,top-34,'reported',8.4,False,white,'center')
    for split_index, split in enumerate(['validation','test']):
        start = own_start+split_index*3*cell_width
        label = 'VALIDATION / n = 750' if split == 'validation' else 'TEST / n = 464'
        text(c,start+1.5*cell_width,top-16,label,9.7,True,white,'center')
        c.setFillColor(NAVY2)
        c.rect(start,top-group_height-method_height,3*cell_width,method_height,fill=1,stroke=0)
        for i,(name,_,_) in enumerate(MODELS):
            text(c,start+(i+.5)*cell_width,top-group_height-16,name,9.0,True,white,'center')
    c.setStrokeColor(white);c.setLineWidth(.7)
    c.line(own_start+3*cell_width,top,own_start+3*cell_width,top-group_height-method_height)

    def draw_values(bottom,height,values,macro=False):
        chosen=winners(values)
        if any(v is not None for v in values):
            assert len(chosen)==1
        for i,value in enumerate(values):
            x,width=(ref_x,reference_width) if i==0 else (own_start+(i-1)*cell_width,cell_width)
            win=i in chosen
            if i==0 and not macro:
                c.setFillColor(HexColor('#EEEAF2'))
                c.rect(x,bottom,width,height,fill=1,stroke=0)
            if win:
                c.setFillColor(TEAL)
                c.roundRect(x+3,bottom+1.6,width-6,height-3.2,2,fill=1,stroke=0)
            display='-' if value is None else (f'{value:.2f}' if i==0 else f'{value:.4f}')
            text(c,x+width/2,bottom+(7 if macro else 5.0),display,9.6,win or macro,
                 white if win or macro else (MUTED if value is None else INK),'center')

    y=top-group_height-method_height
    for row_index,target in enumerate(TARGETS):
        bottom=y-row_height
        if row_index%2:
            c.setFillColor(STRIPE);c.rect(LEFT,bottom,WIDTH,row_height,fill=1,stroke=0)
        text(c,LEFT+10,bottom+5.0,target,9.5)
        reference=PULSE_LAB[target] if metric=='AUROC' else None
        values=[reference]+[m[target][metric] for split in ['validation','test'] for m in records[split]]
        draw_values(bottom,row_height,values)
        c.setStrokeColor(LINE);c.setLineWidth(.22);c.line(LEFT,bottom,RIGHT,bottom)
        y=bottom
    if metric=='AUROC':
        macros=[
            ('Pulse Lab macro (14 reported)',[PULSE_MACRO]+[None]*6),
            ('Our macro AUROC (eligible 11)',[None]+[valid_mean([m[t]['AUROC'] for t in TARGETS]) for split in ['validation','test'] for m in records[split]]),
            ('Our macro AUROC (common 10)',[None]+[valid_mean([m[t]['AUROC'] for t in common]) for split in ['validation','test'] for m in records[split]]),
        ]
    else:
        macros=[
            ('Our macro AP (all 14)',[None]+[valid_mean([m[t]['AP'] for t in TARGETS]) for split in ['validation','test'] for m in records[split]]),
            ('Our AP (AUROC-eligible 11)',[None]+[valid_mean([m[t]['AP'] for t in TARGETS if m[t]['AUROC'] is not None]) for split in ['validation','test'] for m in records[split]]),
        ]
    for label,values in macros:
        bottom=y-macro_height
        c.setFillColor(NAVY);c.rect(LEFT,bottom,WIDTH,macro_height,fill=1,stroke=0)
        text(c,LEFT+9,bottom+7,label,8.1,True,white)
        draw_values(bottom,macro_height,values,macro=True)
        y=bottom
    c.setFillColor(TEAL);c.roundRect(LEFT,88,12,8,1.5,fill=1,stroke=0)
    text(c,LEFT+18,88,'One numerical maximum per row. Ties within 0.000001 go to the leftmost tied column.',8.0,color=MUTED)
    if metric=='AUROC':
        text(c,LEFT,72,'Pulse Lab: AUROC values from the supplied screenshot; dataset/split not identified. Highlighting is descriptive, not a matched-cohort win.',7.8,color=MUTED)
        text(c,LEFT,59,'Pulse Lab reports a 14-finding macro of 0.62. Our eligible-11 macros use different lists: Fracture in validation; Lung Lesion in test.',7.8,color=MUTED)
        text(c,LEFT,46,'The common-10 row excludes both of those findings, No Finding and Pleural Other. A dash means unavailable or undefined.',8.0,color=MUTED)
    else:
        text(c,LEFT,72,'Pulse Lab AP was not provided in the screenshot, so its AP column is intentionally blank rather than invented.',8.0,color=MUTED)
        text(c,LEFT,59,'All-positive observed findings can have AP near 1 without negative-case discrimination. Macro AP weights findings equally.',8.0,color=MUTED)
        text(c,LEFT,46,'The extra 11-finding AP row uses each split\'s AUROC-eligible findings. Validation and test populations differ.',8.0,color=MUTED)


def count_table(c):
    top=H-140
    widths=[207,84,84,84,84,(WIDTH-543)/2,(WIDTH-543)/2]
    x=[LEFT]
    for width in widths:x.append(x[-1]+width)
    group_height,method_height,row_height=24,25,18.5
    c.setFillColor(NAVY);c.rect(LEFT,top-group_height-method_height,WIDTH,group_height+method_height,fill=1,stroke=0)
    text(c,LEFT+10,top-28,'Finding',10.5,True,white)
    for a,b,label in [(1,3,'VALIDATION / 750'),(3,5,'TEST / 464'),(5,7,'AUROC DEFINED?')]:
        text(c,(x[a]+x[b])/2,top-16,label,10.0,True,white,'center')
    for i,label in enumerate(['Positive','Negative','Positive','Negative','Validation','Test'],1):
        c.setFillColor(NAVY2);c.rect(x[i],top-group_height-method_height,widths[i],method_height,fill=1,stroke=0)
        text(c,x[i]+widths[i]/2,top-group_height-16,label,9.4,True,white,'center')
    y=top-group_height-method_height
    for ri,target in enumerate(TARGETS):
        bottom=y-row_height
        if ri%2:
            c.setFillColor(STRIPE);c.rect(LEFT,bottom,WIDTH,row_height,fill=1,stroke=0)
        text(c,LEFT+10,bottom+5.5,target,10)
        val=records['validation'][0][target];test=records['test'][0][target]
        values=[val['positive'],val['negative'],test['positive'],test['negative'],
                'Yes' if val['AUROC'] is not None else 'No', 'Yes' if test['AUROC'] is not None else 'No']
        for i,value in enumerate(values,1):
            flag=(i in (2,4) and value==0) or (i in (5,6) and value=='No')
            if flag:
                c.setFillColor(AMBER);c.rect(x[i]+2,bottom+1,widths[i]-4,row_height-2,fill=1,stroke=0)
            text(c,x[i]+widths[i]/2,bottom+5.5,value,10,flag,BROWN if flag else INK,'center')
        c.setStrokeColor(LINE);c.setLineWidth(.22);c.line(LEFT,bottom,RIGHT,bottom)
        y=bottom
    text(c,LEFT,133,'Counts are shared by all three classifiers. Uncertain (-1) and unreported (NaN) labels are excluded, not counted as negatives.',8.15,color=MUTED)
    text(c,LEFT,120,'Amber marks zero known negatives / undefined AUROC. No model winner applies to counts.',8.15,color=MUTED)
    text(c,LEFT,102,'SAVED RUNS / BEST VALIDATION CHECKPOINTS',8.1,True,NAVY)
    text(c,LEFT,89,'Normal: prediction_synthetic_single/version_0; 70/30: prediction_synthetic_weighted_70_30/version_0.',7.8,color=MUTED)
    text(c,LEFT,77,'CXR-only: prediction_synthetic_cxr_only/version_1. Test: matching synthetic_test_shared reports for all three models.',7.8,color=MUTED)
    text(c,LEFT,65,'Pulse Lab reference: user-provided screenshot (AUROC only; dataset/split and label counts were not supplied).',7.8,color=MUTED)
    text(c,LEFT,47,'Normal: concatenation MLP. 70/30: 0.7 x CXR logits + 0.3 x ECG/lab logits. CXR-only: generated-CXR MLP.',8.05,color=MUTED)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    c=canvas.Canvas(str(PDF),pagesize=(W,H))
    c.setTitle('Pulse Lab comparison - Synthesized CXR classification: validation and test')
    c.setAuthor('Research results comparison')
    c.setSubject('AUROC, average precision and observed label counts for three synthetic-input classifiers.')
    header(c,'AUROC by finding','14 targets | Validation: 750 admissions | Test: 464 admissions | Higher is better',1)
    metric_table(c,'AUROC');c.showPage()
    header(c,'Average precision by finding','14 targets | Validation: 750 admissions | Test: 464 admissions | Higher is better',2)
    metric_table(c,'AP');c.showPage()
    header(c,'Positive and negative label counts','Known labels per target | Validation and test | The same counts apply to all three classifiers',3)
    count_table(c);c.showPage();c.save()
    data=dict(records=records,models=MODELS,targets=TARGETS,common_AUROC_findings=common,sources=source_files,
              pulse_lab_reported_AUROC=PULSE_LAB, pulse_lab_reported_macro=PULSE_MACRO, pulse_lab_source='docs/pulse_lab_reference.png',
              winner_rule='Exactly one numerical maximum per row across all available columns; ties within 1e-6 go to the leftmost tied column.',generated_samples_per_admission=1)
    (OUT/'pulse_lab_results_data.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    print('Created:',PDF)
    print('Validated six per-finding reports, their macro scores, and shared label counts.')


if __name__=='__main__':
    main()
