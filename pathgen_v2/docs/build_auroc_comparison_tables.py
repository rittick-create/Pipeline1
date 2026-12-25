"""Two filtered AUROC tables and the full validation/test label-count table."""
from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from build_pulse_lab_results import (
    W, H, LEFT, RIGHT, WIDTH, NAVY, NAVY2, INK, MUTED, TEAL, STRIPE,
    LINE, AMBER, BROWN, TARGETS, records, PULSE_LAB, PULSE_MACRO,
    valid_mean, winners, text, ROOT,
)

OUT = ROOT / 'output/pdf'
PDF = OUT / 'pulse_lab_auroc_and_counts.pdf'


def page_heading(c, title, context, page):
    c.setFillColor(white);c.rect(0,0,W,H,fill=1,stroke=0)
    text(c,LEFT,H-36,'RESULTS COMPARISON',11.5,True,NAVY)
    text(c,RIGHT,H-36,'29 NOV 2026',8.5,False,MUTED,'right')
    c.setStrokeColor(LINE);c.setLineWidth(.6);c.line(LEFT,H-49,RIGHT,H-49)
    text(c,LEFT,H-82,title,22,True,NAVY)
    text(c,LEFT,H-102,context,9.3,False,MUTED)
    c.line(LEFT,29,RIGHT,29)
    text(c,LEFT,16,'One numerical maximum per score row; ties go to the leftmost tied column.',7.6,False,MUTED)
    text(c,RIGHT,16,f'{page} / 3',8.3,True,MUTED,'right')


def score_table(c, split, metric):
    label_width=258
    value_width=(WIDTH-label_width)/3
    top=H-123
    header_height,row_height,macro_height=46,26,29
    c.setFillColor(NAVY);c.rect(LEFT,top-header_height,WIDTH,header_height,fill=1,stroke=0)
    text(c,LEFT+12,top-28,'Finding',11.2,True,white)
    headers=[('Pulse Lab','reported; split unspecified'),('Normal fusion',split),('70/30 fusion',split)]
    for i,(name,detail) in enumerate(headers):
        x=LEFT+label_width+i*value_width
        if i==0:
            c.setFillColor(HexColor('#463553'));c.rect(x,top-header_height,value_width,header_height,fill=1,stroke=0)
        text(c,x+value_width/2,top-20,name,11.0,True,white,'center')
        text(c,x+value_width/2,top-35,detail,8.1,False,white,'center')
    y=top-header_height
    shown_targets = [target for target in TARGETS
                     if all(records[split][i][target]['AUROC'] is not None for i in (0,1))]
    assert len(shown_targets) == 11
    for index,target in enumerate(shown_targets):
        bottom=y-row_height
        if index%2:
            c.setFillColor(STRIPE);c.rect(LEFT,bottom,WIDTH,row_height,fill=1,stroke=0)
        text(c,LEFT+12,bottom+8,target,11)
        values=[PULSE_LAB[target] if metric=='AUROC' else None,
                records[split][0][target][metric],records[split][1][target][metric]]
        chosen=winners(values)
        assert len(chosen)==1  # Pulse Lab or at least one AP value always exists.
        for i,value in enumerate(values):
            x=LEFT+label_width+i*value_width
            win=i in chosen
            if i==0:
                c.setFillColor(HexColor('#EEEAF2'));c.rect(x,bottom,value_width,row_height,fill=1,stroke=0)
            if win:
                c.setFillColor(TEAL);c.roundRect(x+5,bottom+2.5,value_width-10,row_height-5,2.5,fill=1,stroke=0)
            display='-' if value is None else (f'{value:.2f}' if i==0 else f'{value:.4f}')
            text(c,x+value_width/2,bottom+8,display,11.2,win,white if win else INK,'center')
        c.setStrokeColor(LINE);c.setLineWidth(.25);c.line(LEFT,bottom,RIGHT,bottom)
        y=bottom
    values=[valid_mean([PULSE_LAB[t] for t in shown_targets])]+[
        valid_mean([records[split][i][t][metric] for t in shown_targets]) for i in (0,1)]
    denominator='11 shown findings'
    c.setFillColor(NAVY);c.rect(LEFT,y-macro_height,WIDTH,macro_height,fill=1,stroke=0)
    text(c,LEFT+12,y-macro_height+10,'Macro ('+denominator+')',9.8,True,white)
    chosen=winners(values)
    assert len(chosen)==1
    for i,value in enumerate(values):
        x=LEFT+label_width+i*value_width
        if i in chosen:
            c.setFillColor(TEAL);c.roundRect(x+5,y-macro_height+3,value_width-10,macro_height-6,2.5,fill=1,stroke=0)
        display='-' if value is None else f'{value:.4f}'
        text(c,x+value_width/2,y-macro_height+10,display,11.2,True,white,'center')
    text(c,LEFT,65,'Pulse Lab macro is recalculated from the 11 displayed, rounded reference scores.',8.2,False,MUTED)


def counts_table(c):
    top=H-123
    widths=[258]+[(WIDTH-258)/4]*4
    x=[LEFT]
    for width in widths:x.append(x[-1]+width)
    group_height,sub_height,row_height=24,24,24
    c.setFillColor(NAVY);c.rect(LEFT,top-group_height-sub_height,WIDTH,group_height+sub_height,fill=1,stroke=0)
    text(c,LEFT+12,top-29,'Finding',11.2,True,white)
    text(c,(x[1]+x[3])/2,top-16,'VALIDATION / n = 750',10.5,True,white,'center')
    text(c,(x[3]+x[5])/2,top-16,'TEST / n = 464',10.5,True,white,'center')
    for i,label in enumerate(['Positive','Negative','Positive','Negative'],1):
        c.setFillColor(NAVY2);c.rect(x[i],top-group_height-sub_height,widths[i],sub_height,fill=1,stroke=0)
        text(c,x[i]+widths[i]/2,top-group_height-16,label,10.5,True,white,'center')
    y=top-group_height-sub_height
    for index,target in enumerate(TARGETS):
        bottom=y-row_height
        if index%2:
            c.setFillColor(STRIPE);c.rect(LEFT,bottom,WIDTH,row_height,fill=1,stroke=0)
        text(c,LEFT+12,bottom+8,target,11)
        val,test=records['validation'][0][target],records['test'][0][target]
        for i,value in enumerate([val['positive'],val['negative'],test['positive'],test['negative']],1):
            zero_negative=(i in (2,4) and value==0)
            if zero_negative:
                c.setFillColor(AMBER);c.rect(x[i]+3,bottom+2,widths[i]-6,row_height-4,fill=1,stroke=0)
            text(c,x[i]+widths[i]/2,bottom+8,value,11.2,zero_negative,BROWN if zero_negative else INK,'center')
        c.setStrokeColor(LINE);c.setLineWidth(.25);c.line(LEFT,bottom,RIGHT,bottom)
        y=bottom
    text(c,LEFT,65,'Known labels only; NaN and -1 are excluded. Counts are shared by normal and 70/30 fusion.',8.2,False,MUTED)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    c=canvas.Canvas(str(PDF),pagesize=(W,H))
    c.setTitle('Pulse Lab comparison - Validation/test AUROC and label counts')
    c.setAuthor('Research results comparison')
    c.setSubject('Two AUROC tables with 11 defined findings each and one full 14-finding label-count table.')
    specs=[('validation','AUROC'),('test','AUROC')]
    for page,(split,metric) in enumerate(specs,1):
        title=f'{split.capitalize()} '+('AUROC' if metric=='AUROC' else 'Average Precision (AP)')
        n=750 if split=='validation' else 464
        page_heading(c,title,f'Pulse Lab vs normal fusion vs 70/30 fusion | {n} {split} admissions | 11 defined findings',page)
        score_table(c,split,metric);c.showPage()
    page_heading(c,'Validation and test label counts','Positive and negative labels for all 14 findings',3)
    counts_table(c);c.showPage();c.save()
    print('Created:',PDF)
    print('Exactly three tables: validation AUROC (11), test AUROC (11), counts (14).')
    for split in ('validation','test'):
        shown = [t for t in TARGETS if records[split][0][t]['AUROC'] is not None]
        print(split, 'removed:', [t for t in TARGETS if t not in shown], 'Pulse Lab macro:', valid_mean([PULSE_LAB[t] for t in shown]))


if __name__=='__main__':
    main()
