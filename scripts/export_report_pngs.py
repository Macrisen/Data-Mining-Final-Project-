"""Render report-ready figures from verified experiment logs; no model rerun."""
from pathlib import Path
import csv, re, json, zipfile
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
DEST = OUT / 'report_pngs'
DEST.mkdir(exist_ok=True)
W, PAD = 2400, 100
INK, MUTED, BLUE = '#172F42', '#516677', '#165D82'
FONT = '/System/Library/Fonts/Supplemental/Arial.ttf'
BOLD = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
def font(size=36, bold=False): return ImageFont.truetype(BOLD if bold else FONT, size)
probe = ImageDraw.Draw(Image.new('RGB',(1,1)))
def wrap(text, width, f):
    lines=[]
    for para in str(text).split('\n'):
        line=''
        for word in para.split():
            new=(line+' '+word).strip()
            if probe.textlength(new,font=f)>width and line:
                lines.append(line); line=word
            else: line=new
        lines.append(line)
    return lines

def figure(name, section, title, headers, rows, weights, notes=(), subtitle=''):
    widths=[int((W-2*PAD)*x/sum(weights)) for x in weights]
    widths[-1]=W-2*PAD-sum(widths[:-1])
    fy=44; cellfont=font(); headfont=font(34,True)
    layout=[]
    for i,row in enumerate([headers]+rows):
        lines=[wrap(c,w-36,headfont if i==0 else cellfont) for c,w in zip(row,widths)]
        layout.append((lines,max(map(len,lines))*fy+34))
    subtitles=wrap(subtitle,W-2*PAD,font(34)) if subtitle else []
    notelines=[wrap(note,W-2*PAD,font(31)) for note in notes]
    start=245+len(subtitles)*43
    H=start+sum(h for _,h in layout)+60+sum(len(n)*41+16 for n in notelines)+100
    im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
    d.rectangle((0,0,18,H),fill=BLUE)
    d.text((PAD,52),section.upper(),font=font(29,True),fill=BLUE)
    titlelines=wrap(title,W-2*PAD,font(60,True))
    if len(titlelines)>1: raise ValueError('Title too long: '+title)
    d.text((PAD,105),title,font=font(60,True),fill=INK)
    y=190
    for line in subtitles: d.text((PAD,y),line,font=font(34),fill=MUTED); y+=43
    y=start
    for i,(lines,height) in enumerate(layout):
        d.rectangle((PAD,y,W-PAD,y+height),fill='#DFEBF3' if i==0 else ('#F4F7F9' if i%2 else 'white'))
        x=PAD
        for col,width in zip(lines,widths):
            for j,line in enumerate(col): d.text((x+18,y+15+j*fy),line,font=headfont if i==0 else cellfont,fill=INK)
            x+=width
        d.line((PAD,y+height,W-PAD,y+height),fill='#D1DDE5',width=2)
        y+=height
    y+=35
    for lines in notelines:
        for line in lines: d.text((PAD,y),line,font=font(31),fill=MUTED); y+=41
        y+=16
    d.text((PAD,H-56),'Verified experiment outputs | Java 17 / Weka 3.8.6 | 10-fold CV seed: 1',font=font(25),fill=MUTED)
    im.save(DEST/(name+'.png'),dpi=(300,300))

metrics=list(csv.DictReader((OUT/'comparison.csv').open()))
labels={'NAIVEBAYES':'Naive Bayes','RANDOMFOREST':'Random Forest','RANDOMFOREST_SELECTED_BALANCED':'RF + selection + balancing'}
analysis=(OUT/'analysis.txt').read_text().split('After deterministic')[0]
attributes=re.findall(r'^(.+): (numeric|nominal), missing=(\d+), distinct=(\d+)',analysis,re.M)
assert len(attributes)==21
reports={m['method']:(OUT/(m['method']+'_evaluation.txt')).read_text() for m in metrics}
matrices={}
classmetrics={}
for method,txt in reports.items():
    matrix=[list(map(int,row)) for row in re.findall(r'^\s*(\d+)\s+(\d+)\s*\|\s*[ab] = (?:No|Yes)\s*$',txt,re.M)]
    assert len(matrix)==2 and sum(map(sum,matrix))==10000
    matrices[method]=matrix
    lines=txt.split('Per-class metrics')[1].split('Weighted Avg.')[0]
    classmetrics[method]=[line.split() for line in lines.splitlines() if re.match(r'^\s+[0-9.]+.*\s(?:No|Yes)$',line)]
    assert len(classmetrics[method])==2

figure('01_dataset_overview','1.3 / 2.1','Raw dataset overview',['Property','Observed value'],[
 ['Dataset','heart_disease.csv'],['Rows','10,000'],['Predictors / target','20 predictors + 1 target (21 attributes)'],
 ['Target','Heart Disease Status: No / Yes'],['Class No','8,000 (80%)'],['Class Yes','2,000 (20%)'],
 ['Missing predictor cells',str(sum(int(a[2]) for a in attributes))],['Missing target labels','0'],['Exact duplicate rows removed','0']], [1,2],
 ['Source: output/analysis.txt and output/cleaning.log.'])
figure('02_missing_values','2.2.1','Missing values before and after',['Attribute','Type','Before','After export'],[[a,t,n,'0'] for a,t,n,_ in attributes],[2.5,1,0.7,1],
 ['After export refers to the descriptive After_Cleaning.arff file only.',
  'Cross-validation instead learns imputation from each training fold; it does not use this globally imputed export.'])
figure('03_cleaning_protocol','2.2.2 / 2.2.3 / 2.4','Cleaning outputs and their use',['Stage / artifact','Verified behavior'],[
 ['Duplicate removal','Exact full-row duplicates removed before imputation; 0 removed in this dataset.'],
 ['Missing labels','Unlabeled training rows are removed; 0 removed in this dataset.'],
 ['Numeric extreme values','Preserved. The revised workflow does not run IQR-based replacement.'],
 ['training.arff','10,000 rows, 21 attributes. Missing predictors retained for fold-local imputation.'],
 ['After_Cleaning.arff','10,000 rows, 21 attributes; 0 missing cells. Descriptive export only.']], [1,2.5],
 ['Replace the old claim of one universally cleaned input with the distinction between evaluation input and descriptive export.'])
figure('04_model_configurations','2.3 / 3.2 / 3.4','Model configurations',['Method','Imputation','Selection','Balancing'],[
 ['Naive Bayes','Mean / mode in each training fold','None','None'],
 ['Random Forest','Mean / mode in each training fold','None','None'],
 ['RF + selection + balancing','Mean / mode in each training fold','Information Gain + Ranker; up to 11 predictors','Training only: replacement, 100% size, uniform bias 1']], [1.4,1.4,1.5,1.8],
 ['Both Random Forest variants use 100 trees and seed 1.',
  'Selected predictors can differ between folds. Do not describe one globally selected feature list as the CV input.'])
figure('05_evaluation_protocol','3.3 / 4.1','Evaluation protocol',['Item','Current experiment'],[
 ['Validation','Stratified 10-fold cross-validation; seed 1.'],['Per fold','9,000 training rows; 1,000 validation rows before any training resampling.'],
 ['Class distribution per fold','Training: 7,200 No / 1,800 Yes. Validation: 800 No / 200 Yes.'],
 ['Leakage control','Fit imputation, feature selection and any resampling on the training fold only.'],
 ['Total evaluated','10,000 held-out predictions per method; each row evaluated once.'],
 ['70/30 evaluation','Not performed in the supplied full-dataset run. Replace the old 70/30 section.'],
 ['Final saved models','Retrained on all 10,000 training rows after CV; include fitted preprocessing and schema.'],
 ['Independent test','Supported by CLI, but no real independent test file was supplied for this experiment.']], [1,3])
figure('06_model_comparison','3.5 / 4.1','Cross-validation comparison',['Method','Accuracy','Balanced accuracy','Macro F1','ROC AUC'],[
 [labels[m['method']],f"{float(m['cv_accuracy_percent']):.2f}%",f"{float(m['balanced_accuracy'])*100:.2f}%",f"{float(m['macro_f1_zero']):.4f}",f"{float(m['weighted_auc']):.4f}"] for m in metrics],[2.2,1,1.3,1,1],
 ['Balanced accuracy is the mean recall of the two classes.',
  'Macro F1 is calculated from the confusion matrix, with zero for a zero denominator. AUC is Weka weighted ROC AUC.'])
for i,m in enumerate(metrics,7):
    method=m['method']; matrix=matrices[method]
    cells=[['Confusion matrix','Predicted No','Predicted Yes','Total'],['Actual No',str(matrix[0][0]),str(matrix[0][1]),'8,000'],['Actual Yes',str(matrix[1][0]),str(matrix[1][1]),'2,000']]
    figure(f'{i:02d}_{method.lower()}_matrix','4.1',labels[method],cells[0],cells[1:],[1.8,1.3,1.3,1],
      [f"10-fold CV accuracy: {float(m['cv_accuracy_percent']):.2f}%. Rows are actual classes; columns are predicted classes.",
       f"Detected Yes cases: {matrix[1][1]:,} of 2,000. Missed Yes cases: {matrix[1][0]:,}.",
       'Source: output/'+method+'_evaluation.txt.'])
figure('10_per_class_metrics','4.1','Per-class evaluation metrics',['Method / class','Precision','Recall','F1','FP rate','AUC'],[
 [labels[m['method']]+' / '+row[-1]]+[('N/A' if row[k]=='?' else row[k]) for k in [2,3,4,1,6]]
 for m in metrics for row in classmetrics[m['method']]],[2.5,1,1,1,1,1],
 ['N/A preserves Weka undefined metrics when a class has no predicted positives. It is not a failed evaluation.',
  'The separately reported macro F1 uses a stated zero-denominator convention. Values here are rounded to three decimals.'])
figure('11_runtime_comparison','3.5 / 4.1','Runtime measurements',['Method','CV build (ms)','CV predict (ms)','Final build (ms)'],[
 [labels[m['method']]]+[f"{float(m[k]):,.3f}" for k in ['cv_build_ms','cv_prediction_ms','final_build_ms']] for m in metrics],[2.2,1.3,1.3,1.3],
 ['CV timings are summed over 10 folds. Build includes preprocessing; prediction includes evaluation bookkeeping.',
  'Final build trains on all rows. Single-run measurements; not directly comparable to the old report execution-time column.'])
apriori=(OUT/'apriori.txt').read_text()
support=re.search(r'Minimum support: (.+)',apriori).group(1)
figure('12_apriori_settings','5.1 / 5.2','Apriori configuration',['Parameter','Actual setting'],[
 ['Input','Raw heart_disease.csv; 10,000 rows, all 21 attributes.'],['Numeric discretization','5 equal-width bins; interval labels.'],
 ['Requested rules','50'],['Minimum confidence','0.60'],['Lower support bound','0.05'],['Final support reached',support],
 ['Missing entries','Retained as missing; no global imputation in this Apriori run.'],['Interpretation','Association rule mining, not temporal sequence mining.']], [1.2,2.5],
 ['Support is the frequency of a joint itemset. Confidence is the conditional frequency of the conclusion given the premise.',
  'Correct the old report: support and confidence explanations were swapped.'])
rules=re.findall(r'^\s*(\d+)\. (.*?) (\d+) ==> (.*?) (\d+)\s+<conf:\(([^)]+)\)> lift:\(([^)]+)\)',apriori,re.M)
assert len(rules)==50
for offset in [0,25]:
    figure(f'{13+offset//25:02d}_apriori_rules_{offset+1}_{offset+25}','5.3',f'Apriori rules {offset+1}-{offset+25}',['#','Premise','Conclusion','Joint support','Confidence','Lift'],[
     [n,ante,cons,f'{int(joint)/10000:.2%}',conf,lift] for n,ante,count,cons,joint,conf,lift in rules[offset:offset+25]],
     [.35,3,1.55,1,1,.7],['Support is joint count / 10,000; confidence and lift retain the rounded values printed by Weka.',
      'Most rules conclude No. Compare confidence with the 80% No prevalence; lift near 1 indicates weak additional association.'])
figure('15_interpretation','4.2 / 6','Interpretation of the results',['Finding','Report-ready interpretation'],[
 ['80% accuracy baseline','Always predicting No already achieves 80% on this dataset.'],
 ['Naive Bayes and Random Forest','Both predict all rows as No. They detect none of the 2,000 Yes cases.'],
 ['Balanced variant','Detects 606 Yes cases (30.3%) but misses 1,394 and falsely labels 2,394 No cases as Yes.'],
 ['Discrimination','ROC AUC is near 0.5; balanced accuracy is near 50% for all methods.'],
 ['Improvement attempt','Balancing changes class recall, but this run does not demonstrate a clear improvement in discrimination.'],
 ['Apriori','Lift near 1 suggests descriptive co-occurrence rather than strong predictive relationships.'],
 ['Prediction limits','Results are held-out CV predictions, not evidence from a separate new real-world dataset.']], [1.2,3],
 ['These statements replace conclusions based on the old experiment numbers.'])

manifest={'source':'Existing verified experiment output; no new training run','figures':[],'metrics':metrics,'confusion_matrices':matrices}
for p in sorted(DEST.glob('*.png')):
    with Image.open(p) as im:
        im.verify()
    manifest['figures'].append(p.name)
(DEST/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(DEST/'HUONG_DAN.txt').write_text('''BỘ HÌNH CẬP NHẬT REPORT THEO KẾT QUẢ CODE ĐÃ SỬA

Các hình dùng số liệu thực tế trong output/, không chỉnh số để khớp report cũ.
Hình tiếng Anh để chèn vào report hiện có; PNG rộng 2400 px, metadata 300 DPI.
Đây là các bảng/hình dựng từ log thực tế, không phải ảnh chụp terminal.

01: mục 1.3 và 2.1 - tổng quan dữ liệu.
02: mục 2.2.1 - missing values trước/sau bản export khảo sát.
03: mục 2.2.2, 2.2.3, 2.4 - quy trình và hai đầu ra làm sạch.
04: mục 2.3, 3.2, 3.4 - cấu hình ba mô hình.
05: thay mục 3.3 chia 70/30 bằng quy trình 10-fold hiện tại.
06: thay bảng so sánh mục 3.5 và bảng tổng hợp mục 4.1.
07-09: thay confusion matrix mục 4.1; có thêm biến thể RF cân bằng.
10: metric theo lớp của cả ba phương án.
11: thời gian; không ghi là cùng cách đo execution time trong report cũ.
12: thay mục 5.1/5.2, sửa nhầm support và confidence.
13-14: toàn bộ 50 luật Apriori (2 hình); có thể crop từng nhóm để chèn report.
15: thay nội dung nhận xét ở 4.2 và 6.

LƯU Ý ĐỒNG BỘ PHẦN CHỮ
- Report cũ có Naive Bayes và RF được cân bằng; bản mới có hai baseline không cân bằng và một biến thể RF cân bằng riêng.
- Không giữ kết quả 70/30 (52.67%, 62.17%) trong phần mô tả lần chạy mới.
- Không ghi toàn bộ dữ liệu đã được impute/chọn 11 thuộc tính trước CV.
- Không khẳng định có chạy IQR trong pipeline mới.
- Không ghi 10 luật / confidence 0.8: hiện tại là 50 luật / confidence 0.6.
- 80% accuracy của baseline là do đoán toàn No, không phải hiệu quả tốt.
- Đây là bộ hình thay thế; file PDF gốc chưa bị chỉnh sửa.

Nguồn: analysis.txt, cleaning.log, comparison.csv, *_evaluation.txt, apriori.txt.
Các file nguồn được kèm trong thư mục evidence/ để đối chiếu.
''',encoding='utf-8')
zip_path=OUT/'report_figures_updated.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(DEST.iterdir()): z.write(p,'report_pngs/'+p.name)
    for name in ['analysis.txt','cleaning.log','comparison.csv','apriori.txt']+[m['method']+'_evaluation.txt' for m in metrics]:
        z.write(OUT/name,'report_pngs/evidence/'+name)
with zipfile.ZipFile(zip_path) as z: assert z.testzip() is None
print('ZIP:',zip_path)
print('PNG count:',len(manifest['figures']))
