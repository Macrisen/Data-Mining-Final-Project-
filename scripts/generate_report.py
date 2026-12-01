"""Generate the report for the bundled heart_disease.csv experiment.
Requires reportlab. Run Main1 and MainAppriori first; output/ stores evidence.
"""
from pathlib import Path
import csv
import hashlib
import re
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
metrics = list(csv.DictReader((OUT / 'comparison.csv').open()))
rows = list(csv.DictReader((ROOT / 'heart_disease.csv').open()))
missing = sum(value == '' for row in rows for value in row.values())
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyCustom', fontName='Helvetica', fontSize=10, leading=14, spaceAfter=8))
styles.add(ParagraphStyle(name='SmallCustom', fontName='Helvetica', fontSize=8, leading=11, spaceAfter=5))
styles['Title'].fontName = 'Helvetica-Bold'
styles['Title'].fontSize = 24
styles['Title'].leading = 28
styles['Title'].textColor = colors.HexColor('#183A54')
styles['Heading1'].textColor = colors.HexColor('#183A54')
styles['Heading1'].fontSize = 15
styles['Heading1'].spaceBefore = 13
styles['Heading2'].fontSize = 11
story = []
def p(text, style='BodyCustom'):
    story.append(Paragraph(text, styles[style]))
def h(text): p(text, 'Heading1')
def table(values, widths):
    prepared = [[Paragraph(escape(str(value)), styles['SmallCustom']) for value in row] for row in values]
    t = Table(prepared, colWidths=widths, repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#E4EEF5')),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('LINEBELOW', (0,0), (-1,0), .7, colors.HexColor('#7797AC')),
        ('LINEBELOW', (0,1), (-1,-1), .3, colors.HexColor('#D6DFE4')),
        ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
        ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.append(t)
    story.append(Spacer(1, 9))

def footer(canvas, doc):
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(colors.HexColor('#607484'))
    canvas.drawString(46, 27, 'IT160IU Data Mining | Technical report draft | 1 December 2026')
    canvas.drawRightString(549, 27, str(doc.page))

p('Heart Disease<br/>Data Mining Framework', 'Title')
p('IT160IU - Fall 2026 | Java 17 and Weka 3.8.6', 'Heading2')
p('<b>Submission draft:</b> add group member names, student IDs and individual contributions before submission. This report describes the supplied dataset and the verified program, not a clinically validated system.', 'SmallCustom')
h('1. Introduction and objective')
p('The framework predicts the nominal target <b>Heart Disease Status</b> and compares Naive Bayes with Random Forest. An additional experiment combines feature selection and class balancing. Apriori extracts association rules. The assignment requires Weka, ARFF input, 10-fold evaluation, model binaries, and support for separate training and test paths [1].')
h('2. Dataset and preparation')
p(f'The supplied <b>heart_disease.csv</b> contains {len(rows):,} rows, 20 predictors and one target. The target distribution is No = 8,000 and Yes = 2,000. There are {missing} empty predictor cells and no missing target labels. Numeric predictors include age, BMI, blood pressure and laboratory measurements; nominal predictors include lifestyle and family-history fields. Dataset provenance has not been independently established.')
p('Before evaluation, the program removes exact duplicate rows and rows with missing targets. Neither occurs in this input. It exports the remaining data to ARFF and reads it back. Missing predictor values remain missing at this stage. Mean/mode imputation is learned separately in each training fold. Valid extreme values are preserved; the previous global median replacement was removed.')
h('3. Experimental design')
p('All methods use the same stratified 10 folds with seed 1. A fresh fitted pipeline is constructed per fold, and each row is evaluated once. Random Forest uses 100 trees and seed 1. The experimental variant ranks predictors by Information Gain, keeps at most 11, and resamples the training fold with replacement at 100% sample size and uniform-class bias 1. Prediction rows are never resampled. Weka FilteredClassifier retains the fitted preprocessing for test data [2,3].')
p('After cross-validation, each pipeline is retrained on all training rows and saved with its input schema. Optional independent test data is evaluated only after training and is never used to fit preprocessing. No independent holdout file was supplied for the real-data experiment. Build and prediction timings below are single-run measurements, not benchmark averages.')
story.append(PageBreak())
h('4. Classification results')
labels = ['Naive Bayes', 'Random Forest', 'RF + selection + balancing']
values = [['Method','Accuracy','Balanced accuracy','Macro F1','ROC AUC']]
for label, m in zip(labels, metrics):
    values.append([label, f"{float(m['cv_accuracy_percent']):.2f}%", f"{100*float(m['balanced_accuracy']):.2f}%", f"{float(m['macro_f1_zero']):.4f}", f"{float(m['weighted_auc']):.4f}"])
table(values, [173,75,94,72,89])
p('Balanced accuracy averages class recall. Macro F1 is calculated directly from the confusion matrix with zero for a zero denominator. Weka reports undefined precision/F1 as ? (NaN in CSV) when a class has no predicted positives; these values must not be interpreted as missing test executions.', 'SmallCustom')
matrices = []
for method in [m['method'] for m in metrics]:
    text = (OUT / f'{method}_evaluation.txt').read_text()
    matches = re.findall(r'^\s*(\d+)\s+(\d+)\s*\|\s*[ab] = (?:No|Yes)\s*$', text, re.M)
    matrices.append([tuple(map(int, row)) for row in matches[:2]])
values = [['Method','Actual No: predicted No / Yes','Actual Yes: predicted No / Yes']]
for label, matrix in zip(labels, matrices):
    values.append([label, f'{matrix[0][0]:,} / {matrix[0][1]:,}', f'{matrix[1][0]:,} / {matrix[1][1]:,}'])
table(values, [173,165,165])
p('The majority-class baseline already achieves <b>80% accuracy</b>. Naive Bayes and Random Forest predict every row as No, with zero recall for Yes. Their balanced accuracy is 50%, and their AUC values are close to chance. The balanced variant detects 606 of 2,000 Yes cases (30.3% recall), but also predicts Yes for 2,394 No cases. Its balanced accuracy remains approximately 50%.')
p('<b>Interpretation:</b> balancing changes the decision pattern but does not demonstrate a meaningful improvement in discrimination in this run. The results do not establish which method is superior beyond this dataset and seed. Further experiments should examine data quality and feature relevance; any tuning should be evaluated with nested validation or a held-out dataset.')
h('5. Runtime')
values = [['Method','CV build (s)','CV prediction (s)','Final build (s)']]
for label,m in zip(labels,metrics):
    values.append([label]+[f'{float(m[k])/1000:.3f}' for k in ['cv_build_ms','cv_prediction_ms','final_build_ms']])
table(values,[173,110,110,110])
p('CV times sum all 10 folds. Build includes learned preprocessing; prediction includes metric accumulation. Final build trains on all rows. Measurements were made on macOS arm64 with OpenJDK 17; startup, file I/O and serialization are excluded.', 'SmallCustom')
story.append(PageBreak())
h('6. Association rules')
p('Apriori discretizes numeric attributes into 5 bins and requests 50 rules, with minimum confidence 0.6 and a lower support bound of 0.05. Weka lowers support until enough qualifying rules are found [4]. The complete output is saved in output/apriori.txt. This is association rule mining, not temporal sequence mining. The student confirmed that the instructor accepts Apriori for the assignment; no artificial patient sequence is created.')
rules=(OUT/'apriori.txt').read_text()
first = re.search(r'^\s*1\. (.+)$',rules,re.M)
if first:
    p('Example from the actual output: ' + escape(first.group(1)), 'SmallCustom')
p('Confidence near 0.8 for a rule concluding No should be compared with the 0.8 prior prevalence of No. Lift near 1 suggests little added association. These descriptive rules do not establish causality or temporal progression.')
h('7. Requirement audit and verification')
table([
 ['Assignment requirement','Implementation / evidence'],
 ['Preprocessing and analysis','Row hygiene, fold-local imputation; analysis.txt; descriptive clean ARFF.'],
 ['Two Weka algorithms and ARFF','Naive Bayes and Random Forest; CSV-to-ARFF conversion before training.'],
 ['Alternative improvement attempt','Information Gain selection and training-only class resampling; measured trade-off reported.'],
 ['10-fold evaluation and timing','comparison.csv and per-method evaluation files; shared stratified folds.'],
 ['Binary models and independent paths','Three named .model bundles; separate train/test arguments; Predict CLI.'],
 ['Association mining','Apriori output; accepted by instructor according to student confirmation.'],
 ['Group and submission presentation','Add names/IDs and contributions; assemble the submission folder.']
],[173,330])
p('Verification passed: 8 JUnit tests covering cleaning, training-only imputation, all pipelines, resampling, SMOTE, schema mapping and serialization. Additional CLI checks covered separate train/test files, non-final target position, reversed nominal/column order, paths containing spaces, model reload and missing-label predictions. The full 10,000-row experiment and Apriori completed. Synthetic CLI fixtures validate software behavior only.')
h('8. Conclusion and submission')
p('The revised framework satisfies the implemented programming workflow and produces reproducible models and evaluation evidence. Current results expose class imbalance and weak discrimination rather than proving a successful accuracy improvement. For submission, put this completed report in MemberIDs_Names/report.pdf and put source, executable JAR, dataset and instructions under code/. Group details and contribution statements remain to be supplied.')
p('<b>References</b>', 'Heading2')
p('[1] IT160IU, Project Assignment.2026.pdf, Fall 2026, pp. 1-2 (provided assignment).<br/>[2] Weka Wiki, Use Weka in your Java code: https://waikato.github.io/weka-wiki/use_weka_in_your_java_code/<br/>[3] Weka API, FilteredClassifier: https://weka.sourceforge.io/doc.stable/weka/classifiers/meta/FilteredClassifier.html<br/>[4] Weka API, Apriori: https://weka.sourceforge.io/doc.stable/weka/associations/Apriori.html', 'SmallCustom')
p('Input SHA-256: '+hashlib.sha256((ROOT/'heart_disease.csv').read_bytes()).hexdigest(), 'SmallCustom')
output=OUT/'pdf'/'report.pdf'
output.parent.mkdir(parents=True,exist_ok=True)
SimpleDocTemplate(str(output),pagesize=(595,842),rightMargin=46,leftMargin=46,topMargin=38,bottomMargin=42,title='Heart Disease Data Mining - Technical Report',author='Project team (details pending)').build(story,onFirstPage=footer,onLaterPages=footer)
print(output)
