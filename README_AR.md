# Arabic AI Text Detector — دليل التشغيل

مشروع NLP باستخدام Traditional Machine Learning فقط. الهدف: تصنيف النص العربي المدخل إلى نص بشري (0) أو مولد بالذكاء الاصطناعي (1).

## 1. التشغيل لأول مرة (Windows / VS Code)

1. فك ضغط المشروع. ضع ملف CSV الذي نزّلته من ALHD داخل مجلد `data` باسم `ALHD_balanced_10percent.csv`. يمكنك نسخ الملفات إلى فولدر مشروعك الحالي بدلًا من نقل الداتا. لا تستبدل نسخة الـNotebook القديمة إلا إذا كنت تريد ذلك.
2. افتح فولدر المشروع في VS Code. يُفضل Python 3.12 أو 3.13 وامتدادَي Python وJupyter من Microsoft.
3. افتح Terminal داخل فولدر المشروع. نفّذ:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

4. افتح `training.ipynb`، ثم Select Kernel واختَر Python الموجود داخل `.venv`. شغّل الخلايا بالترتيب باستخدام Shift+Enter أو Run All.
5. تابع النتائج عند كل مرحلة. بعد نجاح مرحلة Model Saving سيظهر الملف `models/model.joblib` وتقارير داخل `reports`.

الـNotebook يقرأ CSV باستخدام Pandas (مرحلة اكتملت بالفعل عندك). لم يتم تضمين الداتا أو موديل مدرب داخل هذا الإصدار؛ ناتج التدريب الحقيقي سيتولد عند تشغيل الـNotebook على ملفك.

## 2. نطاق المشروع والبيانات

- الداتا: [ALHD Balanced 10%](https://zenodo.org/records/17249602)، والبحث: [ALHD paper](https://arxiv.org/abs/2510.03502).
- نسختك حسب النتائج التي عرضتها تتضمن 20,268 صفًا موزعة على 6 مصادر. الإعداد الافتراضي `MSA_ONLY = True` يختار ANAD وSANAD (أخبار عربية فصحى، حوالي 6,756 صفًا قبل التنظيف وفق الأعداد التي عرضتها). المصادر الأخرى تضم لهجات أو مزيجًا منها. لتجربة البيانات كاملة غيّر الإعداد إلى False ثم أعد التدريب. لا تدّعِ أن النسخة الافتراضية تدعم كل أنواع النصوص.
- لا نستخدم `generator` أو `source` كـFeatures؛ استخدامهما للتحليل والتقسيم فقط.
- نقسم البيانات قبل fit للـTF-IDF، ونضع النصوص من نفس المستند والمكررات الموحّدة في نفس المجموعة.
- 4 موديلات: Logistic Regression، Multinomial Naive Bayes، Linear SVM، Random Forest.
- الحد الأدنى المقترح للنص هو 15 كلمة عربية. نحتفظ بالكلمات الشائعة ونستخدم Word/Character N-grams وخصائص أسلوبية. لا توجد مكتبة Deep Learning.

## 3. تشغيل واجهة المستخدم

بعد التدريب:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

في حال أردت تجربة سطر الأوامر بدل الواجهة:

```powershell
.venv\Scripts\python.exe predict.py
```

اكتب نصًا بالعربية واضغط Analyze Text (تحليل النص). الواجهة تعرض التوقع فقط، بدون نسبة ثقة غير معايرة. لا تعدّل أو تحذِف ملفات المشروع أثناء التشغيل.

## 4. مشاركة الموديل مع صاحبك بدون تدريب

بعد تشغيل الـNotebook بنجاح، ابعت له **models/model.joblib** (الملف الناتج)، ومجلد models بنفس الهيكل، والملفات **preprocessing.py**, **predict.py**, **app.py**, **requirements_inference.txt**.

على جهازه:
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements_inference.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

لا يحتاج الداتا سيت ولا Notebook ولا إعادة التدريب. يجب استخدام إصدارات المكتبات المتوافقة مع التدريب. بعد تثبيت المتطلبات يمكنه تشغيل الواجهة محليًا دون إنترنت. لا يحمل ملفات Joblib من مصادر غير موثوقة.

## 5. الاختبار الإضافي على الأبحاث (اختياري)

اختبار خارج نطاق التدريب باستخدام Arabic Generated Abstracts. من Terminal:
```powershell
.venv\Scripts\python.exe -m pip install datasets
.venv\Scripts\python.exe prepare_external.py
```
هذا يتطلب إنترنت. الملف الناتج هو data/external_abstracts.csv. بعد ذلك شغّل خلية Optional academic external testing في الـNotebook. يتم استبعاد النصوص المكررة والمتعارضة والمتداخلة مع الداتا الرئيسية، ثم اختيار عينة متوازنة حتى 2,000 نص. لا تدخل هذه المجموعة في التدريب أو اختيار الموديل. قد تكون دقة النصوص الأكاديمية أقل من الأخبار.

## 6. ماذا ينتج عن التدريب؟

| الملف | الوظيفة |
|---|---|
| models/model.joblib | أفضل موديل ومعه TF-IDF ودوال المعالجة، جاهز للتوقع |
| reports/01_eda.png | رسومات تحليل البيانات |
| reports/split_manifest.csv | معرّفات المستندات وتوزيعها على المجموعات |
| reports/validation_results.csv | نتائج اختيار الموديل |
| reports/test_results.csv | النتائج النهائية لأربعة موديلات |
| reports/02_confusion_matrices.png | Confusion matrices |
| reports/03_model_comparison.png | مقارنة Accuracy وMacro F1 |
| reports/test_by_source.csv | نتائج أفضل موديل لكل مصدر |
| reports/model_metadata.json | بيانات عن الموديل الذي تم حفظه |
| reports/external_results.csv | نتائج الاختبار الأكاديمي إذا تم تشغيله |

كل النتائج تتولد عند التشغيل؛ لا توجد أرقام Accuracy مفترضة.

## 7. ملاحظات مهمة للمناقشة

- الاختيار بناءً على Validation macro F1، ثم Test منفصل لتقييم الموديلات.
- TF-IDF sparse لتقليل الرام، وRandom Forest محدود العمق وعدد الأشجار والعمال.
- البيانات الأصلية والنسخ المولدة المرتبطة بها لا تتوزع بين التدريب والاختبار. مع ذلك، قد تظل نصوص قريبة جدًا غير متطابقة.
- تصنيف النصوص الجديدة مجرد توقع وليس دليلًا قاطعًا. الموديل قد يتعلم أسلوب مولد محدد أو طريقة إعداد الداتا.
- المتطلبات مثبتة على إصدارات محددة للمكتبات الأساسية. لو اختارت VS Code إصدار Python مختلفًا، راجع الـKernel.
