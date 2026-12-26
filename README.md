# Real-Time AR Word Search Solver

<div dir="rtl">

مشروع مقرر الرؤية الحاسوبية، كلية الهندسة المعلوماتية، جامعة دمشق.

يقرأ التطبيق ورقة Word Search مطبوعة أمام الكاميرا، ويبحث عن كلمات من ملف نصي في الاتجاهات الثمانية، ثم يرسم خطاً ملوّناً فوق كل كلمة وُجدت على الفيديو نفسه. يبقى الخط ملتصقاً بالورقة عند تحريكها أو تدويرها أو إمالتها.

المشروع كله Classical Computer Vision باستعمال OpenCV و NumPy، دون Machine Learning أو Deep Learning أو OCR.

## التثبيت

يحتاج المشروع إلى Python، وجرّبناه على الإصدار 3.11 مع OpenCV 5.0. نفّذ الأمر من مجلد المشروع، أي المجلد الذي فيه هذا الملف:

</div>

```powershell
python -m pip install -r requirements.txt
```

<div dir="rtl">

## التشغيل

على كاميرا الحاسوب:

</div>

```powershell
python -m ar_wordsearch --source 0 --words words.txt
```

<div dir="rtl">

على فيديو مسجّل:

</div>

```powershell
python -m ar_wordsearch --source data/examples/example3.mp4 --words data/examples/words.txt
```

<div dir="rtl">

على صورة واحدة (الخيار loop يعيد الصورة حتى يكتمل القفل والقراءة):

</div>

```powershell
python -m ar_wordsearch --source data/examples/example_1.png --words data/examples/words.txt --loop
```

<div dir="rtl">

على كاميرا هاتف بتطبيق مثل IP Webcam (ضع عنوان هاتفك مكان العنوان):

</div>

```powershell
python -m ar_wordsearch --source http://192.168.1.5:8080/video --words words.txt
```

<div dir="rtl">

### الخيارات

| الخيار         | الوظيفة                                                         |
| -------------- | --------------------------------------------------------------- |
| `--source`     | رقم الكاميرا، أو فيديو، أو صورة، أو مجلد صور، أو رابط http/rtsp |
| `--words`      | ملف الكلمات (إلزامي)                                            |
| `--mirror`     | للكاميرا التي تعكس الصورة                                       |
| `--debug`      | البدء في وضع Debug                                              |
| `--loop`       | إعادة الفيديو أو الصور عند النهاية                              |
| `--save-dir`   | مجلد حفظ اللقطات (الافتراضي `data/snapshots`)                   |
| `--timings`    | حفظ زمن كل مرحلة في ملف CSV                                     |
| `--max-frames` | التوقف بعد عدد محدد من الـ Frames                               |
| `--headless`   | التشغيل دون نوافذ، للقياس                                       |

### المفاتيح

| المفتاح      | الوظيفة                                        |
| ------------ | ---------------------------------------------- |
| `Q` أو `Esc` | خروج                                           |
| `P`          | إيقاف مؤقت ومتابعة                             |
| `S`          | حفظ Snapshot                                   |
| `R`          | Reset: البدء من جديد                           |
| `D`          | تشغيل وضع Debug أو إيقافه                      |
| `W`          | الانتقال إلى ملف الكلمات التالي في المجلد نفسه |
| `F`          | ملء الشاشة                                     |

### ملف الكلمات والورقة

- ملف الكلمات نصي، وفيه كلمة إنكليزية واحدة في كل سطر. إذا عدّلته وحفظته أثناء التشغيل يُحمَّل تلقائياً.
- الورقة شبكة حروف إنكليزية كبيرة داخل إطار أسود واضح، وحجمها من 8×8 إلى 16×16. لا حاجة إلى إدخال الحجم.
- على الحاسوب المحمول شغّل التطبيق والشاحن موصول، لأن السرعة قد تنخفض كثيراً على البطارية.
- للحصول على أفضل قراءة: قرّب الورقة حتى تملأ معظم الصورة، وثبّتها لحظة، وأبعد يدك عن الحروف حتى تظهر الخطوط.

## طريقة العمل

| المرحلة | ما يحدث                                                     | الملفات                                                                                                        |
| ------- | ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| T1      | قراءة الفيديو وتجهيز الصورة وقياس الزمن                     | `jana/video_source.py`، `jana/preprocess.py`، `jana/timing.py`                                                 |
| T2      | كشف الإطار، وتحسين الزوايا، والـ Warp، وعدّ الصفوف والأعمدة | `jana/grid_detector.py`، `jana/candidates.py`، `jana/select_grid.py`، `jana/geometry.py`، `jana/side_lines.py` |
| T3      | قراءة الحروف بالـ Template Matching، وتحديد الاتجاه، والبحث | `bisan/letter_reader.py`، `bisan/templates.py`، `bisan/orientation.py`، `bisan/word_search.py`                 |
| T4      | الـ State Machine، والتتبع، والتصويت                        | `loli/tracker.py`، `loli/state_machine.py`، `loli/pose_tracker.py`، `loli/quality.py`                          |
| T5      | رسم الخطوط وشريط الحالة، والـ Projection، وكشف اليد         | `bisan/overlay.py`، `loli/projection.py`، `loli/occlusion.py`                                                  |
| التكامل | الحلقة الرئيسية وربط الأقسام                                | `app.py`، `cli.py`، `config.py`، `interfaces.py`، `types.py`                                                   |

ينتقل النظام بين خمس حالات تظهر في شريط الحالة:

</div>

```text
SEARCH -> LOCK -> READ -> TRACK -> LOST -> SEARCH
```

<div dir="rtl">

## بنية المجلدات

</div>

```text
ar_wordsearch/     the package (jana, bisan, loli + app, cli, config, interfaces, types)
experiments/       tracking and projection measurements
tests/             unit tests (jana, bisan, loli, app, rotation)
data/examples/     example sheets, videos and word files
data/lined/        example sheets with lines between the cells
data/snapshots/    our camera snapshots + the true corners and letters (JSON)
data/templates/    letter templates (17 fonts)
data/results/      measurements (CSV / JSON) and plots
words.txt          the words of the example sheet
```

<div dir="rtl">

## الاختبارات

</div>

```powershell
python -m pytest
```

<div dir="rtl">

عددها 350 اختباراً، منها اختبار واحد معلّم مسبقاً بأنه متوقع الفشل (xfailed). تستغرق كلها عدة دقائق، ويمكن تشغيل قسم واحد فقط:

</div>

```powershell
python -m pytest tests/jana
```

<div dir="rtl">

## إعادة التجارب

تكتب هذه الأوامر نتائجها في `data/results` فوق النتائج السابقة.

| الأمر                                              | ما يقيسه                                       |
| -------------------------------------------------- | ---------------------------------------------- |
| `python -m ar_wordsearch.jana.experiments`         | الفلاتر والعتبة والـ Blur وحدود الكشف واللقطات |
| `python -m ar_wordsearch.jana.reading_experiments` | أثر الفلاتر والحجم والإمالة على القراءة        |
| `python -m ar_wordsearch.bisan.evaluation`         | الـ Confusion Matrix والأخطاء والكلمات الخاطئة |
| `python -m ar_wordsearch.bisan.feature_experiment` | أثر الميزة الثانية على القراءة                 |

لقياس التتبع ودقة الـ Projection على فيديو:

</div>

```powershell
python experiments/eval_tracking.py --source data/examples/example3.mp4 --words data/examples/words.txt --out data/results/tracking_example3.json
```

```powershell
python experiments/eval_projection.py --source data/examples/example3.mp4 --words data/examples/words.txt
```

<div dir="rtl">

## أهم النتائج

| القياس                                                     | المطلوب        | النتيجة   |
| ---------------------------------------------------------- | -------------- | --------- |
| السرعة الوسيطة على كاميرا حية 1280×720                     | 15 FPS أو أكثر | 26.2 FPS  |
| نسبة الـ Frames التي فيها كشف كامل                         | 20% أو أقل     | 10.0%     |
| كشف الشبكة في اللقطات الحقيقية                             | -              | 30 من 31  |
| الحروف الصحيحة في 29 لقطة حقيقية، من Frame واحد دون Voting | -              | 93.0%     |
| الكلمات الخاطئة في هذه اللقطات                             | -              | 0         |
| خطأ الـ Projection الوسيط على example3                     | -              | 1.44 بكسل |

رقم القراءة لا يشمل لقطة واحدة شديدة التمويه يرفض التطبيق قراءتها، ومع احتسابها يصبح 87.8%.

## حدود النظام

- تنخفض دقة القراءة عندما تكون الخلية أصغر من 20 بكسل في الصورة.
- يحتاج النظام إلى إطار واضح حول الشبكة، وحروف كبيرة بخط قريب من القوالب.
- الكلمة المغطاة باليد وقت القراءة قد يتأخر ظهورها بضع ثوانٍ بعد رفع اليد. مفتاح `R` يعيد القراءة فوراً.

## الفريق

| العضو       | العمل                               |
| ----------- | ----------------------------------- |
| جنى دسوقي   | T1 و T2 والتكامل                    |
| بيسان ديبي  | T3، ورسم الخطوط وشريط الحالة في T5  |
| علا البيطار | T4، والـ Projection وكشف اليد في T5 |

</div>
