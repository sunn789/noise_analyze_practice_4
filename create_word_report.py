"""
ایجاد فایل Word گزارش
Create Word Report File
"""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
import os

# ایجاد سند جدید
doc = Document()

# تنظیم فونت فارسی
def set_font_rtl(run, font_name='Arial', size=11):
    """تنظیم فونت برای متن فارسی"""
    run.font.name = font_name
    run.font.size = Pt(size)

# عنوان اصلی
title = doc.add_heading('تمرینات درس پردازش گفتار - سری چهارم', 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

# زیرعنوان
subtitle = doc.add_paragraph()
subtitle_run = subtitle.add_run('بررسی مقاومت ویژگی‌های گفتاری در برابر نویز')
subtitle_run.bold = True
subtitle_run.font.size = Pt(14)
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph()  # فاصله

# بخش 1
doc.add_heading('بخش 1: خواندن و استخراج ویژگی‌های سیگنال گفتار', 1)

doc.add_heading('1-1. بارگذاری و نمایش سیگنال', 2)
p = doc.add_paragraph()
p.add_run('در این بخش، فایل صوتی فارسی بارگذاری شده و سیگنال آن در حوزه زمان و فرکانس نمایش داده شده است. فایل صوتی استفاده شده از مجموعه داده گفتار فارسی در HuggingFace دانلود شده است.')
set_font_rtl(p.runs[0])

doc.add_paragraph()  # فاصله

# افزودن تصویر بخش 1
if os.path.exists('part1_features_extraction.png'):
    doc.add_heading('شکل 1: استخراج ویژگی‌های سیگنال گفتار', 2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture('part1_features_extraction.png', width=Inches(6.5))
    doc.add_paragraph()

if os.path.exists('part1_features_comparison.png'):
    doc.add_heading('شکل 2: مقایسه ویژگی‌های استخراج شده', 2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture('part1_features_comparison.png', width=Inches(6.5))
    doc.add_paragraph()

doc.add_heading('1-2. ویژگی‌های استخراج شده', 2)

features_list = [
    ('MFCC (Mel-Frequency Cepstral Coefficients)', 
     '13 ضریب MFCC استخراج شده که نمایانگر ویژگی‌های طیفی سیگنال در مقیاس مل است.'),
    ('Delta و Delta-Delta MFCC', 
     'مشتق اول و دوم MFCC که اطلاعات دینامیکی و شتاب تغییرات را نشان می‌دهند.'),
    ('LPC (Linear Predictive Coding)', 
     '13 ضریب LPC که مدل پیش‌بینی خطی سیگنال را ارائه می‌دهد.'),
    ('PLP (Perceptual Linear Prediction)', 
     'ویژگی‌های ادراکی که از تبدیل مقیاس Bark و فشرده‌سازی ادراکی استفاده می‌کند.'),
    ('PLP-Rasta', 
     'PLP با فیلتر RASTA که برای مقاومت بیشتر در برابر تغییرات کانال طراحی شده است.')
]

for feature_name, description in features_list:
    p = doc.add_paragraph(style='List Bullet')
    run1 = p.add_run(feature_name + ': ')
    run1.bold = True
    run2 = p.add_run(description)
    set_font_rtl(run1)
    set_font_rtl(run2)

doc.add_page_break()

# بخش 2
doc.add_heading('بخش 2: افزودن نویز و بررسی تأثیر آن بر ویژگی‌ها', 1)

doc.add_heading('2-1. انواع نویز اضافه شده', 2)

noise_types = [
    ('نویز گوسی', 
     'نویز سفید گوسی با SNR=10 دسی‌بل که به طور یکنواخت در تمام فرکانس‌ها توزیع شده است.'),
    ('نویز همهمه (Babble Noise)', 
     'نویز شبیه‌سازی شده همهمه که با فیلتر پایین‌گذر ایجاد شده و شبیه نویز محیطی است.'),
    ('نویز Noisex-92', 
     'نویز رنگی که با فیلتر باند-گذر شبیه‌سازی شده و نمایانگر نویزهای واقعی محیط است.')
]

for noise_name, description in noise_types:
    p = doc.add_paragraph(style='List Bullet')
    run1 = p.add_run(noise_name + ': ')
    run1.bold = True
    run2 = p.add_run(description)
    set_font_rtl(run1)
    set_font_rtl(run2)

doc.add_paragraph()  # فاصله

# افزودن تصویر بخش 2
if os.path.exists('part2_noise_analysis.png'):
    doc.add_heading('شکل 3: تحلیل تأثیر نویز بر ویژگی‌ها', 2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture('part2_noise_analysis.png', width=Inches(6.5))
    doc.add_paragraph()

doc.add_heading('2-2. نتایج تحلیل تأثیر نویز', 2)

p = doc.add_paragraph()
p.add_run('بر اساس تحلیل انجام شده، تغییرات نسبی در ویژگی‌ها به صورت زیر است:')
set_font_rtl(p.runs[0])

results_text = """
• MFCC: به طور کلی مقاوم است اما حساسیت به همه انواع نویز را نشان می‌دهد
• LPC: حساس‌تر به نویز، به خصوص نویز گوسی
• PLP: حساسیت متوسط نشان می‌دهد
• PLP-Rasta: بهترین مقاومت ذاتی در برابر نویز را نشان می‌دهد
"""

p = doc.add_paragraph(results_text)
set_font_rtl(p.runs[0])

doc.add_heading('2-3. اعمال فیلترهای رفع نویز', 2)

p = doc.add_paragraph()
p.add_run('دو روش فیلتر رفع نویز اعمال شد:')
set_font_rtl(p.runs[0])

filters = [
    ('تفریق طیفی (Spectral Subtraction)', 
     'این روش طیف نویز را تخمین زده و از طیف سیگنال کم می‌کند. بیشترین تأثیر را بر ویژگی‌های LPC و PLP دارد.'),
    ('فیلتر وینر (Wiener Filter)', 
     'فیلتر بهینه بر اساس نسبت سیگنال به نویز. بهبود یکنواخت‌تری در همه ویژگی‌ها ارائه می‌دهد.')
]

for filter_name, description in filters:
    p = doc.add_paragraph(style='List Bullet')
    run1 = p.add_run(filter_name + ': ')
    run1.bold = True
    run2 = p.add_run(description)
    set_font_rtl(run1)
    set_font_rtl(run2)

doc.add_paragraph()  # فاصله

if os.path.exists('part2_filtering_results.png'):
    doc.add_heading('شکل 4: نتایج فیلتر رفع نویز', 2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture('part2_filtering_results.png', width=Inches(6.5))
    doc.add_paragraph()

doc.add_page_break()

# نتیجه‌گیری
doc.add_heading('نتیجه‌گیری', 1)

conclusions = [
    'PLP-Rasta بهترین مقاومت ذاتی در برابر نویز را در بین ویژگی‌های آزمایش شده نشان می‌دهد.',
    'LPC بیشترین بهبود را پس از اعمال فیلتر نشان می‌دهد، که آن را برای محیط‌های نویزی با پیش‌پردازش مناسب مناسب می‌کند.',
    'MFCC تعادل خوبی بین مقاومت و بهبود فیلتر ارائه می‌دهد.',
    'فیلتر وینر به طور کلی نتایج یکنواخت‌تری نسبت به تفریق طیفی ارائه می‌دهد.',
    'انتخاب ویژگی و روش فیلتر باید بسته به کاربرد خاص و ویژگی‌های نویز باشد.'
]

for conclusion in conclusions:
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(conclusion)
    set_font_rtl(run)

doc.add_paragraph()  # فاصله

# اطلاعات فنی
doc.add_heading('اطلاعات فنی', 1)

p = doc.add_paragraph()
p.add_run('پارامترهای استفاده شده:')
set_font_rtl(p.runs[0])
p.runs[0].bold = True

params = [
    'طول فریم: 25 میلی‌ثانیه',
    'طول پرش: 10 میلی‌ثانیه',
    'مرتبه LPC: 13',
    'ضرایب MFCC: 13',
    'SNR برای نویز: 10 دسی‌بل'
]

for param in params:
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(param)
    set_font_rtl(run)

doc.add_paragraph()  # فاصله

p = doc.add_paragraph()
p.add_run('کتابخانه‌های استفاده شده:')
set_font_rtl(p.runs[0])
p.runs[0].bold = True

libs = [
    'numpy: محاسبات عددی',
    'librosa: پردازش سیگنال صوتی',
    'matplotlib: رسم نمودارها',
    'scipy: پردازش سیگنال و فیلترها'
]

for lib in libs:
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(lib)
    set_font_rtl(run)

doc.add_paragraph()  # فاصله

# منبع داده
doc.add_heading('منبع داده', 1)

p = doc.add_paragraph()
p.add_run('فایل صوتی فارسی استفاده شده در این پروژه از مجموعه داده زیر دانلود شده است:')
set_font_rtl(p.runs[0])

p = doc.add_paragraph()
link_run = p.add_run('https://huggingface.co/datasets/Thomcles/Persian-Farsi-Speech/viewer/default/train')
link_run.font.color.rgb = RGBColor(0, 0, 255)
link_run.font.underline = True

# ذخیره فایل
output_file = 'گزارش_تمرین_4.docx'
doc.save(output_file)
print(f"فایل Word گزارش با موفقیت ایجاد شد: {output_file}")

