
# سامانه پیش‌بینی و غربالگری دیابت

## معرفی پروژه
این پروژه با استفاده از الگوریتم‌های یادگیری ماشین و داده‌های سلامت،
سامانه‌ای برای پیش‌بینی و غربالگری اولیه دیابت ایجاد می‌کند.

## ساختار پروژه
- app.py: رابط کاربری Streamlit
- requirements.txt: کتابخانه‌های موردنیاز
- dataset: فایل داده‌های دیابت
- src: توابع پردازش داده، آموزش و ارزیابی مدل‌ها

## الگوریتم‌ها
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Extra Trees
5. HistGradientBoosting

## معیارهای ارزیابی
- Accuracy
- Error Rate
- Precision
- Recall
- F1 Score
- Balanced Accuracy
- ROC-AUC
- Confusion Matrix

## نصب کتابخانه‌ها
```bash
pip install -r requirements.txt
```

## اجرای برنامه
```bash
streamlit run app.py
```

## توضیح
این سامانه صرفاً برای اهداف آموزشی و پژوهشی طراحی شده
و خروجی آن تشخیص پزشکی محسوب نمی‌شود.
